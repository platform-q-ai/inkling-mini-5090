# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/dspark.py and models/inkling2/nvidia/ops/dspark.py (after patch 48).
"""E22 DSpark draft attention: Q/K norm + RoPE and the KV cache write in one kernel (E22_DRAFT_QKV_CACHE=1).

Each draft layer ran the Q/K norm + RoPE kernel in place on the fused qkv, then `reshape_and_cache_flash` copied the
block's K and V rows into the paged cache (a plain launch, so attention could not start early). With
E22_DRAFT_QKV_CACHE=1 (and E22_DRAFT_CHAIN=1, bf16 cache) one PDL kernel, grid (tokens, q + 2 kv heads), does the
norm + RoPE as before (same code, written back in place) and also stores each K head to the key cache and copies
each V head to the value cache at the token's slot (slots < 0 skipped, as reshape_and_cache_flash does). It waits
before any load and releases attention after its wait; attention only L2-prefetches earlier steps' keys before its
own wait. Pure copies plus unchanged arithmetic: bit-identical. Suggested by Gemini Neon review round 7.
  python3 -I 49_draft_qkv_cache.py      (inside the image, after 48)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
KERNEL = '''


@triton.jit
def _e22_qk_norm_rope_cache_kernel(
    X, Q_WEIGHT, K_WEIGHT, COS_SIN, POS, SLOTS, KC, VC,
    row_stride, q_size, kv_size,
    skb, sko, skh, svb, svo, svh,
    PAGE: tl.constexpr, NHQ: tl.constexpr, NHKV: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr,
):
    # E22_DRAFT_QKV_CACHE (patch 49): _qk_norm_rope_kernel (NORM) on the Q and K heads, plus the cache write.
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    half_ar = tl.arange(0, HALF)
    d_ar = tl.arange(0, D)
    slot = tl.load(SLOTS + t).to(tl.int64)
    blk = slot // PAGE
    off = slot % PAGE
    if h < NHQ + NHKV:
        pos = tl.load(POS + t).to(tl.int64)
        cos = tl.load(COS_SIN + pos * D + half_ar).to(tl.float32)
        sin = tl.load(COS_SIN + pos * D + HALF + half_ar).to(tl.float32)
        is_q = h < NHQ
        col0 = tl.where(is_q, h * D, q_size + (h - NHQ) * D).to(tl.int64)
        row = X + t * row_stride + col0
        w_ptr = tl.where(is_q, Q_WEIGHT.to(tl.int64), K_WEIGHT.to(tl.int64)).to(
            tl.pointer_type(tl.bfloat16)
        )
        x = tl.load(row + d_ar).to(tl.float32)
        ms = tl.sum(x * x, 0) / D
        inv = 1.0 / tl.sqrt(ms + EPS)
        w1 = tl.load(w_ptr + half_ar).to(tl.float32)
        w2 = tl.load(w_ptr + HALF + half_ar).to(tl.float32)
        x1 = tl.load(row + half_ar).to(tl.float32) * inv * w1
        x2 = tl.load(row + HALF + half_ar).to(tl.float32) * inv * w2
        x1 = x1.to(tl.bfloat16).to(tl.float32)
        x2 = x2.to(tl.bfloat16).to(tl.float32)
        o1 = (x1 * cos - x2 * sin).to(tl.bfloat16)
        o2 = (x2 * cos + x1 * sin).to(tl.bfloat16)
        tl.store(row + half_ar, o1)
        tl.store(row + HALF + half_ar, o2)
        if (not is_q) and slot >= 0:
            kp = KC + blk * skb + off * sko + (h - NHQ).to(tl.int64) * skh
            tl.store(kp + half_ar, o1)
            tl.store(kp + HALF + half_ar, o2)
    else:
        hv = h - NHQ - NHKV
        if slot >= 0:
            v = tl.load(X + t * row_stride + q_size + kv_size + hv.to(tl.int64) * D + d_ar)
            tl.store(VC + blk * svb + off * svo + hv.to(tl.int64) * svh + d_ar, v)


def e22_qk_norm_rope_cache_(qkv, positions, q_weight, k_weight, cos_sin_cache, num_q_heads, num_k_heads, eps,
                            key_cache, value_cache, slot_mapping):
    """qk_norm_rope_ plus reshape_and_cache_flash of the K and V heads (bf16 cache)."""
    head_dim = cos_sin_cache.shape[-1]
    t = qkv.shape[0]
    assert key_cache.stride(3) == 1 and value_cache.stride(3) == 1 and slot_mapping.shape[0] >= t
    if t:
        _e22_qk_norm_rope_cache_kernel[(t, num_q_heads + 2 * num_k_heads)](
            qkv, q_weight, k_weight, cos_sin_cache, positions, slot_mapping, key_cache, value_cache,
            qkv.stride(0), num_q_heads * head_dim, num_k_heads * head_dim,
            key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
            value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
            PAGE=key_cache.shape[1], NHQ=num_q_heads, NHKV=num_k_heads, D=head_dim, EPS=eps,
            launch_pdl=True,
        )
'''
OLD = (
    "        qkv = linear(x, self.qkv_proj.weight)\n"
    "        qk_norm_rope_(\n"
)
NEW = (
    "        qkv = linear(x, self.qkv_proj.weight)\n"
    "        if _e22_fused_cache(self):  # E22 patch 49: norm + RoPE + KV cache write in one kernel\n"
    "            return self._e22_forward_fused(positions, qkv, cos_sin_cache)\n"
    "        qk_norm_rope_(\n"
)
METHOD = '''
    def _e22_forward_fused(self, positions, qkv, cos_sin_cache):
        from .ops.dspark import e22_qk_norm_rope_cache_
        md = self._metadata()
        key_cache, value_cache = self.attn.kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
        e22_qk_norm_rope_cache_(
            qkv, positions, self.q_norm.weight, self.k_norm.weight, cos_sin_cache,
            self.num_heads, self.num_kv_heads, self.eps, key_cache, value_cache, md.slot_mapping[: qkv.shape[0]],
        )
        q = qkv[:, : self.q_size]
        num_reqs = min(q.shape[0] // self.block, md.seq_lens.shape[0])
        num_tokens = num_reqs * self.block
        if num_tokens == q.shape[0]:
            out = q.new_empty((q.shape[0], self.q_size))
        else:
            out = q.new_zeros((q.shape[0], self.q_size))
        num_splits = max(
            1,
            plan_decode_attention(
                self.is_local, num_reqs, self.block, self.num_heads, self.num_kv_heads, self.window
            ),
        )
        block_decode_attention(
            q[:num_tokens].view(num_tokens, self.num_heads, self.head_dim),
            canonicalize_singleton_dim_strides(key_cache),
            canonicalize_singleton_dim_strides(value_cache),
            out[:num_tokens],
            block_table=md.block_table[:num_reqs],
            cache_seqlens=md.seq_lens[:num_reqs],
            cu_seqlens_q=self.cu_seqlens_q[: num_reqs + 1],
            block=self.block,
            window=self.window,
            num_splits=num_splits,
        )
        return linear(out, self.o_proj.weight)

    def store_context_kv(
'''
HELPER = '''

def _e22_fused_cache(attn) -> bool:
    """E22_DRAFT_QKV_CACHE (patch 49): fused norm + RoPE + cache write applies (bf16 cache, metadata present)."""
    if __import__("os").environ.get("E22_DRAFT_QKV_CACHE", "0") != "1":
        return False
    if __import__("os").environ.get("E22_DRAFT_CHAIN", "0") != "1":
        return False
    kv = attn.attn.kv_cache
    if kv.numel() == 0 or kv.dtype != torch.bfloat16 or attn._metadata() is None:
        return False
    return attn.attn.kv_cache_dtype == "auto" if hasattr(attn.attn, "kv_cache_dtype") else True


class Inkling2DraftMLP(nn.Module):
'''
path = ROOT / "dspark.py"
text = path.read_text()
for old, new in [(OLD, NEW), ("\n    def store_context_kv(\n", METHOD), ("\n\nclass Inkling2DraftMLP(nn.Module):\n", HELPER)]:
    if text.count(old) != 1:
        raise SystemExit(f"dspark.py: anchor not found exactly once: {old[:70]!r}")
    text = text.replace(old, new)
path.write_text(text)
ops = ROOT / "ops/dspark.py"
text = ops.read_text()
if "_E22_DRAFT_CHAIN" not in text or "_e22_qk_norm_rope_cache_kernel" in text:
    raise SystemExit("ops/dspark.py: needs patch 48 and must not be patched twice")
ops.write_text(text.rstrip("\n") + KERNEL)
print(f"patched {path} and {ops} (E22_DRAFT_QKV_CACHE)")
