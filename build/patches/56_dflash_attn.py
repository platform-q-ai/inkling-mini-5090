# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM model_executor/models/qwen3_dflash2.py (after patch 55).
"""E22 DFlash 2 draft attention on the DSpark drafter's kernels (E22_DFLASH_ATTN=1, with E22_DFLASH_FUSED=1).

FA2 on this image takes no KV splits (num_splits > 1 raises), so each drafter layer's attention over the context
ran as one CTA per query head (32 CTAs on 170 SMs, ~40 us at short context), after a separate KV cache write.
With E22_DFLASH_ATTN=1, when the layer is non-causal, the cache is bf16 FlashAttention and every request is one
block of 1 + num_speculative_tokens queries: one kernel does the Q/K norm + RoPE in place and writes K/V to the
cache (patch 49's `e22_qk_norm_rope_cache_`), then `block_decode_attention` (the DSpark draft block attention:
every query sees the request's keys up to its last one, or the last `sliding_window` of them) runs split-KV with
`plan_decode_attention`'s split count. Other shapes keep the patch 55 path. Only the drafts change.
  python3 -I 56_dflash_attn.py      (inside the image, after 55)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "model_executor/models/qwen3_dflash2.py"
FAST = '''

def _e22_dflash_block_attn(attn, positions, qkv, cache, eps):
    """E22_DFLASH_ATTN (patch 56): fused norm + RoPE + cache write and split-KV block attention; None if n/a."""
    from vllm.forward_context import get_forward_context

    layer = attn.attn
    kv = layer.kv_cache
    amd = get_forward_context().attn_metadata
    if not isinstance(amd, dict) or not isinstance(kv, torch.Tensor) or kv.numel() == 0:
        return None
    if kv.dtype != torch.bfloat16 or getattr(layer, "kv_cache_dtype", "auto") != "auto":
        return None
    md = amd.get(layer.layer_name)
    block = attn._e22_block
    if md is None or not hasattr(md, "block_table") or md.max_query_len != block:
        return None
    t = qkv.shape[0]
    # Whole blocks only, within every per-request buffer; padded requests (seq_lens 0, slots -1) attend to nothing.
    num_reqs = min(t // block, md.seq_lens.shape[0], md.block_table.shape[0], attn._e22_cu_q.shape[0] - 1)
    num_tokens = num_reqs * block
    if (num_reqs == 0 or md.slot_mapping.shape[0] < num_tokens or kv.ndim != 4
            or kv.shape[-1] != 2 * attn.head_dim or block * (attn.num_heads // attn.num_kv_heads) > 64):
        return None
    from vllm.models.inkling2.nvidia.ops.attention import block_decode_attention, plan_decode_attention
    from vllm.models.inkling2.nvidia.ops.dspark import e22_qk_norm_rope_cache_
    from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

    key_cache, value_cache = kv.transpose(1, 2).split(attn.head_dim, dim=-1)
    e22_qk_norm_rope_cache_(
        qkv[:num_tokens], positions[:num_tokens], attn.q_norm.weight, attn.k_norm.weight, cache, attn.num_heads,
        attn.num_kv_heads, eps, key_cache, value_cache, md.slot_mapping[:num_tokens],
    )
    q = qkv[:, : attn.q_size]
    out = q.new_empty((t, attn.q_size)) if num_tokens == t else q.new_zeros((t, attn.q_size))
    window = attn.sliding_window or 0
    num_splits = max(1, plan_decode_attention(
        bool(window), num_reqs, block, attn.num_heads, attn.num_kv_heads, window))
    block_decode_attention(
        q[:num_tokens].view(num_tokens, attn.num_heads, attn.head_dim),
        canonicalize_singleton_dim_strides(key_cache),
        canonicalize_singleton_dim_strides(value_cache),
        out[:num_tokens],
        block_table=md.block_table[:num_reqs],
        cache_seqlens=md.seq_lens[:num_reqs],
        cu_seqlens_q=attn._e22_cu_q[: num_reqs + 1],
        block=block,
        window=window,
        num_splits=num_splits,
    )
    output, _ = attn.o_proj(out)
    return output

'''
EDITS = [
    ("\ndef _e22_attn_forward(attn):\n", FAST + "\ndef _e22_attn_forward(attn):\n"),
    (
        "        qk_norm_rope_(qkv, positions, attn.q_norm.weight, attn.k_norm.weight, cache,\n",
        "        if getattr(attn, \"_e22_block\", 0):\n"
        "            fast = _e22_dflash_block_attn(attn, positions, qkv, cache, eps)\n"
        "            if fast is not None:\n"
        "                return fast\n"
        "        qk_norm_rope_(qkv, positions, attn.q_norm.weight, attn.k_norm.weight, cache,\n",
    ),
    (
        "                module.forward = _e22_attn_forward(module)\n",
        "                if (__import__(\"os\").environ.get(\"E22_DFLASH_ATTN\", \"0\") == \"1\" and not module.causal\n"
        "                        and module.attention_sink_bias is None):  # E22 patch 56\n"
        "                    # the query block (bonus + drafts), as the layers' grouped convs hold it\n"
        "                    module._e22_block = next(m.block_size for m in model.modules()\n"
        "                                             if type(m).__name__ == \"DFlashGroupedConv\")\n"
        "                    module._e22_cu_q = torch.arange(\n"
        "                        0, 1025, dtype=torch.int32, device=module.q_norm.weight.device) * module._e22_block\n"
        "                module.forward = _e22_attn_forward(module)\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once: {old[:70]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_DFLASH_ATTN)")
