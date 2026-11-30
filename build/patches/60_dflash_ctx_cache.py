# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM model_executor/models/qwen3_dflash.py (after patches 52 and 58) and
# v1/worker/gpu/spec_decode/dflash2/speculator.py (after 59).
"""E22 DFlash 2 context K/V: K-norm + RoPE + cache write in one kernel per layer (E22_DFLASH_CTX_CACHE=1).

Each step the drafter turns the accepted tokens' projected K/V (one GEMM, token-major [ctx, layers, 2, kv heads,
head dim]) into cache entries: a permute copy to layer-major, a grouped K RMSNorm and a RoPE over all layers (on
sm_120 both chains of PyTorch kernels), then five reshape_and_cache writes. With E22_DFLASH_CTX_CACHE=1 each
layer's K/V columns of the GEMM output, read in place with the row stride, go through the DSpark drafter's
norm + RoPE + cache kernel (patch 49) with no query heads: per K head the RMSNorm (fp32, weight applied before the
bf16 rounding, as the PyTorch path), neox RoPE on the model's cos/sin cache (as patches 55 / 56), stored to the
key cache; per V head a copy to the value cache; slots < 0 skipped. 5 launches instead of ~30. Used for bf16 caches in the
[blocks, kv heads, page, 2 x head dim] layout with full-dim neox RoPE and no value scale; anything else, and the
dummy runs without slots, takes the stock path. Only the drafts change. Greedy gbench 1x4: short
1.656 -> 1.647, long 2.031 -> 2.023 s/stream.
  python3 -I 60_dflash_ctx_cache.py      (inside the image, after 52, 58 and 59)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent
HELPER = '''


def _e22_ctx_kv_cache(m, context_states, context_positions, context_slot_mapping) -> bool:
    """E22_DFLASH_CTX_CACHE (patch 60): the context K/V path in one fused kernel per layer; False = not handled."""
    from vllm.models.inkling2.nvidia.ops.dspark import e22_qk_norm_rope_cache_

    num_layers, hd, nkv = m._num_attn_layers, m._head_dim, m._num_kv_heads
    n = context_states.shape[0]
    per_layer = isinstance(context_slot_mapping, (list, tuple))
    slots = list(context_slot_mapping) if per_layer else [context_slot_mapping] * num_layers
    dev = context_states.device

    def vec(v):  # 1-D, contiguous, on the states' device, long enough
        return isinstance(v, torch.Tensor) and v.ndim == 1 and v.stride(0) == 1 and v.device == dev and v.shape[0] >= n

    if (n == 0 or not context_states.is_cuda or context_states.dtype != torch.bfloat16
            or m._k_norm_weights.dtype != torch.bfloat16 or hd < 2 or hd & (hd - 1)
            or torch.cuda.get_device_capability(dev)[0] < 9  # the kernel waits / triggers PDL
            or len(slots) != num_layers or not all(vec(s) for s in slots) or not vec(context_positions)
            or getattr(m.layers[0].self_attn, "v_scale", None) is not None
            or not m._rope_is_neox or m._rope_head_size != hd):
        return False
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    caches = []
    for attn in m._attn_layers:
        kv = getattr(attn, "kv_cache", None)
        if not (isinstance(getattr(attn, "impl", None), FlashAttentionImpl)
                and getattr(attn.impl, "attn_type", None) == AttentionType.DECODER
                and isinstance(kv, torch.Tensor) and kv.ndim == 4 and kv.numel() > 0 and kv.dtype == torch.bfloat16
                and kv.shape[-1] == 2 * hd and kv.shape[1] == nkv and kv.stride(-1) == 1):
            return False
        caches.append(kv.transpose(1, 2).split(hd, dim=-1))
    cos_sin = m._rope_cos_sin_cache  # as patches 55 / 56 pass it: no bf16 copy
    if cos_sin.ndim != 2 or cos_sin.shape[-1] != hd or not cos_sin.is_contiguous() or cos_sin.device != dev:
        return False
    all_kv = m._project_context_kv_token_major(context_states, n, num_layers, nkv, hd).view(n, -1)
    assert all_kv.stride(-1) == 1 and all_kv.shape[1] == num_layers * 2 * nkv * hd
    w = m._k_norm_weights
    eps = float(m._rms_norm_eps)
    width = 2 * nkv * hd
    for i in range(num_layers):
        key_cache, value_cache = caches[i]
        e22_qk_norm_rope_cache_(
            all_kv[:, i * width : (i + 1) * width], context_positions, w[i], w[i], cos_sin, 0, nkv, eps,
            key_cache, value_cache, slots[i],
        )
    return True


def _e22_ctx_kv_cache_logged(m, *args) -> bool:
    ok = _e22_ctx_kv_cache(m, *args)
    if not getattr(m, "_e22_ctx_logged", False):
        object.__setattr__(m, "_e22_ctx_logged", True)
        from vllm.logger import init_logger
        init_logger(__name__).warning("E22_DFLASH_CTX_CACHE: first context K/V write %s",
                                      "fused" if ok else "on the stock path")
    return ok
'''
EDITS = {
    "model_executor/models/qwen3_dflash.py": [
        ("\nfrom .utils import (\n", HELPER + "\n\nfrom .utils import (\n"),
        (
            "        When context_slot_mapping is None (e.g. during dummy_run) only\n"
            "        the computation runs, and no K/V is written to cache.\n"
            "        \"\"\"\n",
            "        When context_slot_mapping is None (e.g. during dummy_run) only\n"
            "        the computation runs, and no K/V is written to cache.\n"
            "        \"\"\"\n"
            "        if getattr(self, \"_e22_ctx_cache\", False) and context_slot_mapping is not None and (\n"
            "                _e22_ctx_kv_cache_logged(self, context_states, context_positions, context_slot_mapping)):\n"
            "            return  # E22_DFLASH_CTX_CACHE (patch 60)\n",
        ),
    ],
    "v1/worker/gpu/spec_decode/dflash2/speculator.py": [
        (
            "                model, int(_e22_os.environ.get(\"E22_DFLASH_HEAD4_G\", \"128\"))))\n        return model\n",
            "                model, int(_e22_os.environ.get(\"E22_DFLASH_HEAD4_G\", \"128\"))))\n"
            "        if _e22_os.environ.get(\"E22_DFLASH_CTX_CACHE\", \"0\") == \"1\":  # E22 patch 60\n"
            "            model.model._e22_ctx_cache = True\n"
            "        return model\n",
        ),
    ],
}
for name, edits in EDITS.items():
    path = ROOT / name
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: anchor not found exactly once: {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {path} (E22_DFLASH_CTX_CACHE)")
