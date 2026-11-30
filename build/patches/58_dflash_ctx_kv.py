# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM model_executor/models/qwen3_dflash.py and v1/worker/gpu/spec_decode/dflash2/speculator.py
# (after patches 52, 54 and 55).
"""E22 DFlash 2 context K/V precompute on FP8 and Triton (E22_DFLASH_CTX=1, with E22_DFLASH_FP8=1 and
E22_DENSE_FP8=2).

Each step the drafter projects the accepted tokens' target features to every layer's K/V with one bf16 GEMM over
`_fused_kv_weight` (the 5 layers' K/V rows of qkv_proj, concatenated at load; cuBLAS, ~31 us at one stream) after
a PyTorch RMSNorm of the features. With E22_DFLASH_CTX=1 the fused weight becomes FP8 only (per-row E4M3, its bf16
copy freed) and runs e22_fp8_linear (GEMV up to E22_GEMV_MAX_M rows, the FP8 GEMM above), and the norm is patch
55's Triton RMSNorm. Only the drafts change.
  python3 -I 58_dflash_ctx_kv.py      (inside the image, after 52, 54 and 55)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent
EDITS = {
    "model_executor/models/qwen3_dflash.py": [
        (
            "        normed_context_states = self._normalize_context_states(context_states)\n"
            "        if self._fused_kv_weight is not None:\n",
            "        normed_context_states = self._normalize_context_states(context_states)\n"
            "        kv8 = getattr(self, \"_e22_kv_fp8\", None)  # E22_DFLASH_CTX (patch 58): FP8-only fused K/V\n"
            "        if kv8 is not None:\n"
            "            from vllm.models.inkling2.nvidia.ops.gemv import e22_fp8_linear\n"
            "            all_kv_flat = e22_fp8_linear(normed_context_states, kv8, self._fused_kv_bias)\n"
            "            all_kv = all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)\n"
            "        elif self._fused_kv_weight is not None:\n",
        ),
        (
            "        normed_context_states = torch.empty_like(context_states)\n"
            "        (_e22_rms_norm if _e22_sm120() else ops.rms_norm)(\n",
            "        if getattr(self, \"_e22_ctx_norm\", None) is not None and context_states.dim() == 2 and (\n"
            "                context_states.stride(-1) == 1):  # E22_DFLASH_CTX (patch 58): Triton RMSNorm\n"
            "            return self._e22_ctx_norm(context_states)\n"
            "        normed_context_states = torch.empty_like(context_states)\n"
            "        (_e22_rms_norm if _e22_sm120() else ops.rms_norm)(\n",
        ),
    ],
    "v1/worker/gpu/spec_decode/dflash2/speculator.py": [
        (
            "                                          *e22_dflash_fuse(model))\n        return model\n",
            "                                          *e22_dflash_fuse(model))\n"
            "        if (_e22_os.environ.get(\"E22_DFLASH_CTX\", \"0\") == \"1\"  # E22 patch 58\n"
            "                and _e22_os.environ.get(\"E22_DFLASH_FP8\", \"0\") == \"1\"):\n"
            "            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_ctx\n"
            "            from vllm.logger import init_logger\n"
            "            init_logger(__name__).warning(\"E22_DFLASH_CTX: fused K/V %s, norm %s\", *e22_dflash_ctx(model))\n"
            "        return model\n",
        ),
    ],
    "model_executor/models/qwen3_dflash2.py": [
        (
            "\n_E22_DFLASH_LINEAR_BASE = None\n",
            '''

def e22_dflash_ctx(model: nn.Module) -> tuple[str, str]:
    """E22_DFLASH_CTX (patch 58): FP8-only fused context K/V weight and the Triton context norm."""
    from vllm.models.inkling2.nvidia.ops import gemv

    inner = model.model
    kv = "bf16"
    w = getattr(inner, "_fused_kv_weight", None)
    if gemv._E22_FP8_FULL and isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.ndim == 2:
        p = torch.nn.Parameter(w.detach().contiguous(), requires_grad=False)
        _e22_fp8_only(p)
        object.__setattr__(inner, "_e22_kv_fp8", p)
        w.data = w.data.new_empty(0)  # the bf16 copy is no longer read
        kv = "FP8 %dx%d" % tuple(p.shape)
    norm = "PyTorch"
    hn = getattr(inner, "hidden_norm", None)
    if hn is not None and getattr(hn, "weight", None) is not None:
        rms = _e22_rms_forward(hn, hn.forward)
        object.__setattr__(inner, "_e22_ctx_norm", lambda x: rms(x))
        norm = "Triton"
    torch.cuda.empty_cache()
    return kv, norm

''' + "\n_E22_DFLASH_LINEAR_BASE = None\n",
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
    print(f"patched {path} (E22_DFLASH_CTX)")
