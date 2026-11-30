# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM model_executor/models/qwen3_dflash2.py and v1/worker/gpu/spec_decode/dflash2/speculator.py
# (after patch 52).
"""E22 DFlash 2 drafter on this image's FP8 GEMVs (E22_DFLASH_FP8=1, with E22_DENSE_FP8=1 or 2).

The stock DFlash 2 drafter runs its linears and its candidate head as bf16 cuBLAS GEMMs (CUTLASS wmma, ~2.4 ms of
the 9 ms step at one stream, 0.55 ms of it the full-vocabulary candidate head). With E22_DFLASH_FP8=1:
- every unquantized linear of the drafter is quantized to per-row E4M3 at load (so never first inside a CUDA graph
  capture) and runs the FP8 GEMV up to E22_GEMV_MAX_M rows; under E22_DENSE_FP8=2 its bf16 weight is freed (FP8
  only, ~0.4 GB) and larger batches run the FP8 GEMM, else they keep cuBLAS;
- the candidate head projects through the target head's FP8 copy (E22_DENSE_FP8=1: the cached copy the target
  already uses; E22_DENSE_FP8=2: the FP8-only head, so the bf16 head can be freed again; before, the drafter read
  the freed head's sentinel and drafted nothing). Under E22_DENSE_FP8=2 the heads are wired even with
  E22_DFLASH_FP8=0, so the drafter never reads the sentinel. Logits stay bf16 (top-k casts the k values).
Only the drafts change (target verification is unchanged, so the output distribution is too).
  python3 -I 54_dflash_fp8.py      (inside the image, after 52)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent
HELPERS = '''

_E22_DFLASH_LINEAR_BASE = None


def _e22_gemv_method_cls():
    """E22_DFLASH_FP8 (patch 54): an UnquantizedLinearMethod whose small batches run the FP8 GEMV."""
    global _E22_DFLASH_LINEAR_BASE
    if _E22_DFLASH_LINEAR_BASE is None:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        class _E22GemvLinearMethod(UnquantizedLinearMethod):
            def apply(self, layer, x, bias=None):
                from vllm.models.inkling2.nvidia.ops.gemv import (
                    _e22_full_entry, e22_fp8_linear, sm12x_bf16_gemv, use_sm12x_bf16_gemv,
                )

                if _e22_full_entry(layer.weight) is not None:  # FP8 only (bf16 freed): GEMV or FP8 GEMM
                    return e22_fp8_linear(x, layer.weight, bias)
                if use_sm12x_bf16_gemv(x, layer.weight, bias):
                    return sm12x_bf16_gemv(x, layer.weight, bias)
                return super().apply(layer, x, bias)

        _E22_DFLASH_LINEAR_BASE = _E22GemvLinearMethod
    return _E22_DFLASH_LINEAR_BASE


@torch.no_grad()
def _e22_fp8_only(p: torch.nn.Parameter) -> int:
    """Replace a bf16 weight by an FP8-only full-mode entry (as e22_fp8_finalize does); returns bf16 bytes."""
    from vllm.models.inkling2.nvidia.ops import gemv

    rows = p.shape[0]
    codes, scale = gemv._e22_quantize_rows(p.data, 16)
    sentinel = torch.full((rows,), float("nan"), dtype=torch.bfloat16, device=p.device).as_strided(
        tuple(p.shape), (1, 0))
    nbytes = p.numel() * 2
    p.data = sentinel
    gemv._E22_FULL[sentinel.untyped_storage().data_ptr()] = (codes, scale, sentinel, rows)
    return nbytes


def _e22_head_hook(proc) -> None:
    """Project a drafter LogitsProcessor's head through the target head's FP8 copy (bf16 logits)."""
    if proc is None or getattr(proc, "_e22_head", False):
        return
    base_head = proc._apply_head

    def _e22_apply_head(lm_head, hidden_states, embedding_bias):
        from vllm.models.inkling2.nvidia.ops.gemv import (
            _e22_full_entry, e22_fp8_linear, sm12x_bf16_gemv, use_sm12x_bf16_gemv,
        )

        if _e22_full_entry(lm_head.weight) is not None:  # E22_DENSE_FP8=2: the FP8-only head
            return e22_fp8_linear(hidden_states, lm_head.weight, embedding_bias, out_dtype=torch.bfloat16)
        if use_sm12x_bf16_gemv(hidden_states, lm_head.weight, embedding_bias):
            return sm12x_bf16_gemv(hidden_states, lm_head.weight, embedding_bias, out_dtype=torch.bfloat16)
        return base_head(lm_head, hidden_states, embedding_bias)

    proc._apply_head = _e22_apply_head
    proc._e22_head = True


def e22_dflash_heads(model: nn.Module) -> None:
    """The drafter's heads share the target's lm_head, which E22_DENSE_FP8=2 makes FP8 only (a NaN sentinel)."""
    _e22_head_hook(getattr(model, "candidate_logits_processor", None))
    _e22_head_hook(getattr(model, "logits_processor", None))


def e22_dflash_fp8(model: nn.Module) -> tuple[int, float]:
    """Route the drafter's unquantized linears and heads through FP8; quantized now (never first in a CUDA graph
    capture), FP8 only under E22_DENSE_FP8=2 (bf16 freed). Returns (linears, freed GB)."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.models.inkling2.nvidia.ops import gemv

    cls = _e22_gemv_method_cls()
    n = freed = 0
    for module in model.modules():
        if isinstance(module, LinearBase) and type(module.quant_method) is UnquantizedLinearMethod:
            p = module.weight
            if not (isinstance(p, torch.nn.Parameter) and p.is_cuda and p.dtype == torch.bfloat16 and p.ndim == 2
                    and p.is_contiguous() and not hasattr(module, "base_layer")):
                continue
            module.quant_method = __import__("copy").copy(module.quant_method)  # never a shared instance
            module.quant_method.__class__ = cls
            if gemv._E22_FP8_FULL:
                freed += _e22_fp8_only(p)
            elif gemv._E22_FP8:
                gemv._e22_fp8_weight(p)
            n += 1
    e22_dflash_heads(model)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return n, freed / 1e9

'''
EDITS = {
    "model_executor/models/qwen3_dflash2.py": [
        ("\nclass DFlash2Qwen3Model(DFlashQwen3Model):\n", HELPERS + "\nclass DFlash2Qwen3Model(DFlashQwen3Model):\n"),
    ],
    "v1/worker/gpu/spec_decode/dflash2/speculator.py": [
        (
            "            model.attach_target(target_model)\n        return model\n",
            "            model.attach_target(target_model)\n"
            "        import os as _e22_os  # E22 patch 54\n"
            "        if _e22_os.environ.get(\"E22_DFLASH_FP8\", \"0\") == \"1\":\n"
            "            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_fp8\n"
            "            from vllm.logger import init_logger\n"
            "            init_logger(__name__).warning(\"E22_DFLASH_FP8: %d drafter linears on FP8 (freed %.2f GB bf16)\",\n"
            "                                          *e22_dflash_fp8(model))\n"
            "        elif _e22_os.environ.get(\"E22_DENSE_FP8\") == \"2\":  # the shared head is FP8 only\n"
            "            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_heads\n"
            "            e22_dflash_heads(model)\n"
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
    print(f"patched {path} (E22_DFLASH_FP8)")
