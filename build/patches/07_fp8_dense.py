# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 lever (c), a PRECISION OPTION (off by default): FP8 (E4M3, per-output-row scale) weights for vLLM's low-M dense
GEMV on SM120 (`ops/gemv.py: sm12x_bf16_gemv`), the path of every decode-time dense projection, the target LM head
and the DSpark drafter's layers + head (M <= 16 rows).

E22_DENSE_FP8=1 turns it on. Each weight is quantized lazily on its first GEMV outside CUDA-graph capture (vLLM's
warm-up / profile run does that before capture): scale = amax(row) / 448, codes = E4M3(row / scale), kept beside
the bf16 weight (which prefill, M > 16, still reads). During capture an unseen weight falls back to bf16 and is
counted (logged once), so a graph never re-quantizes. The kernel reads E4M3 bytes, widens to bf16 in registers
(exact), runs the same bf16 tensor-core dot with fp32 accumulation, then multiplies each output column by its
fp32 row scale: the only precision change is the weight rounding (~2.5e-2 relative per output vs 2e-3 for bf16
output rounding, measured in host/gemv_bench.py). Weights must not change after their first GEMV (true here:
the drafter refreshes its derived head before any forward).
Idea credit: Ingine's --dense-fp8 recipe (per-row E4M3 scales), Apache-2.0; code written fresh.
  python3 -I patch_fp8dense.py      (inside the image; anchors must match exactly once)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/gemv.py"
text = PATH.read_text()

KERNEL = '''

@triton.jit
def _e22_gemv_fp8_kernel(
    X,
    W,
    S,
    B,
    Y,
    M,
    N,
    K,
    SX,
    SW,
    SY,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))
    acc *= tl.load(S + cols, cols < N, other=0)[None, :]
    if HAS_BIAS:
        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(
        Y + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


_E22_FP8 = __import__("os").environ.get("E22_DENSE_FP8", "0")
assert _E22_FP8 in ("0", "1"), f"E22_DENSE_FP8 must be 0 or 1, got {_E22_FP8!r}"
_E22_FP8 = _E22_FP8 == "1"
_E22_FP8_WEIGHTS: dict = {}
_E22_FP8_MISSES = [0]
_E22_FP8_SKIPPED = [0]


def _e22_fp8_weight(weight: torch.Tensor):
    """(uint8 E4M3 codes, fp32 row scales) for a bf16 weight, quantized on first use; None during capture."""
    key = (weight.data_ptr(), tuple(weight.shape), weight.stride(0))
    hit = _E22_FP8_WEIGHTS.get(key)
    if hit is not None:
        return hit
    # Allowlist: only model parameters (or views of one, e.g. attention's q/k/v row slices) are cached. A weight
    # built per call has a fresh data_ptr each time; caching it would leak a copy per call.
    base = weight if weight._base is None else weight._base
    if not isinstance(base, torch.nn.Parameter):
        _E22_FP8_SKIPPED[0] += 1
        if _E22_FP8_SKIPPED[0] == 1:
            from vllm.logger import init_logger

            init_logger(__name__).warning("E22_DENSE_FP8: non-parameter weight %s stays bf16", tuple(weight.shape))
        return None
    if torch.cuda.is_current_stream_capturing():
        _E22_FP8_MISSES[0] += 1
        if _E22_FP8_MISSES[0] == 1:
            from vllm.logger import init_logger

            init_logger(__name__).warning("E22_DENSE_FP8: weight %s first seen in capture; bf16 there", key[1:])
        return None
    # Row chunks bound the fp32 temporaries (~110 MB): this runs inside vLLM's memory-profiling pass, whose peak is
    # charged to the KV-cache budget (whole-matrix temporaries of the 0.9 GB head cost ~10 GB of KV cache).
    rows = weight.shape[0]
    codes = torch.empty(weight.shape, dtype=torch.uint8, device=weight.device)
    scale = torch.empty(rows, dtype=torch.float32, device=weight.device)
    for start in range(0, rows, 4096):
        w = weight[start : start + 4096].float()
        s = (w.abs().amax(1) / 448.0).clamp_min(1e-30)
        scale[start : start + 4096] = s
        codes[start : start + 4096] = (w / s[:, None]).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        del w, s
    # Return the chunk temporaries' cached blocks: vLLM sizes the KV cache from device memory after warm-up and
    # capture, and the leftover reservations otherwise cost ~0.3-4 GB (measured: 6.52 GiB KV vs 6.79 needed).
    torch.cuda.empty_cache()
    assert codes.shape == weight.shape and codes.is_contiguous() and scale.shape == (rows,)
    hit = (codes, scale, weight)  # keep the bf16 weight alive so its data_ptr is never reused
    _E22_FP8_WEIGHTS[key] = hit
    total = sum(c.numel() + 4 * s.numel() for c, s, _ in _E22_FP8_WEIGHTS.values())
    if total >> 28 != (total - codes.numel() - 4 * rows) >> 28:  # log every 256 MB
        from vllm.logger import init_logger

        init_logger(__name__).warning("E22_DENSE_FP8: %d weights, %.2f GB of FP8 copies (skipped %d)",
                                      len(_E22_FP8_WEIGHTS), total / 1e9, _E22_FP8_SKIPPED[0])
    return hit


def _e22_fp8_config(n: int, k: int) -> tuple[int, int, int, int]:
    """(BN, BK, warps, stages) from host/gemv_bench.py on the 5090."""
    if n > 100_000:
        return 32, 128, 4, 3
    if n <= 1024 or k >= 9216:
        return 16, 256, 4, 4 if n > 1024 else 3
    if n >= 9216:
        return 32, 128, 4, 4
    return 32, 256, 4, 4
'''

anchor = "\n\ndef sm12x_bf16_gemv(\n"
assert text.count(anchor) == 1, "sm12x_bf16_gemv anchor"
text = text.replace(anchor, KERNEL + anchor)

old = """    if m:
        _gemv_kernel[(triton.cdiv(n, _BN),)](
"""
new = """    if m and _E22_FP8:
        q = _e22_fp8_weight(weight)
        if q is not None:
            bn, bk, warps, stages = _e22_fp8_config(n, k)
            _e22_gemv_fp8_kernel[(triton.cdiv(n, bn),)](
                x2,
                q[0],
                q[1],
                bias,
                out,
                m,
                n,
                k,
                x2.stride(0),
                q[0].stride(0),
                out.stride(0),
                HAS_BIAS=bias is not None,
                BN=bn,
                BK=bk,
                MP=16,
                num_warps=warps,
                num_stages=stages,
            )
            return out.view(*lead, n)
    if m:
        _gemv_kernel[(triton.cdiv(n, _BN),)](
"""
assert text.count(old) == 1, "launch anchor"
text = text.replace(old, new)
assert "weight.stride(0)" in text and "x2.stride(-1)" not in text
PATH.write_text(text)
print(f"patched {PATH} (E22_DENSE_FP8 option)")
