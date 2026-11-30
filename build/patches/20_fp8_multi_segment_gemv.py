# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 FP8 multi-segment GEMV (E22_FP8_MSEG=1): patch 10's one-launch q / k / v projection for the FP8 weights.

On a looped visit the q side, k and v projections take three different inputs, so `Inkling2Attention._project`
runs three GEMVs. Patch 10 fuses them, but only for bf16 weights (`e22_gemv3` returns None under E22_DENSE_FP8).
Measured at 1 stream in mode 2 (torch profiler, 28 such visits per step): the q side takes 11.9 us
(205 programs), and k and v take 4.9 us each (64 programs of 16 rows, 2.4 MB each, ~0.5 TB/s). That is ~21.7 us.
The same 8608 rows as one launch (the prelude/coda visits' fused qkvr) take 14.8 us.

With E22_FP8_MSEG=1, `e22_gemv3` runs the three segments as one launch of the FP8 GEMV body. It uses the fused
qkvr's tile (BN 32, BK 256, 4 warps, 4 stages), so the grid is 205 + 32 + 32 programs. Each program picks its
segment's input row, its weight rows and scales, and its output columns. Every output element takes the same
BK-chunked fp32 dot product as the separate launches, so outputs are expected to be bit-identical (the gate
records check it). Allowlist: FP8 dense mode on, the three inputs are bf16 with the same row count <= MAX_M, and
each (input, weight slice) passes `use_sm12x_bf16_gemv`. Otherwise it returns None and the caller takes the
three-launch path.
  python3 -I 20_fp8_multi_segment_gemv.py      (inside the image, after patches 10, 15 and 17)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/gemv.py"

TAIL = '''

_E22_FP8_MSEG = __import__("os").environ.get("E22_FP8_MSEG", "0")
assert _E22_FP8_MSEG in ("0", "1"), f"E22_FP8_MSEG must be 0 or 1, got {_E22_FP8_MSEG!r}"
_E22_FP8_MSEG = _E22_FP8_MSEG == "1"


@triton.jit
def _e22_gemv3_fp8_kernel(
    X0,
    X1,
    X2,
    W,
    S,
    Y,
    M,
    N0,
    N1,
    N2,
    R1,
    R2,
    C1,
    C2,
    P0,
    P01,
    K,
    SX0,
    SX1,
    SX2,
    SW,
    SY,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MP: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    # Segment s = 0, 1, 2 owns programs [0, P0), [P0, P01), [P01, grid); its weight rows and scales start at
    # 0 / R1 / R2 and its output columns at 0 / C1 / C2. The body is _e22_gemv_fp8_kernel's.
    pid = tl.program_id(0)
    if pid < P0:
        X = X0
        SX = SX0
        N = N0
        Wb = W
        Sb = S
        Yb = Y
        lp = pid
    elif pid < P01:
        X = X1
        SX = SX1
        N = N1
        Wb = W + R1.to(tl.int64) * SW
        Sb = S + R1
        Yb = Y + C1
        lp = pid - P0
    else:
        X = X2
        SX = SX2
        N = N2
        Wb = W + R2.to(tl.int64) * SW
        Sb = S + R2
        Yb = Y + C2
        lp = pid - P01
    cols = lp * BN + tl.arange(0, BN)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(
            Wb + cols[None, :].to(tl.int64) * SW + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        x = tl.load(
            X + rows[:, None] * SX + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))
    acc *= tl.load(Sb + cols, cols < N, other=0)[None, :]
    tl.store(
        Yb + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def _e22_gemv3_fp8(xs, weight, row_ranges):
    """E22_FP8_MSEG: the FP8 version of e22_gemv3 (same contract); None when the allowlist does not hold."""
    if weight.ndim != 2 or not all(0 <= r0 < r1 <= weight.shape[0] for r0, r1 in row_ranges):
        return None
    x2s = [x.reshape(-1, x.shape[-1]) for x in xs]
    m, k = x2s[0].shape
    if not (0 < m <= MAX_M and all(tuple(x2.shape) == (m, k) and x2.dtype == torch.bfloat16 for x2 in x2s)):
        return None
    if not all(use_sm12x_bf16_gemv(x, weight[r0:r1]) for x, (r0, r1) in zip(xs, row_ranges)):
        return None
    q = _e22_fp8_weight(weight)  # mode 2: the codes of the whole matrix; mode 1: quantized on first use
    if q is None:
        return None
    codes, scale = q[0], q[1]
    assert codes.shape[1] == k and codes.stride(1) == 1, (tuple(codes.shape), k)
    x2s = [x2 if x2.stride(1) == 1 else x2.contiguous() for x2 in x2s]
    assert row_ranges[0][0] == 0, row_ranges
    ns = [r1 - r0 for r0, r1 in row_ranges]
    out = torch.empty((m, sum(ns)), device=x2s[0].device, dtype=x2s[0].dtype)
    bn, bk, warps, stages = _e22_fp8_config(sum(ns), k)  # the fused-projection tile
    p0 = triton.cdiv(ns[0], bn)
    p01 = p0 + triton.cdiv(ns[1], bn)
    grid = p01 + triton.cdiv(ns[2], bn)
    _e22_gemv3_fp8_kernel[(grid,)](
        x2s[0],
        x2s[1],
        x2s[2],
        codes,
        scale,
        out,
        m,
        ns[0],
        ns[1],
        ns[2],
        row_ranges[1][0],
        row_ranges[2][0],
        ns[0],
        ns[0] + ns[1],
        p0,
        p01,
        k,
        x2s[0].stride(0),
        x2s[1].stride(0),
        x2s[2].stride(0),
        codes.stride(0),
        out.stride(0),
        BN=bn,
        BK=bk,
        MP=16 if m <= 16 else 32,
        USE_PDL=_E22_FP8_PDL,
        num_warps=warps,
        num_stages=stages,
        launch_pdl=_E22_FP8_PDL,
    )
    c1, c2 = ns[0], ns[0] + ns[1]
    return out[:, :c1], out[:, c1:c2], out[:, c2:]
'''

OLD = "    if not _E22_MSEG or _E22_FP8 or len(xs) != 3 or len(row_ranges) != 3:\n        return None\n"
NEW = (
    "    if _E22_FP8 and _E22_FP8_MSEG and len(xs) == 3 and len(row_ranges) == 3:\n"
    "        return _e22_gemv3_fp8(xs, weight, row_ranges)\n" + OLD
)
text = PATH.read_text()
for anchor in ("def _e22_gemv_fp8_kernel(", "_E22_FP8_PDL = __import__", "def e22_gemv3(", "def _e22_fp8_weight("):
    if text.count(anchor) != 1:
        raise SystemExit(f"gemv.py: expected exactly one {anchor!r} (apply patches 07, 10, 15 and 17 first)")
if text.count(OLD) != 1:
    raise SystemExit(f"gemv.py: anchor not found exactly once: {OLD[:60]!r}")
PATH.write_text(text.replace(OLD, NEW) + TAIL)
print(f"patched {PATH} (E22_FP8_MSEG)")
