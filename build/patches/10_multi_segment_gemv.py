# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py, models/inkling2/nvidia/attention.py (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 phase 4: one launch for a looped visit's three projections (E22_MSEG=1; exact, bit-identical).

In a loop pass after the first, each core layer's attention inputs are three different tensors (the q-side, k and v
streams of the message blend), so `Inkling2Attention._project` runs three low-M GEMVs back to back: the q side
(6560 rows, 205 programs, ~20 us) and k and v (1024 rows each, 32 programs, ~5.3 us each, at ~0.9 TB/s because 32
programs leave most of the 170 SMs idle). That is 24 visits per step. Prelude/coda visits already run one 269-program
GEMV over the same 8608 weight rows in ~25.7 us.

With E22_MSEG=1 the three run as one launch over 205 + 32 + 32 programs: each program picks its segment's input row,
weight rows and output columns, then runs exactly the unpatched GEMV body (same tile, same K order, same MP, same
Track B PDL prefetch/wait), so every output element is computed by the same instruction sequence as before. The
three outputs land in one row buffer [q side | k | v]; k and v are column views of it, the same layout the
single-input path already returns.
Idea credit: Ingine's multi-segment projection GEMV (native/src/kernels/dense, Apache-2.0); code written fresh.
Allowlist: used only when E22_MSEG=1, E22_DENSE_FP8 is off, there is no LoRA, and all three (input, weight) pairs
pass `use_sm12x_bf16_gemv` with the same row count; everything else takes the unpatched path.
  python3 -I patch_mseg.py      (inside the image, after patch_pdl.py / patch_fp8dense.py / patch_gemv_maxm.py)
"""
from pathlib import Path

import vllm

D = Path(vllm.__file__).parent / "models/inkling2/nvidia"

GEMV_TAIL = '''

_E22_MSEG = __import__("os").environ.get("E22_MSEG", "0")
assert _E22_MSEG in ("0", "1"), f"E22_MSEG must be 0 or 1, got {_E22_MSEG!r}"
_E22_MSEG = _E22_MSEG == "1"


@triton.jit
def _e22_gemv3_kernel(
    X0,
    X1,
    X2,
    W,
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
    PF: tl.constexpr = 0,
    USE_PDL: tl.constexpr = False,
):
    # E22 phase 4: segment s = 0, 1, 2 owns programs [0, P0), [P0, P01), [P01, grid); weight rows start at
    # 0 / R1 / R2 and output columns at 0 / C1 / C2. The body below is _gemv_kernel's, on the segment's
    # X / N / SX and the shifted W / Y bases.
    pid = tl.program_id(0)
    if pid < P0:
        X = X0
        SX = SX0
        N = N0
        Wb = W
        Yb = Y
        lp = pid
    elif pid < P01:
        X = X1
        SX = SX1
        N = N1
        Wb = W + R1.to(tl.int64) * SW
        Yb = Y + C1
        lp = pid - P0
    else:
        X = X2
        SX = SX2
        N = N2
        Wb = W + R2.to(tl.int64) * SW
        Yb = Y + C2
        lp = pid - P01
    cols = lp * BN + tl.arange(0, BN)
    if PF > 0:
        lines = tl.arange(0, PF) * 64
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
            "=r,l,r",
            [
                Wb + cols[:, None].to(tl.int64) * SW + lines[None, :],
                ((cols[:, None] < N) & (lines[None, :] < K)).to(tl.int32),
            ],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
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
        acc += tl.dot(x, w)
    tl.store(
        Yb + rows[:, None] * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def e22_gemv3(xs, weight, row_ranges):
    """E22 phase 4: bf16 `[x_s @ weight[r0_s:r1_s].T for s in 0..2]` in one launch, as column views
    of one `(m, sum n_s)` buffer; None when the allowlist does not hold (caller takes the 3-launch path)."""
    if not _E22_MSEG or _E22_FP8 or len(xs) != 3 or len(row_ranges) != 3:
        return None
    x2s = [x.reshape(-1, x.shape[-1]) for x in xs]
    m, k = x2s[0].shape
    ns = [r1 - r0 for r0, r1 in row_ranges]
    ok = (
        weight.ndim == 2
        and weight.stride(1) == 1
        and all(0 <= r0 < r1 <= weight.shape[0] for r0, r1 in row_ranges)
        and all(tuple(x2.shape) == (m, k) for x2 in x2s)
        and all(use_sm12x_bf16_gemv(x, weight[r0:r1]) for x, (r0, r1) in zip(xs, row_ranges))
    )
    if not ok:
        return None
    assert row_ranges[0][0] == 0 and 0 < m <= MAX_M, (row_ranges, m)
    out = torch.empty((m, sum(ns)), device=x2s[0].device, dtype=x2s[0].dtype)
    p0 = triton.cdiv(ns[0], _BN)
    p01 = p0 + triton.cdiv(ns[1], _BN)
    grid = p01 + triton.cdiv(ns[2], _BN)
    _e22_gemv3_kernel[(grid,)](
        x2s[0],
        x2s[1],
        x2s[2],
        weight,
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
        weight.stride(0),
        out.stride(0),
        BN=_BN,
        BK=_BK,
        MP=16 if m <= 16 else 32,
        # Track B's per-launch prefetch rule, on each segment's own matrix size (all three are far below it).
        PF=(
            triton.next_power_of_2(triton.cdiv(k, 64))
            if _E22B_PDL and all(2 * n * k <= _PF_MAX_BYTES for n in ns)
            else 0
        ),
        USE_PDL=_E22B_PDL,
        num_warps=4,
        launch_pdl=_E22B_PDL,
    )
    c1, c2 = ns[0], ns[0] + ns[1]
    return out[:, :c1], out[:, c1:c2], out[:, c2:]
'''

ATTN_OLD = (
    "        projected = linear(x_q, weight[: sum(self.q_side_splits)])\n"
    "        k = linear(x_k, weight[q_side:k_end])\n"
    "        v = linear(x_v, weight[k_end : k_end + kv_size])\n"
)
ATTN_NEW = (
    "        fused = None\n"
    "        if not _e22_has_lora(self.qkvr):\n"
    "            # E22 phase 4 (E22_MSEG): the three projections in one launch; None -> unpatched path.\n"
    "            fused = _e22_gemv3(\n"
    "                (x_q, x_k, x_v),\n"
    "                weight,\n"
    "                ((0, sum(self.q_side_splits)), (q_side, k_end), (k_end, k_end + kv_size)),\n"
    "            )\n"
    "        if fused is not None:\n"
    "            projected, k, v = fused\n"
    "            return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]\n"
) + ATTN_OLD
ATTN_IMPORT_OLD = "from .ops.linear import linear\n"
ATTN_IMPORT_NEW = (
    "from .ops.linear import linear\n"
    "from .ops.gemv import e22_gemv3 as _e22_gemv3\n\n\n"
    "def _e22_has_lora(layer) -> bool:\n"
    "    # E22_MSEG fuses only a layer without LoRA (add_linear_lora's own test; its deltas need the 3-launch path).\n"
    "    from vllm.lora.layers import BaseLayerWithLoRA\n\n"
    "    return isinstance(layer, BaseLayerWithLoRA)\n"
)

gemv = D / "ops/gemv.py"
text = gemv.read_text()
for anchor in ("def use_sm12x_bf16_gemv(", "_E22_FP8 = _E22_FP8 == \"1\"\n", "_PF_MAX_BYTES = 48 << 20\n",
               "from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL as _E22B_PDL\n"):
    if text.count(anchor) != 1:
        raise SystemExit(f"gemv.py: expected exactly one {anchor!r} (apply patch_pdl/fp8dense/gemv_maxm first)")
gemv.write_text(text + GEMV_TAIL)
print(f"patched {gemv} (+e22_gemv3)")

attn = D / "attention.py"
text = attn.read_text()
for old, new in ((ATTN_OLD, ATTN_NEW), (ATTN_IMPORT_OLD, ATTN_IMPORT_NEW)):
    if text.count(old) != 1:
        raise SystemExit(f"attention.py: anchor not found exactly once: {old[:70]!r}")
    text = text.replace(old, new)
attn.write_text(text)
print(f"patched {attn} (_project -> e22_gemv3 under E22_MSEG)")
