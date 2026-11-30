# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Adds to / modifies vLLM models/inkling2/nvidia/ops/loop_splitk.py (new file) (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 spike: split-K low-M batched projection for the Inkling2 loop message controllers' `down` step.

In `Inkling2LoopDecoderLayer.blend`, `torch.bmm(pair, down[streams].transpose(1, 2))` multiplies bf16 (S, T, 2D)
by (S, 2D, r) with r = 64. For S = 3 at decode sizes (T <= 16) cuBLAS picks a 6-CTA cutlass kernel without split-K
(~24 us per call, 24 calls per step: ~0.59 ms of an ~11 ms step on the RTX 5090). This computes the same product
with K split over many CTAs into fp32 partials and a fixed-order reduction (deterministic run to run), rounded to
bf16 once at the end like the bmm's fp32-accumulate-then-round. Only the summation order differs from cuBLAS.
Idea from ingine's fused message_gates kernel (satellitedown, Apache-2.0); no code copied.
"""

import torch

from vllm.triton_utils import tl, triton

# E22_SPLITK_MAX_T=32 also takes 17..32 rows (4 streams x 8 verify tokens) on a 32-row tile instead of torch.bmm.
# Rows <= 16 keep the 16-row tile, so their results are unchanged.
MAX_T = int(__import__("os").environ.get("E22_SPLITK_MAX_T", "16"))
assert MAX_T in (16, 32), f"E22_SPLITK_MAX_T must be 16 or 32, got {MAX_T}"
_BK = 128
# E22_SPLITK_PDL=1: `_down_partial_kernel` is PDL-launched behind `_pair_rms_norm_kernel` (which releases its
# dependents at entry under E22_PDL2) and loads its first static weight tile before the wait. Same products in the
# same order: bit-identical. Suggested by Gemini Neon review round 4.
_PDL_PY = __import__("os").environ.get("E22_SPLITK_PDL", "0")
assert _PDL_PY in ("0", "1"), f"E22_SPLITK_PDL must be 0 or 1, got {_PDL_PY!r}"
_PDL_PY = _PDL_PY == "1"
_PDL = tl.constexpr(_PDL_PY)
# E22_SPLITK_FUSE=1: no `_down_reduce_kernel` launch. Each partial CTA counts itself done on a per-stream counter
# (acq_rel); the last one sums the partials in the same fixed order, rounds to bf16 once and resets the counter.
# Bit-identical. The counters are allocated outside graph capture (first eager call); until then, two launches.
_FUSE = __import__("os").environ.get("E22_SPLITK_FUSE", "0")
assert _FUSE in ("0", "1"), f"E22_SPLITK_FUSE must be 0 or 1, got {_FUSE!r}"
_FUSE = _FUSE == "1"
_DONE: dict = {}
# E22_SPLITK_PF=1 (with E22_SPLITK_PDL): the partial kernel also L2-prefetches the rest of its weight chunk before the
# wait. E22_SPLITK_RTRIG=1: the (non-PDL) reduce kernel releases its PDL successors at entry, like patch 33's GEMVs;
# every such successor waits before its first store. Both bit-identical. Suggested by Gemini Neon review round 5.
_PF = tl.constexpr(__import__("os").environ.get("E22_SPLITK_PF", "0") == "1")
_RTRIG = tl.constexpr(__import__("os").environ.get("E22_SPLITK_RTRIG", "0") == "1" and _PDL_PY)


@triton.jit
def _down_partial_kernel(X, W, P, T, K, KCHUNK, sx_s, sx_t, sw_s, sw_r, R: tl.constexpr, MP: tl.constexpr,
                         BK: tl.constexpr, Y=None, Done=None, sy_s=0, sy_t=0, FUSE: tl.constexpr = False):
    s = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    rows = tl.arange(0, MP)
    cols = tl.arange(0, R)
    acc = tl.zeros((MP, R), tl.float32)
    k_lo = c * KCHUNK
    k_start = 0
    if _PDL:  # the first weight tile is static: load it, then wait for the predecessor's X
        ks = k_lo + tl.arange(0, BK)
        w = tl.load(W + s * sw_s + cols[None, :] * sw_r + ks[:, None], ks[:, None] < K, other=0)
        if _PF:  # the chunk's later weight tiles -> L2 (one 128-byte line = 64 bf16)
            pk = k_lo + BK + tl.arange(0, 2 * BK // 64) * 64
            tl.inline_asm_elementwise(
                "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
                "=r,l,r",
                [W + s * sw_s + cols[:, None] * sw_r + pk[None, :],
                 ((pk[None, :] < k_lo + KCHUNK) & (pk[None, :] < K) & (cols[:, None] < R)).to(tl.int32)],
                dtype=tl.int32,
                is_pure=False,
                pack=1,
            )
        tl.extra.cuda.gdc_wait()
        x = tl.load(X + s * sx_s + rows[:, None] * sx_t + ks[None, :], (rows[:, None] < T) & (ks[None, :] < K), other=0)
        acc += tl.dot(x, w)
        k_start = BK
    for k0 in range(k_start, KCHUNK, BK):
        ks = k_lo + k0 + tl.arange(0, BK)
        x = tl.load(X + s * sx_s + rows[:, None] * sx_t + ks[None, :], (rows[:, None] < T) & (ks[None, :] < K), other=0)
        w = tl.load(W + s * sw_s + cols[None, :] * sw_r + ks[:, None], ks[:, None] < K, other=0)
        acc += tl.dot(x, w)
    nc = tl.num_programs(1)
    tl.store(P + ((s * nc + c) * MP + rows[:, None]) * R + cols[None, :], acc)
    if FUSE:
        tl.debug_barrier()
        if tl.atomic_add(Done + s, 1, sem="acq_rel") == nc - 1:
            red = tl.zeros((MP, R), tl.float32)
            for ci in range(0, nc):  # fixed order, as _down_reduce_kernel
                red += tl.load(P + ((s * nc + ci) * MP + rows[:, None]) * R + cols[None, :], cache_modifier=".cg")
            tl.store(Y + s * sy_s + rows[:, None] * sy_t + cols[None, :], red.to(Y.dtype.element_ty),
                     rows[:, None] < T)
            tl.store(Done + s, 0)


@triton.jit
def _down_reduce_kernel(P, Y, T, NC, sy_s, sy_t, R: tl.constexpr, MP: tl.constexpr):
    if _RTRIG:
        tl.extra.cuda.gdc_launch_dependents()
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1)
    cols = tl.arange(0, R)
    acc = tl.zeros((R,), tl.float32)
    for c in range(0, NC):  # fixed order: deterministic
        acc += tl.load(P + ((s * NC + c) * MP + t) * R + cols)
    tl.store(Y + s * sy_s + t * sy_t + cols, acc.to(Y.dtype.element_ty))


def low_m_bmm_nt(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """bf16 (S, T, K) @ (S, R, K)^T -> bf16 (S, T, R) for T <= MAX_T; else torch.bmm."""
    s, t, k = x.shape
    if not (0 < t <= MAX_T and x.dtype == w.dtype == torch.bfloat16 and w.shape[0] == s and w.shape[2] == k
            and x.stride(2) == 1 and w.stride(2) == 1 and w.shape[1] in (16, 32, 64, 128)):
        return torch.bmm(x, w.transpose(1, 2))
    r = w.shape[1]
    nc = max(1, min(32, triton.cdiv(k, 2 * _BK)))
    kchunk = triton.cdiv(triton.cdiv(k, nc), _BK) * _BK
    nc = triton.cdiv(k, kchunk)
    mp = 16 if t <= 16 else 32
    part = torch.empty((s, nc, mp, r), device=x.device, dtype=torch.float32)
    y = torch.empty((s, t, r), device=x.device, dtype=torch.bfloat16)
    done = None
    if _FUSE and s <= 64:
        done = _DONE.get(x.device)
        if done is None and not torch.cuda.is_current_stream_capturing():
            done = _DONE[x.device] = torch.zeros(64, device=x.device, dtype=torch.int32)
    if done is not None:
        _down_partial_kernel[(s, nc)](x, w, part, t, k, kchunk, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                                      R=r, MP=mp, BK=_BK, Y=y, Done=done, sy_s=y.stride(0), sy_t=y.stride(1),
                                      FUSE=True, num_warps=4, launch_pdl=_PDL_PY)
        return y
    _down_partial_kernel[(s, nc)](x, w, part, t, k, kchunk, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                                  R=r, MP=mp, BK=_BK, num_warps=4, launch_pdl=_PDL_PY)
    _down_reduce_kernel[(s, t)](part, y, t, nc, y.stride(0), y.stride(1), R=r, MP=mp, num_warps=1)
    return y
