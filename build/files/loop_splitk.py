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

MAX_T = 16
_BK = 128


@triton.jit
def _down_partial_kernel(X, W, P, T, K, KCHUNK, sx_s, sx_t, sw_s, sw_r, R: tl.constexpr, MP: tl.constexpr,
                         BK: tl.constexpr):
    s = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    rows = tl.arange(0, MP)
    cols = tl.arange(0, R)
    acc = tl.zeros((MP, R), tl.float32)
    k_lo = c * KCHUNK
    for k0 in range(0, KCHUNK, BK):
        ks = k_lo + k0 + tl.arange(0, BK)
        x = tl.load(X + s * sx_s + rows[:, None] * sx_t + ks[None, :], (rows[:, None] < T) & (ks[None, :] < K), other=0)
        w = tl.load(W + s * sw_s + cols[None, :] * sw_r + ks[:, None], ks[:, None] < K, other=0)
        acc += tl.dot(x, w)
    nc = tl.num_programs(1)
    tl.store(P + ((s * nc + c) * MP + rows[:, None]) * R + cols[None, :], acc)


@triton.jit
def _down_reduce_kernel(P, Y, T, NC, sy_s, sy_t, R: tl.constexpr, MP: tl.constexpr):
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
    part = torch.empty((s, nc, MAX_T, r), device=x.device, dtype=torch.float32)
    y = torch.empty((s, t, r), device=x.device, dtype=torch.bfloat16)
    _down_partial_kernel[(s, nc)](x, w, part, t, k, kchunk, x.stride(0), x.stride(1), w.stride(0), w.stride(1),
                                  R=r, MP=MAX_T, BK=_BK, num_warps=4)
    _down_reduce_kernel[(s, t)](part, y, t, nc, y.stride(0), y.stride(1), R=r, MP=MAX_T, num_warps=1)
    return y
