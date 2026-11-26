# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Adds to / modifies vLLM models/inkling2/nvidia/ops/fused_gate.py (new file) (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 track B, fusion 2: the loop message controller's tail in one kernel, for up to MAX_T rows (SM120).

vLLM's `Inkling2LoopDecoderLayer.blend` (with the phase-1 split-K `down`) launches 5-6 kernels per call, 48 calls
per decode step: pair_rms_norm, split-K partials, split-K reduce, a cuBLAS/cutlass GEMM for `[gain; forget]`
(plus its own split-K reduce at some sizes) and blend_rms_norm. Here it is three:

  _pair_kernel (vLLM's `ops/loop.py::_pair_rms_norm_kernel` statements, launched with PDL)
  -> _down_partial_kernel: bf16 pair (S, T, 2D) x down (S, r, 2D) into fp32 K-chunk partials, 16-row groups
  -> _gate_tail_kernel:    fixed-order partial sum -> bf16 h (the reference's rounding point), then per 16-row group
                           and column tile: gain/forget = h @ W^T on tensor cores (fp32 accumulate, not rounded),
                           tanh, (1 - tanh(forget)) * dest + tanh(gain) * message unfused in fp32, row sum of
                           squares; second sweep applies the RMSNorm and rounds to bf16 once.

Same math and the same rounding points as the reference chain; what differs is fp32 summation order only (the
[gain; forget] GEMM's K order vs cuBLAS, and the row sum of squares taken tile by tile). `h` is bit-identical to
phase 1's `loop_splitk.low_m_bmm_nt` for T <= 16 (same K chunks, same fixed-order reduce) and extends it to
MAX_T rows. The partial kernel is phase 1's (scripts/loop_splitk.py) with a row-group grid axis. The fused
message-gate idea follows ingine's `message_gates` kernel (satellitedown, Apache-2.0, native/KERNELS.md); no ingine
code is copied. The blend/norm statements are vLLM's `ops/loop.py::_blend_rms_norm_kernel` (Apache-2.0, Copyright
contributors to the vLLM project).
"""

import torch

from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL_CHAIN_CX as _E22B_PDL_CHAIN
from vllm.models.inkling2.nvidia.ops.norm import rsqrt
from vllm.triton_utils import tl, tldevice, triton

MAX_T = 64
_MP = 16  # rows per group (the tensor-core tile)
_BK = 128
_BD = 256


@triton.jit
def _pair_kernel(Dest, Message, Out, stride_dest_s, T, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    # With E22B_PDL_CHAIN every kernel of the chain lets its dependent start before its own wait: none of them
    # reads anything before the wait, and the chain's last dependent (a GEMV or the router) only prefetches weights.
    if _E22B_PDL_CHAIN:
        tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
    message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)
    dest_rstd = rsqrt(tl.div_rn(tl.sum(dest * dest), D) + eps)
    message_rstd = rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)
    out = Out + (s * T + t) * (2 * D)
    tl.store(out + cols, (dest * dest_rstd).to(Out.dtype.element_ty), mask)
    tl.store(out + D + cols, (message * message_rstd).to(Out.dtype.element_ty), mask)


@triton.jit
def _down_partial_kernel(X, W, P, T, TP, K, KCHUNK, sx_s, sx_t, sw_s, sw_r, R: tl.constexpr, MP: tl.constexpr,
                         BK: tl.constexpr):
    if _E22B_PDL_CHAIN:
        tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    s = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    rows = tl.program_id(2) * MP + tl.arange(0, MP)
    cols = tl.arange(0, R)
    acc = tl.zeros((MP, R), tl.float32)
    k_lo = c * KCHUNK
    for k0 in range(0, KCHUNK, BK):
        ks = k_lo + k0 + tl.arange(0, BK)
        x = tl.load(X + s * sx_s + rows[:, None] * sx_t + ks[None, :], (rows[:, None] < T) & (ks[None, :] < K), other=0)
        w = tl.load(W + s * sw_s + cols[None, :] * sw_r + ks[:, None], ks[:, None] < K, other=0)
        acc += tl.dot(x, w)
    nc = tl.num_programs(1)
    tl.store(P + ((s * nc + c) * TP + rows[:, None]) * R + cols[None, :], acc)


@triton.jit
def _gate_tail_kernel(P, Dest, Message, WGF, NormW, Scratch, Out, T, TP, NC, stride_dest_s, stride_gf_s, stride_w_s,
                      norm_eps, D: tl.constexpr, R: tl.constexpr, MP: tl.constexpr, BD: tl.constexpr):
    if _E22B_PDL_CHAIN:
        tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    s = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * MP + tl.arange(0, MP)
    rmask = rows < T
    rcols = tl.arange(0, R)
    acc = tl.zeros((MP, R), tl.float32)
    for c in range(0, NC):  # fixed order: deterministic
        acc += tl.load(P + ((s * NC + c) * TP + rows[:, None]) * R + rcols[None, :])
    h = acc.to(tl.bfloat16)  # the reference's bf16 `hidden`

    row_off = (s * T + rows.to(tl.int64))[:, None] * D
    dest_off = s * stride_dest_s + rows.to(tl.int64)[:, None] * D
    sum_sq = tl.zeros((MP,), tl.float32)
    for d0 in range(0, D, BD):
        dcols = d0 + tl.arange(0, BD)
        dmask = dcols < D
        mask = rmask[:, None] & dmask[None, :]
        wg = tl.load(WGF + s * stride_gf_s + dcols[None, :] * R + rcols[:, None], dmask[None, :], other=0)
        wf = tl.load(WGF + s * stride_gf_s + (D + dcols)[None, :] * R + rcols[:, None], dmask[None, :], other=0)
        gain = tldevice.tanh(tl.dot(h, wg))
        forget = tldevice.tanh(tl.dot(h, wf))
        dest = tl.load(Dest + dest_off + dcols[None, :], mask, other=0)
        message = tl.load(Message + row_off + dcols[None, :], mask, other=0)
        x = (1.0 - forget) * dest + gain * message
        sum_sq += tl.sum(x * x, axis=1)
        tl.store(Scratch + row_off + dcols[None, :], x, mask)
    rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
    for d0 in range(0, D, BD):
        dcols = d0 + tl.arange(0, BD)
        dmask = dcols < D
        mask = rmask[:, None] & dmask[None, :]
        x = tl.load(Scratch + row_off + dcols[None, :], mask, other=0)
        y = x * rstd[:, None]
        y = y * tl.load(NormW + s * stride_w_s + dcols, dmask, other=0).to(tl.float32)[None, :]
        tl.store(Out + row_off + dcols[None, :], y.to(Out.dtype.element_ty), mask)


def fusable(dest: torch.Tensor, message: torch.Tensor, down: torch.Tensor, gain_forget: torch.Tensor) -> bool:
    s, t, d = message.shape
    return (0 < t <= MAX_T and down.dtype == gain_forget.dtype == torch.bfloat16
            and down.shape[0] == s and down.shape[1] in (16, 32, 64, 128) and down.shape[2] == 2 * d
            and gain_forget.shape == (s, 2 * d, down.shape[1]) and down.stride(2) == 1 and gain_forget.is_contiguous()
            and dest.dtype == message.dtype == torch.float32)


def fused_blend(dest: torch.Tensor, message: torch.Tensor, down: torch.Tensor, gain_forget: torch.Tensor,
                norm_weight: torch.Tensor, norm_eps: float) -> torch.Tensor:
    """bf16 `(S, T, D)`: `blend_rms_norm(dest, message, bmm(bmm(pair_rms_norm(dest, message), down^T),
    gain_forget^T), norm_weight, norm_eps)` with `down` `(S, r, 2D)` and `gain_forget` `(S, 2D, r)` bf16."""
    s, t, d = message.shape
    assert fusable(dest, message, down, gain_forget), (dest.shape, message.shape, down.shape, gain_forget.shape)
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert norm_weight.shape == (s, d) and norm_weight.stride(1) == 1
    r, k = down.shape[1], 2 * d
    pair = torch.empty((s, t, k), device=message.device, dtype=torch.bfloat16)
    _pair_kernel[(s, t)](dest, message, pair, dest.stride(0), t, 1e-6, D=d, BLOCK=triton.next_power_of_2(d),
                         num_warps=8, launch_pdl=True)
    groups = triton.cdiv(t, _MP)
    tp = groups * _MP
    nc = max(1, min(32, triton.cdiv(k, 2 * _BK)))
    kchunk = triton.cdiv(triton.cdiv(k, nc), _BK) * _BK
    nc = triton.cdiv(k, kchunk)
    part = torch.empty((s, nc, tp, r), device=message.device, dtype=torch.float32)
    scratch = torch.empty((s, t, d), device=message.device, dtype=torch.float32)
    out = torch.empty((s, t, d), device=message.device, dtype=torch.bfloat16)
    _down_partial_kernel[(s, nc, groups)](pair, down, part, t, tp, k, kchunk, pair.stride(0), pair.stride(1),
                                         down.stride(0), down.stride(1), R=r, MP=_MP, BK=_BK, num_warps=4,
                                         launch_pdl=True)
    _gate_tail_kernel[(s, groups)](part, dest, message, gain_forget, norm_weight, scratch, out, t, tp, nc,
                                   dest.stride(0), gain_forget.stride(0), norm_weight.stride(0), norm_eps,
                                   D=d, R=r, MP=_MP, BD=_BD, num_warps=8, num_stages=1, enable_fp_fusion=False,
                                   launch_pdl=True)  # num_stages=1 fits sm_120's 101 KB smem
    return out
