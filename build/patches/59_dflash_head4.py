# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM model_executor/models/qwen3_dflash2.py and v1/worker/gpu/spec_decode/dflash2/speculator.py
# (after patches 54 and 58; installed over their FP8 head hook, its fallback).
"""E22 DFlash 2 candidate head in 4 bits (E22_DFLASH_HEAD4=1; E22_DFLASH_HEAD4_G group size, default 128).

The drafter takes each draft position's top 16 candidates from the target's full head (its FP8 copy: 0.46 GB read
per step, ~280 us at one stream). With E22_DFLASH_HEAD4=1 it reads a drafter-only W4A16 copy instead: symmetric
4-bit codes with one bf16 scale per group of E22_DFLASH_HEAD4_G weights (scale = amax / 7), quantized at load from
the bf16 head (~0.25 GB) and stored tile-major (64 rows per tile, each group's codes contiguous; a byte holds k in
its low nibble and k + G/2 in its high one). The kernel turns each code c into bf16 128 + c by OR-ing it into the
mantissa and subtracting 136 in bf16 (exact), takes one dot per half group with the bf16 activations and applies the
group scale in fp32. The target head is untouched and all 201k tokens stay candidates. Only the drafts change. Up to
32 rows (4 streams); larger batches use the FP8 head. Head GEMV microbench (group 128): 170 us at 1-2 streams,
185 us at 3-4. Greedy gbench 1x4 short: 1.695 -> 1.655 s/stream (group 128; 64: 1.673), acceptance unchanged
within noise.
  python3 -I 59_dflash_head4.py      (inside the image, after 54 and 58)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent
HELPERS = '''

@triton.jit
def _e22_gemv_w4t_kernel(X, W, S, Y, M, N, K, SX, SY,
                         G: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr):
    # E22_DFLASH_HEAD4 (patch 59): y = x @ W.T for tile-major 4-bit W (N/BN, K/2, BN) uint8 (codes + 8; a byte
    # holds k and k + G/2 of its group) with bf16 group scales S (N/BN, K/G, BN); fp32 accumulation.
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    cm = cols < N
    lane = tl.arange(0, BN)
    rows = tl.arange(0, MP)
    rm = rows < M
    HG: tl.constexpr = G // 2
    wt = W + pid.to(tl.int64) * (K // 2) * BN
    st = S + pid.to(tl.int64) * (K // G) * BN
    off = tl.full((), -136.0, tl.bfloat16)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        for g in tl.static_range(BK // G):
            kb = (k0 + g * G) // 2 + tl.arange(0, HG)
            w8 = tl.load(wt + kb[:, None] * BN + lane[None, :], eviction_policy="evict_first")
            s = tl.load(st + ((k0 + g * G) // G) * BN + lane, eviction_policy="evict_first")
            # bf16 bits 0x4300 | c = 128 + c, then + (-136) in bf16: exactly the code q = c - 8 in [-8, 7]
            lo = ((w8 & 15).to(tl.uint16) | 0x4300).to(tl.bfloat16, bitcast=True) + off
            hi = ((w8 >> 4).to(tl.uint16) | 0x4300).to(tl.bfloat16, bitcast=True) + off
            kk = k0 + g * G + tl.arange(0, HG)
            xe = tl.load(X + rows[:, None] * SX + kk[None, :], rm[:, None], other=0, eviction_policy="evict_last")
            xo = tl.load(X + rows[:, None] * SX + kk[None, :] + HG, rm[:, None], other=0,
                         eviction_policy="evict_last")
            acc += (tl.dot(xe, lo) + tl.dot(xo, hi)) * s[None, :].to(tl.float32)
    tl.store(Y + rows[:, None] * SY + cols[None, :], acc.to(Y.dtype.element_ty), rm[:, None] & cm[None, :])


@torch.no_grad()
def _e22_quantize_w4t(weight: torch.Tensor, group: int, bn: int = 64):
    """Tile-major (codes (N/bn, K/2, bn) uint8, scales (N/bn, K/group, bn) bf16); padded rows are zero."""
    n, k = weight.shape
    assert group >= 32 and group & (group - 1) == 0 and k % group == 0, (group, k)
    tiles = triton.cdiv(n, bn)
    packed = torch.empty((tiles, k // 2, bn), dtype=torch.uint8, device=weight.device)
    scales = torch.empty((tiles, k // group, bn), dtype=torch.bfloat16, device=weight.device)
    h, chunk = group // 2, 128 * bn  # bounded fp32 temporaries, written tile-major per chunk
    for r in range(0, n, chunk):
        w = weight[r : r + chunk].float()
        if w.shape[0] % bn:  # last tile: zero rows (code 8, scale 0)
            w = torch.nn.functional.pad(w, (0, 0, 0, bn - w.shape[0] % bn))
        w = w.view(-1, k // group, group)
        s = (w.abs().amax(-1) / 7.0).clamp_min(1e-30).to(torch.bfloat16)
        q = (w / s.float()[..., None]).round().clamp_(-7, 7).to(torch.int32).add_(8)
        q = (q[..., :h] | (q[..., h:] << 4)).to(torch.uint8).view(-1, bn, k // 2)
        t0 = r // bn
        packed[t0 : t0 + q.shape[0]] = q.transpose(1, 2)
        scales[t0 : t0 + q.shape[0]] = s.view(-1, bn, k // group).transpose(1, 2)
        del w, s, q
    if n % bn:
        scales[-1, :, n % bn :] = 0
    return packed, scales


def e22_dflash_head4(model: nn.Module, group: int) -> float:
    """E22_DFLASH_HEAD4 (patch 59): the candidate head on a 4-bit copy of the (still bf16) head; returns GB."""
    proc = model.candidate_logits_processor
    weight = model.lm_head.weight
    assert weight.dtype == torch.bfloat16 and weight.is_cuda and weight.ndim == 2 and weight.stride(1) == 1, (
        "needs the bf16 head")
    assert getattr(model.lm_head, "tp_size", 1) == 1 and getattr(model.lm_head, "bias", None) is None
    n, k = weight.shape
    packed, scales = _e22_quantize_w4t(weight.data, group)
    bk = 128 if group <= 128 and k % 128 == 0 else group
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_head, head = proc._apply_head, model.lm_head

    def _e22_apply_head4(lm_head, hidden_states, embedding_bias):
        x = hidden_states
        if (embedding_bias is None and lm_head is head and x.dim() == 2 and x.dtype == torch.bfloat16
                and x.stride(-1) == 1 and x.device == packed.device and 0 < x.shape[0] <= 32 and x.shape[1] == k):
            y = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
            _e22_gemv_w4t_kernel[(packed.shape[0],)](
                x, packed, scales, y, x.shape[0], n, k, x.stride(0), y.stride(0),
                G=group, BN=packed.shape[2], BK=bk, MP=16 if x.shape[0] <= 16 else 32,
                num_warps=2 if x.shape[0] <= 16 else 4, num_stages=3,
            )
            return y
        return base_head(lm_head, hidden_states, embedding_bias)

    proc._apply_head = _e22_apply_head4
    return (packed.numel() + 2 * scales.numel()) / 1e9

'''
EDITS = {
    "model_executor/models/qwen3_dflash2.py": [
        ("\n_E22_DFLASH_LINEAR_BASE = None\n", HELPERS + "\n_E22_DFLASH_LINEAR_BASE = None\n"),
    ],
    "v1/worker/gpu/spec_decode/dflash2/speculator.py": [
        (
            "*e22_dflash_ctx(model))\n        return model\n",
            "*e22_dflash_ctx(model))\n"
            "        if (_e22_os.environ.get(\"E22_DFLASH_HEAD4\", \"0\") == \"1\"  # E22 patch 59: over the FP8 head\n"
            "                and getattr(model, \"_e22_hot\", None) is None and not self.context_kv_only):\n"
            "            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_head4\n"
            "            from vllm.logger import init_logger\n"
            "            init_logger(__name__).warning(\"E22_DFLASH_HEAD4: 4-bit candidate head, %.3f GB\", e22_dflash_head4(\n"
            "                model, int(_e22_os.environ.get(\"E22_DFLASH_HEAD4_G\", \"128\"))))\n"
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
    print(f"patched {path} (E22_DFLASH_HEAD4)")
