# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/loop.py and loop.py (Apache-2.0, Copyright the vLLM project).
"""E22 loop message controller: gain/forget projection as a PDL Triton kernel with the tanh (E22_GF_TRITON=1).

Each message blend computes `gain_forget = hidden @ W_gf.T` (bf16 (S, T, 64) x (S, 2D, 64) -> fp32) with torch.bmm
(a cuBLAS kernel: 48 launches per step that break the PDL chain), then `_blend_rms_norm_kernel` applies tanh to both
halves. With E22_GF_TRITON=1 a Triton kernel does the product (one K=64 tile; bitwise equal to torch.bmm on sm_120 for
S in (1, 3) and T = 1..32 except S = T = 1, which keeps torch.bmm) and the tanh (compiled without FP fusion, as the blend kernel was), launched with PDL:
it loads its static weight tile before the wait and lets the blend launch after it. The blend kernel (PRE_TANH) then
loads dest, message and the norm weight before its wait (complete: the blend only launches after the gain/forget
kernel has waited on its predecessor) and gain/forget after it. Same values, bit-identical.
Suggested by Gemini Neon review round 6.
  python3 -I 42_gain_forget.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
GF = '''

_E22_GF_TRITON = __import__("os").environ.get("E22_GF_TRITON", "0")
assert _E22_GF_TRITON in ("0", "1"), f"E22_GF_TRITON must be 0 or 1, got {_E22_GF_TRITON!r}"
_E22_GF_TRITON = _E22_GF_TRITON == "1"


@triton.jit
def _e22_gain_forget_kernel(
    H, W, Out, T, sh_s, sh_t, sw_s, sw_n, N: tl.constexpr, K: tl.constexpr, MP: tl.constexpr, BN: tl.constexpr
):
    # E22_GF_TRITON: tanh(hidden @ W.T) for one stream and BN columns (K fits in one tile).
    s = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    ks = tl.arange(0, K)
    w = tl.load(W + s * sw_s + cols[None, :].to(tl.int64) * sw_n + ks[:, None], cols[None, :] < N, other=0)  # static
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    h = tl.load(H + s * sh_s + rows[:, None] * sh_t + ks[None, :], rows[:, None] < T, other=0)
    acc = tldevice.tanh(tl.dot(h, w))
    tl.store(Out + (s * T + rows[:, None]) * N + cols[None, :], acc, (rows[:, None] < T) & (cols[None, :] < N))


def e22_gain_forget(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """tanh(hidden @ weight.T) in fp32 (S, T, N) for bf16 hidden (S, T, K) and weight (S, N, K); None if unsupported."""
    s, t, k = hidden.shape
    n = weight.shape[1]
    if (
        not _E22_GF_TRITON
        or t == 0
        or t > 32
        or (s == 1 and t == 1)  # cuBLAS takes another kernel (another sum order) for one row
        or k not in (16, 32, 64, 128)
        or hidden.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.shape != (s, n, k)
        or hidden.stride(2) != 1
        or weight.stride(2) != 1
    ):
        return None
    out = torch.empty((s, t, n), device=hidden.device, dtype=torch.float32)
    _e22_gain_forget_kernel[(s, triton.cdiv(n, 64))](
        hidden, weight, out, t, hidden.stride(0), hidden.stride(1), weight.stride(0), weight.stride(1),
        N=n, K=k, MP=16 if t <= 16 else 32, BN=64, num_warps=4, enable_fp_fusion=False, launch_pdl=True,
    )
    return out
'''
EDITS = {
    "ops/loop.py": [
        ("from .norm import rsqrt\n", "from .norm import rsqrt\n" + GF),
        (
            "    norm_eps,\n    D: tl.constexpr,\n    BLOCK: tl.constexpr,\n):\n"
            "    s = tl.program_id(0).to(tl.int64)\n    t = tl.program_id(1).to(tl.int64)\n"
            "    cols = tl.arange(0, BLOCK)\n    mask = cols < D\n    row = s * T + t\n"
            "    if _E22_PDL2:\n        tl.extra.cuda.gdc_launch_dependents()\n        tl.extra.cuda.gdc_wait()\n"
            "    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)\n"
            "    message = tl.load(Message + row * D + cols, mask, other=0)\n"
            "    gain = tldevice.tanh(tl.load(GainForget + row * (2 * D) + cols, mask, other=0))\n"
            "    forget = tldevice.tanh(\n        tl.load(GainForget + row * (2 * D) + D + cols, mask, other=0)\n    )\n"
            "    x = (1.0 - forget) * dest + gain * message\n"
            "    rstd = rsqrt(tl.div_rn(tl.sum(x * x), D) + norm_eps)\n"
            "    y = x * rstd\n"
            "    y = y * tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)\n",
            "    norm_eps,\n    D: tl.constexpr,\n    BLOCK: tl.constexpr,\n    PRE_TANH: tl.constexpr = False,\n):\n"
            "    s = tl.program_id(0).to(tl.int64)\n    t = tl.program_id(1).to(tl.int64)\n"
            "    cols = tl.arange(0, BLOCK)\n    mask = cols < D\n    row = s * T + t\n"
            "    if PRE_TANH:\n"
            "        # E22_GF_TRITON: launched after the gain/forget kernel waited on its predecessor, so dest, message\n"
            "        # and the norm weight are complete; gain/forget (tanh applied) come after the wait.\n"
            "        if _E22_PDL2:\n            tl.extra.cuda.gdc_launch_dependents()\n"
            "        dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)\n"
            "        message = tl.load(Message + row * D + cols, mask, other=0)\n"
            "        norm_w = tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)\n"
            "        if _E22_PDL2:\n            tl.extra.cuda.gdc_wait()\n"
            "        gain = tl.load(GainForget + row * (2 * D) + cols, mask, other=0)\n"
            "        forget = tl.load(GainForget + row * (2 * D) + D + cols, mask, other=0)\n"
            "    else:\n"
            "        if _E22_PDL2:\n            tl.extra.cuda.gdc_launch_dependents()\n            tl.extra.cuda.gdc_wait()\n"
            "        dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)\n"
            "        message = tl.load(Message + row * D + cols, mask, other=0)\n"
            "        gain = tldevice.tanh(tl.load(GainForget + row * (2 * D) + cols, mask, other=0))\n"
            "        forget = tldevice.tanh(\n            tl.load(GainForget + row * (2 * D) + D + cols, mask, other=0)\n        )\n"
            "        norm_w = tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)\n"
            "    x = (1.0 - forget) * dest + gain * message\n"
            "    rstd = rsqrt(tl.div_rn(tl.sum(x * x), D) + norm_eps)\n"
            "    y = x * rstd\n"
            "    y = y * norm_w\n",
        ),
        (
            "    norm_weight: torch.Tensor,\n    norm_eps: float,\n) -> torch.Tensor:\n"
            "    \"\"\"bf16 `(S, T, D)` RMSNorm",
            "    norm_weight: torch.Tensor,\n    norm_eps: float,\n    pre_tanh: bool = False,\n) -> torch.Tensor:\n"
            "    \"\"\"(E22_GF_TRITON: `pre_tanh` = gain_forget already holds the tanh, from e22_gain_forget.)\n"
            "    bf16 `(S, T, D)` RMSNorm",
        ),
        (
            "            BLOCK=triton.next_power_of_2(d),\n            num_warps=8,\n"
            "            # The blend is unfused (no FMA), as the reference.\n",
            "            BLOCK=triton.next_power_of_2(d),\n            PRE_TANH=pre_tanh,\n            num_warps=8,\n"
            "            # The blend is unfused (no FMA), as the reference.\n",
        ),
    ],
    "loop.py": [
        (
            "        hidden = low_m_bmm_nt(pair, self.controller_down[streams])\n"
            "        gain_forget = torch.bmm(\n",
            "        hidden = low_m_bmm_nt(pair, self.controller_down[streams])\n"
            "        gain_forget = e22_gain_forget(hidden, self.controller_gain_forget[streams])\n"
            "        if gain_forget is not None:  # E22_GF_TRITON\n"
            "            return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps, pre_tanh=True)\n"
            "        gain_forget = torch.bmm(\n",
        ),
        (
            "from .ops.loop import blend_rms_norm, pair_rms_norm\n",
            "from .ops.loop import blend_rms_norm, e22_gain_forget, pair_rms_norm\n",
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
    print(f"patched {path} (E22_GF_TRITON)")
