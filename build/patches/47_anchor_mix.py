# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/speculator.py and models/inkling2/nvidia/ops/dspark.py.
"""E22 DSpark context anchor in one kernel (E22_ANCHOR_MIX=1).

`prepare_context_anchor` (the first work of the draft graph, every step) computes each request's last committed row
(query_start_loc[r + 1] - num_rejected[r] - 1, clamped at 0) with three small PyTorch ops, gathers those feature
rows with an index kernel, runs the tap-mix RMSNorm into a temporary and copies it into `f_rnn`: seven launches.
With E22_ANCHOR_MIX=1 one kernel computes the row index, mixes and normalizes that row and stores into `f_rnn`. Its
arithmetic is `_mix_rmsnorm_kernel`'s (same tap order, block, warps and reduction): bit-identical. Suggested by
Gemini Neon review round 7.
  python3 -I 47_anchor_mix.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2"
KERNEL = '''


@triton.jit
def _e22_anchor_mix_kernel(
    X, Qsl, NumRej, ALPHA, WEIGHT, OUT,
    ROW_STRIDE: tl.constexpr, TAP_STRIDE: tl.constexpr, HIDDEN_STRIDE: tl.constexpr,
    TAPS: tl.constexpr, HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    # E22_ANCHOR_MIX (patch 47): _mix_rmsnorm_kernel on row max(qsl[r + 1] - num_rejected[r] - 1, 0).
    req = tl.program_id(0)
    end = tl.load(Qsl + req + 1) - tl.load(NumRej + req)
    row = tl.maximum(end - 1, 0).to(tl.int64)
    h = tl.arange(0, BLOCK)
    mixed = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(TAPS):
        x = tl.load(
            X + row * ROW_STRIDE + tap * TAP_STRIDE + h * HIDDEN_STRIDE,
            h < HIDDEN,
            0,
        ).to(tl.float32)
        alpha = tl.load(ALPHA + tap).to(tl.float32)
        mixed += x * alpha
    inv_rms = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
    weight = tl.load(WEIGHT + h, h < HIDDEN, 0).to(tl.float32)
    tl.store(OUT + req.to(tl.int64) * HIDDEN + h, mixed * inv_rms * weight, h < HIDDEN)


def e22_anchor_mix(features, hidden, query_start_loc, num_rejected, alpha, weight, eps, out, num_reqs):
    """out[r] = mix_rmsnorm(features[max(qsl[r + 1] - num_rejected[r] - 1, 0)]) for r < num_reqs."""
    taps = features.shape[1] // hidden
    targets = features.view(features.shape[0], taps, hidden)
    assert alpha.shape == (taps,) and alpha.is_contiguous() and weight.is_contiguous()
    assert out.is_contiguous() and out.shape[1] == hidden and out.dtype == features.dtype
    if num_reqs:
        _e22_anchor_mix_kernel[(num_reqs,)](
            targets, query_start_loc, num_rejected, alpha, weight, out,
            *targets.stride(), taps, hidden, eps, triton.next_power_of_2(hidden), num_warps=8,
        )
'''
OLD = (
    "        assert num_rejected is not None\n"
    "        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]\n"
)
NEW = (
    "        assert num_rejected is not None\n"
    "        if __import__(\"os\").environ.get(\"E22_ANCHOR_MIX\", \"0\") == \"1\":  # E22 patch 47: one kernel\n"
    "            from vllm.models.inkling2.nvidia.ops.dspark import e22_anchor_mix\n"
    "            inner = self.model.model\n"
    "            norm = inner.markov_head.dflare_norm\n"
    "            e22_anchor_mix(self.hidden_states, inner.config.hidden_size, query_start_loc, num_rejected,\n"
    "                           inner.fuse_alpha[-1], norm.weight, norm.eps, self.f_rnn, num_reqs)\n"
    "            return\n"
    "        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]\n"
)
spec = ROOT / "speculator.py"
text = spec.read_text()
if text.count(OLD) != 1:
    raise SystemExit("speculator.py: anchor not found exactly once")
spec.write_text(text.replace(OLD, NEW))
ops = ROOT / "nvidia/ops/dspark.py"
text = ops.read_text()
if "def _mix_rmsnorm_kernel(" not in text or "_e22_anchor_mix_kernel" in text:
    raise SystemExit("nvidia/ops/dspark.py: unexpected contents")
ops.write_text(text.rstrip("\n") + KERNEL)
print(f"patched {spec} and {ops} (E22_ANCHOR_MIX)")
