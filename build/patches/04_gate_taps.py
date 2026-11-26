# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/loop.py, models/inkling2/nvidia/sconv.py (adds ops/e22b_flags.py, ops/fused_gate.py) (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 track B: fused loop-gate tail + split-K dynamic conv taps (inside the image, on top of e22-splitk).

  python3 -I patch_gate_taps.py     (copy flags.py -> ops/e22b_flags.py and fused_gate.py -> ops/ first)
Fails unless each anchor occurs exactly once. loop.py: only `blend` is touched (patch_carry.py's anchors are not).
"""
from pathlib import Path

import vllm

D = Path(vllm.__file__).parent / "models/inkling2/nvidia"
for f in ("ops/e22b_flags.py", "ops/fused_gate.py", "ops/loop_splitk.py"):
    assert (D / f).is_file(), f"missing {f}"
PATCHES = [
    (D / "loop.py",
     "from .ops.loop_splitk import low_m_bmm_nt\n",
     "from .ops.e22b_flags import FUSE_GATE\n"
     "from .ops.fused_gate import fusable as gate_fusable\n"
     "from .ops.fused_gate import fused_blend\n"
     "from .ops.loop_splitk import low_m_bmm_nt\n"),
    (D / "loop.py",
     "        pair = pair_rms_norm(dest, message)\n",
     "        if FUSE_GATE and gate_fusable(\n"
     "            dest, message, self.controller_down[streams], self.controller_gain_forget[streams]\n"
     "        ):\n"
     "            # E22 track B: the chain below in three launches (same math and rounding points).\n"
     "            return fused_blend(\n"
     "                dest, message, self.controller_down[streams], self.controller_gain_forget[streams],\n"
     "                norm_weight, norm_eps,\n"
     "            )\n"
     "        pair = pair_rms_norm(dest, message)\n"),
    (D / "sconv.py",
     "from .ops.linear import linear_k_groups\n",
     "from .ops.e22b_flags import SPLITK_TAPS\n"
     "from .ops.linear import linear_k_groups\n"
     "from .ops.loop_splitk import MAX_T as _SPLITK_MAX_T\n"
     "from .ops.loop_splitk import low_m_bmm_nt\n"),
    (D / "sconv.py",
     "        return nn.functional.linear(x, self.weight_proj)\n",
     "        if (\n"
     "            SPLITK_TAPS\n"
     "            and x.dim() == 2\n"
     "            and 0 < x.shape[0] <= _SPLITK_MAX_T\n"
     "            and x.dtype == self.weight_proj.dtype == torch.bfloat16\n"
     "            and x.stride(1) == 1\n"
     "        ):\n"
     "            # E22 track B: cuBLAS picks a one-CTA cutlass kernel here (~14 us at 8 rows); same product,\n"
     "            # fp32 accumulate, rounded to bf16 once.\n"
     "            return low_m_bmm_nt(x.unsqueeze(0), self.weight_proj.unsqueeze(0))[0]\n"
     "        return nn.functional.linear(x, self.weight_proj)\n"),
]
for path, old, new in PATCHES:
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once in {path}: {old[:60]!r}")
    path.write_text(text.replace(old, new))
    print(f"patched {path}: {old.strip()[:50]!r}")
