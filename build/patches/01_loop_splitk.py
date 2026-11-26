# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/loop.py (adds ops/loop_splitk.py) (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 spike: route the loop controllers' `down` bmm through ops/loop_splitk.low_m_bmm_nt (inside the image).

  python3 -I patch_loop_splitk.py      (copy loop_splitk.py to vllm/models/inkling2/nvidia/ops/ first)
Fails unless the anchor occurs exactly once. Independent of patch_carry.py (different anchors, either order).
"""
from pathlib import Path

import vllm

D = Path(vllm.__file__).parent / "models/inkling2/nvidia"
assert (D / "ops/loop_splitk.py").is_file(), "copy loop_splitk.py into ops/ first"
PATH = D / "loop.py"
PATCHES = [
    ("from .ops.loop import blend_rms_norm, pair_rms_norm\n",
     "from .ops.loop import blend_rms_norm, pair_rms_norm\nfrom .ops.loop_splitk import low_m_bmm_nt\n"),
    ("        hidden = torch.bmm(pair, self.controller_down[streams].transpose(1, 2))\n",
     "        hidden = low_m_bmm_nt(pair, self.controller_down[streams])\n"),
]
text = PATH.read_text()
for old, new in PATCHES:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once in {PATH}: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (loop controller down: split-K low-M bmm)")
