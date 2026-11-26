# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/loop.py (adds ops/e22_gate.py) (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 phase 4: route Inkling2LoopDecoderLayer.blend to the one-kernel cluster gate chain (E22_GATE=1).
  python3 -I patch_gate.py      (inside the image; copies e22_gate.py into ops/, expects /opt/e22gate/e22_gate.cu)
"""
import shutil
from pathlib import Path

import vllm

D = Path(vllm.__file__).parent / "models/inkling2/nvidia"
shutil.copy(Path(__file__).with_name("e22_gate.py"), D / "ops/e22_gate.py")
path = D / "loop.py"
text = path.read_text()
OLD = "        if FUSE_GATE and gate_fusable(\n"
NEW = ("        if _e22_gate.usable(\n"
       "            dest, message, self.controller_down[streams], self.controller_gain_forget[streams], norm_weight\n"
       "        ):\n"
       "            # E22 phase 4 (E22_GATE): the whole chain in one cluster kernel per stream (ops/e22_gate.py).\n"
       "            return _e22_gate.gate_chain(\n"
       "                dest, message, self.controller_down[streams], self.controller_gain_forget[streams],\n"
       "                norm_weight, norm_eps, _E22_GATE_PDL,\n"
       "            )\n") + OLD
IMP_OLD = "from .ops.loop import blend_rms_norm, pair_rms_norm\n"
IMP_NEW = IMP_OLD + ("from .ops import e22_gate as _e22_gate\n"
                     "from .ops.e22b_flags import PDL as _E22_GATE_PDL\n")
for old, new in ((OLD, NEW), (IMP_OLD, IMP_NEW)):
    if text.count(old) != 1:
        raise SystemExit(f"loop.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
path.write_text(text)
print(f"patched {path} (E22_GATE)")
