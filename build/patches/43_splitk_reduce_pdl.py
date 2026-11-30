# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/loop_splitk.py (added by files/loop_splitk.py and patch 39).
"""E22 split-K down projection: the reduce kernel PDL-launched (E22_SPLITK_RPDL=1, needs E22_SPLITK_PDL=1).

`_down_reduce_kernel` (56 launches per step) was a plain launch after `_down_partial_kernel`. With E22_SPLITK_RPDL=1
the partial kernel releases its dependents right after its own wait, and the reduce kernel is launched with PDL: it
waits at entry (nothing is loaded or stored before), then releases its own successors (as E22_SPLITK_RTRIG did).
Its chunk count becomes a compile-time constant, so the fixed-order loop c = 0 .. NC-1 is unrolled with the same
fp32 sum order. Bit-identical. Suggested by Gemini Neon review round 6.
  python3 -I 43_splitk_reduce_pdl.py      (inside the image, after 39_kv_taps_pair.py)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/loop_splitk.py"
EDITS = [
    (
        "_RTRIG = tl.constexpr(__import__(\"os\").environ.get(\"E22_SPLITK_RTRIG\", \"0\") == \"1\" and _PDL_PY)\n",
        "_RTRIG = tl.constexpr(__import__(\"os\").environ.get(\"E22_SPLITK_RTRIG\", \"0\") == \"1\" and _PDL_PY)\n"
        "# E22_SPLITK_RPDL=1 (patch 43): the reduce kernel is PDL-launched; the partial kernel releases it after its wait.\n"
        "_RPDL_PY = __import__(\"os\").environ.get(\"E22_SPLITK_RPDL\", \"0\") == \"1\" and _PDL_PY\n"
        "_RPDL = tl.constexpr(_RPDL_PY)\n",
    ),
    (
        "        tl.extra.cuda.gdc_wait()\n"
        "        x = tl.load(X + s * sx_s + rows[:, None] * sx_t + ks[None, :], (rows[:, None] < T) & (ks[None, :] < K), other=0)\n",
        "        tl.extra.cuda.gdc_wait()\n"
        "        if _RPDL:  # E22_SPLITK_RPDL: the reduce kernel may launch now (it waits for this grid)\n"
        "            tl.extra.cuda.gdc_launch_dependents()\n"
        "        x = tl.load(X + s * sx_s + rows[:, None] * sx_t + ks[None, :], (rows[:, None] < T) & (ks[None, :] < K), other=0)\n",
    ),
    (
        "def _down_reduce_kernel(P, Y, T, NC, sy_s, sy_t, R: tl.constexpr, MP: tl.constexpr):\n"
        "    if _RTRIG:\n        tl.extra.cuda.gdc_launch_dependents()\n",
        "def _down_reduce_kernel(P, Y, T, NC: tl.constexpr, sy_s, sy_t, R: tl.constexpr, MP: tl.constexpr):\n"
        "    if _RPDL:\n        tl.extra.cuda.gdc_wait()\n"
        "    if _RTRIG:\n        tl.extra.cuda.gdc_launch_dependents()\n",
    ),
    (
        "    for c in range(0, NC):  # fixed order: deterministic\n",
        "    for c in tl.static_range(NC):  # fixed order: deterministic\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once: {old[:70]!r}")
    text = text.replace(old, new)
old = "R=r, MP=mp, num_warps=1)"
if text.count(old) != 2:
    raise SystemExit(f"expected two reduce launches, found {text.count(old)}")
text = text.replace(old, "R=r, MP=mp, num_warps=1, launch_pdl=_RPDL_PY)")
PATH.write_text(text)
print(f"patched {PATH} (E22_SPLITK_RPDL)")
