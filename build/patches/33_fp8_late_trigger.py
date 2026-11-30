# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py (Apache-2.0, Copyright the vLLM project).
"""E22 FP8 decode GEMVs release their PDL dependents near the end (E22_FP8_LATE_TRIGGER=1).

With E22_FP8_PDL=0 (default) the FP8 GEMVs (`_e22_gemv_fp8_kernel`, `_e22_gemv3_fp8_kernel`: q/k/v/r, wo/up-down,
~100 per decode step) are launched without PDL and never call `gdc_launch_dependents`. Their PDL-launched successors
(the short conv, the attention prologue) can therefore not be scheduled until the GEMV has fully exited. With
E22_FP8_LATE_TRIGGER=1 each program of a non-PDL FP8 GEMV triggers in its last two K steps, so the successor's
programs launch and run their pre-wait part while the GEMV's last wave finishes. The GEMV itself still starts after
its predecessors complete (no PDL launch), which patches 27 and 31 rely on. Successors still `gdc_wait` for the GEMV
to complete before reading its output. Bit-identical. Suggested by Gemini Neon review round 4.
  python3 -I 33_fp8_late_trigger.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/gemv.py"
LOOP = (
    "        tl.extra.cuda.gdc_launch_dependents()\n"
    "    rows = tl.arange(0, MP)\n"
    "    acc = tl.zeros((MP, BN), tl.float32)\n"
    "    for k0 in range(0, K, BK):\n"
)
LOOP_NEW = LOOP + (
    "        if _E22_FP8_LATE and not USE_PDL and k0 + 2 * BK >= K:\n"
    "            tl.extra.cuda.gdc_launch_dependents()  # E22: let the PDL successor launch for the last steps\n"
)
FLAG_ANCHOR = '_E22_FP8_PDL = _E22_FP8_PDL == "1" and _E22B_PDL\n'
FLAG = (
    '_E22_FP8_LATE = __import__("os").environ.get("E22_FP8_LATE_TRIGGER", "0")\n'
    'assert _E22_FP8_LATE in ("0", "1"), f"E22_FP8_LATE_TRIGGER must be 0 or 1, got {_E22_FP8_LATE!r}"\n'
    '_E22_FP8_LATE = tl.constexpr(_E22_FP8_LATE == "1" and _E22B_PDL)\n'
)
text = PATH.read_text()
# The two FP8 GEMVs, plus the two bf16 ones, which are PDL-launched (USE_PDL) and so unaffected.
if text.count(LOOP) not in (2, 4):
    raise SystemExit(f"gemv.py: expected the GEMV loops, found {text.count(LOOP)}")
if text.count(FLAG_ANCHOR) != 1:
    raise SystemExit(f"gemv.py: anchor not found exactly once: {FLAG_ANCHOR!r}")
text = text.replace(LOOP, LOOP_NEW).replace(FLAG_ANCHOR, FLAG_ANCHOR + FLAG)
PATH.write_text(text)
print(f"patched {PATH} (E22_FP8_LATE_TRIGGER)")
