# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/loop_splitk.py (after patch 43) and ops/loop.py (after patch 42).
"""E22 follow-ups to patches 42/43 (Gemini Neon review round 7):

E22_REDUCE_EARLY=1: the PDL-launched split-K reduce kernel (E22_SPLITK_RPDL) releases its successors at entry, before
its own wait, instead of after it. Its successors are the message gain/forget kernel (static weights before its wait)
and the attention prologue (cached taps of earlier steps before its wait); both wait before reading the reduce's
output, so they get the reduce's whole wait to preload instead of ~0.5 us. Trigger placement only: bit-identical.

E22_GF_WAVE=1: the gain/forget kernel takes 128 columns per program for 3 streams (108 programs: one wave on 170 SMs,
so the blend kernel can launch beside it) instead of 64 (216 programs, two waves). The same K = 64 product per
output: bitwise equal to torch.bmm at S = 3, T = 1..32 on sm_120.
  python3 -I 45_reduce_trigger_gf_wave.py      (inside the image, after 42 and 43)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops"
EDITS = {
    "loop_splitk.py": [
        (
            "_RPDL = tl.constexpr(_RPDL_PY)\n",
            "_RPDL = tl.constexpr(_RPDL_PY)\n"
            "# E22_REDUCE_EARLY=1 (patch 45): the PDL reduce kernel releases its successors before its wait.\n"
            "_REARLY = tl.constexpr(__import__(\"os\").environ.get(\"E22_REDUCE_EARLY\", \"0\") == \"1\" and _RPDL_PY)\n",
        ),
        (
            "    if _RPDL:\n        tl.extra.cuda.gdc_wait()\n"
            "    if _RTRIG:\n        tl.extra.cuda.gdc_launch_dependents()\n",
            "    if _REARLY:  # E22_REDUCE_EARLY: successors only preload static / earlier-step data before their wait\n"
            "        tl.extra.cuda.gdc_launch_dependents()\n"
            "    if _RPDL:\n        tl.extra.cuda.gdc_wait()\n"
            "    if _RTRIG and not _REARLY:\n        tl.extra.cuda.gdc_launch_dependents()\n",
        ),
    ],
    "loop.py": [
        (
            "    _e22_gain_forget_kernel[(s, triton.cdiv(n, 64))](\n",
            "    bn = 128 if _E22_GF_WAVE and s > 1 else 64  # E22_GF_WAVE: one wave of programs for 3 streams\n"
            "    _e22_gain_forget_kernel[(s, triton.cdiv(n, bn))](\n",
        ),
        (
            "        N=n, K=k, MP=16 if t <= 16 else 32, BN=64, num_warps=4, enable_fp_fusion=False, launch_pdl=True,\n",
            "        N=n, K=k, MP=16 if t <= 16 else 32, BN=bn, num_warps=4, enable_fp_fusion=False, launch_pdl=True,\n",
        ),
        (
            "_E22_GF_TRITON = _E22_GF_TRITON == \"1\"\n",
            "_E22_GF_TRITON = _E22_GF_TRITON == \"1\"\n"
            "_E22_GF_WAVE = __import__(\"os\").environ.get(\"E22_GF_WAVE\", \"0\") == \"1\"  # patch 45\n",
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
    print(f"patched {path} (E22_REDUCE_EARLY / E22_GF_WAVE)")
