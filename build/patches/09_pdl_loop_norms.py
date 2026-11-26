# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/loop.py, models/inkling2/nvidia/ops/loop.py (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 phase 4: let the dense GEMVs stream their weights while their latency-bound predecessors run (E22_PDL2=1).

Ingine (nsys, phase 4 step 1) hides ~11 us of each projection GEMV and ~8 us of each o-proj GEMV behind the kernel
before it: the GEMV is launched with programmatic dependent launch (PDL), starts while its predecessor still runs,
issues its weight loads before griddepcontrol.wait, and only then reads the activations. In our vLLM the GEMVs
(Track B's patch_pdl.py: PDL launch + L2 prefetch of the weight tile before the wait) mostly follow kernels that never
trigger their dependents early, so the GEMV can only start once the predecessor has finished:
  - `_rel_decode_combine_kernel` (attention combine -> wo_ud GEMV, 48x/step): already triggers early with
    E22B_PDL_CHAIN=1 (Track B's chain patch);
  - `_blend_rms_norm_kernel` (loop blend + RMSNorm -> projection GEMV) and `_pair_rms_norm_kernel`: plain launches.
This patch, with E22_PDL2=1, makes each of them trigger its dependents at entry, and launches the two loop kernels
with PDL behind a griddepcontrol.wait placed before their first load. Safety rule (as Track B's chain): a kernel may
trigger early only because every PDL-launched consumer waits before reading its outputs (gemv.py's PDL path, vLLM's
own PDL kernels); non-PDL consumers (cuBLAS, torch ops, the split-K down kernels) are stream-serialized as before.
Needs patch_pdl.py (E22B_PDL=1 for the GEMV side; E22B_PDL_CHAIN=1 for its attn_res/sconv/attention triggers).
Idea credit: Ingine's PDL weight-prefetch design (native/src/kernels, Apache-2.0); code written fresh.
  python3 -I patch_pdl2.py      (inside the image; anchors must match exactly once)
"""
from pathlib import Path

import vllm

D = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops"
FLAG = ("_E22_PDL2_PY = __import__(\"os\").environ.get(\"E22_PDL2\", \"0\")\n"
        "assert _E22_PDL2_PY in (\"0\", \"1\"), f\"E22_PDL2 must be 0 or 1, got {_E22_PDL2_PY!r}\"\n"
        "_E22_PDL2_PY = _E22_PDL2_PY == \"1\"\n"
        "_E22_PDL2 = tl.constexpr(_E22_PDL2_PY)\n")
ENTRY = "    if _E22_PDL2:\n        tl.extra.cuda.gdc_launch_dependents()\n        tl.extra.cuda.gdc_wait()\n"
PATCHES = {
    "loop.py": [
        ("from vllm.triton_utils import tl, tldevice, triton\n",
         "from vllm.triton_utils import tl, tldevice, triton\n\n" + FLAG),
        # pair: entry trigger + wait before the first load
        ("    s = tl.program_id(0).to(tl.int64)\n    t = tl.program_id(1).to(tl.int64)\n    cols = tl.arange(0, BLOCK)\n"
         "    mask = cols < D\n    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)\n"
         "    message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)\n",
         ENTRY +
         "    s = tl.program_id(0).to(tl.int64)\n    t = tl.program_id(1).to(tl.int64)\n    cols = tl.arange(0, BLOCK)\n"
         "    mask = cols < D\n    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)\n"
         "    message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)\n"),
        ("            BLOCK=triton.next_power_of_2(d),\n            num_warps=8,\n        )\n    return out\n",
         "            BLOCK=triton.next_power_of_2(d),\n            num_warps=8,\n            launch_pdl=_E22_PDL2_PY,\n"
         "        )\n    return out\n"),
        # blend: entry trigger + wait before the first load
        ("    row = s * T + t\n    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)\n",
         "    row = s * T + t\n" + ENTRY.replace("    ", "    ", 1) +
         "    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)\n"),
        ("            enable_fp_fusion=False,\n        )\n    return out\n",
         "            enable_fp_fusion=False,\n            launch_pdl=_E22_PDL2_PY,\n        )\n    return out\n"),
    ],
}
for name, edits in PATCHES.items():
    path = D / name
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"anchor not found exactly once in {path}: {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {path} ({len(edits)} edits, E22_PDL2)")
