# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/moe_sm120.py (Apache-2.0, Copyright the vLLM project).
"""E22 MXFP8 down GEMM: tile table and first weight K-tile loaded before the PDL wait (E22_MXFP8_PRELOAD=1).

The coda's MXFP8 experts (8 `_mxfp8_gemm` launches per decode step, ~56 us each) wait at entry. The NVFP4 down GEMM
already reads its tile table and first weight K-tile before the wait (E22_XPDL, patch_xpdl.py): the route kernel
that wrote the tiles has completed by the time the down GEMM launches, since the gate-up GEMM waits for it before
it triggers or exits. With E22_MXFP8_PRELOAD=1 the MXFP8 down projection does the same: tile table, expert, first
weight K-tile and its scales before the wait, then the activations, the same first `tl.dot` (onto the zero
accumulator) and the remaining K-tiles. Same operations in the same order: bit-identical. The gate-up projection
keeps the wait at entry (its tiles come from its predecessor). Suggested by Gemini Neon's Frankengine comparison.
  python3 -I 38_mxfp8_preload.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/moe_sm120.py"
EDITS = [
    (
        "    BK: tl.constexpr,\n):\n    T_BLOCKS: tl.constexpr = tl.cdiv(TILE, BT)\n    tl.extra.cuda.gdc_wait()\n",
        "    BK: tl.constexpr,\n    PRELOAD: tl.constexpr = False,\n):\n"
        "    T_BLOCKS: tl.constexpr = tl.cdiv(TILE, BT)\n"
        "    if not PRELOAD:\n        tl.extra.cuda.gdc_wait()\n",
    ),
    (
        "    acc = tl.zeros((BN, BT), tl.float32)\n    for k in range(0, K, BK):\n",
        "    acc = tl.zeros((BN, BT), tl.float32)\n"
        "    k_first = 0\n"
        "    if PRELOAD:  # E22_MXFP8_PRELOAD (down GEMM): the first weight K-tile before the wait\n"
        "        kp0 = tl.arange(0, BK)\n"
        "        kg0 = tl.arange(0, BK // 32)\n"
        "        w0 = tl.load(weight + cols[:, None].to(tl.int64) * K + kp0[None, :], col_mask[:, None])\n"
        "        w_scale0 = tl.load(weight_scale + cols[:, None] * (K // 32) + kg0[None, :], col_mask[:, None])\n"
        "        tl.extra.cuda.gdc_wait()\n"
        "        a0 = tl.load(Act + rows[:, None].to(tl.int64) * K + kp0[None, :], row_mask[:, None])\n"
        "        a_scale0 = _expand_scales(\n"
        "            tl.load(ActScale + _scale_offsets(rows[:, None], kg0[None, :], K // 32, TILE), row_mask[:, None])\n"
        "        )\n"
        "        acc = tl.dot(\n"
        "            _dequant_e4m3(w0, _expand_scales(w_scale0)), tl.trans(_dequant_e4m3(a0, a_scale0)), acc\n"
        "        )\n"
        "        k_first = BK\n"
        "    for k in range(k_first, K, BK):\n",
    ),
    (
        "            BK=128,\n            num_warps=num_warps,\n            num_stages=3,\n            launch_pdl=True,\n",
        "            BK=128,\n            PRELOAD=_E22_MXFP8_PRELOAD and projection == 1,\n"
        "            num_warps=num_warps,\n            num_stages=3,\n            launch_pdl=True,\n",
    ),
    (
        "from .trtllm_bmm import ExpertPlan\n",
        "from .trtllm_bmm import ExpertPlan\n\n"
        "_E22_MXFP8_PRELOAD = __import__(\"os\").environ.get(\"E22_MXFP8_PRELOAD\", \"0\")\n"
        "assert _E22_MXFP8_PRELOAD in (\"0\", \"1\"), f\"E22_MXFP8_PRELOAD must be 0 or 1, got {_E22_MXFP8_PRELOAD!r}\"\n"
        "_E22_MXFP8_PRELOAD = _E22_MXFP8_PRELOAD == \"1\"\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"moe_sm120.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_MXFP8_PRELOAD)")
