# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/moe_sm120.py (Apache-2.0, Copyright the vLLM project).
"""E22 lever (b): decode tile config for vLLM's SM120 NVFP4 expert GEMM (`ops/moe_sm120.py: bmm`), E22_MOE_TILES=1.

For decode plans (token tile <= 16) the shipped config is BM 32, BN 64, BK 512, 4 warps, 2 stages. host/moe_bench.py
on the 5090 (real Mini shapes, weights streamed from DRAM): BM 16, BN 32, BK 256, 2 warps, 3 stages is 2-8% faster
(w2 at M = 1: 9.84 -> 9.10 us) with bit-identical outputs. Prefill tiles (>= 32) are unchanged. Off = unchanged.
  python3 -I patch_moe_tiles.py      (inside the image; anchors must match exactly once)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/moe_sm120.py"
text = PATH.read_text()
EDITS = [
    ("    block_m, block_n, num_warps = 32, 64, 4\n",
     "    block_m, block_n, num_warps = 32, 64, 4\n"
     "    block_k, num_stages = 512, 2\n"
     "    if _E22_MOE_TILES and plan.tile <= 16:\n"
     "        block_m, block_n, block_k, num_warps, num_stages = 16, 32, 256, 2, 3\n"),
    ("        BK=512,\n        num_warps=num_warps,\n        num_stages=2,\n",
     "        BK=block_k,\n        num_warps=num_warps,\n        num_stages=num_stages,\n"),
    ("from .trtllm_bmm import ExpertPlan\n",
     "from .trtllm_bmm import ExpertPlan\n\n"
     "_E22_MOE_TILES = __import__(\"os\").environ.get(\"E22_MOE_TILES\", \"0\")\n"
     "assert _E22_MOE_TILES in (\"0\", \"1\"), f\"E22_MOE_TILES must be 0 or 1, got {_E22_MOE_TILES!r}\"\n"
     "_E22_MOE_TILES = _E22_MOE_TILES == \"1\"\n"),
]
for old, new in EDITS:
    assert text.count(old) == 1, f"anchor not found exactly once: {old[:50]!r}"
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_MOE_TILES)")
