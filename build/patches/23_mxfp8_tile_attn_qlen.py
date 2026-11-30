# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/moe_sm120.py and nvidia/attention.py (Apache-2.0, Copyright the vLLM
# project).
"""E22 MXFP8 decode tile (E22_MXFP8_TILE=BN,warps) and decode attention query-length clamp (E22_ATTN_QLEN_CLAMP=1).

Both were suggested by Gemini Neon review round 2. Both are off by default.

E22_MXFP8_TILE: the coda layers' (20-23) MXFP8 expert GEMM takes BN 128, BT 16, 4 warps at decode tiles
(plan.tile <= 16). That gives an 18-wide N grid, and at one stream the routed tiles make a short second wave.
"BN,warps" (for example "64,4") replaces BN and warps there. BK and the K loop are unchanged, so each output
element keeps its accumulation order.

E22_ATTN_QLEN_CLAMP: the decode attention launch takes `md.max_query_len` as the per-request query length that
sizes BLOCK_M (query length x GQA group rows). A batch with fewer tokens than that bound cannot have a longer
request, so it is clamped to the batch's token count, giving a smaller BLOCK_M when verification is shortened.
  python3 -I 23_mxfp8_tile_attn_qlen.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
EDITS = {
    "ops/moe_sm120.py": [
        (
            "        if plan.tile <= 16:\n            block_n, block_t, num_warps = 128, 16, 4\n",
            "        if plan.tile <= 16:\n            block_n, block_t, num_warps = 128, 16, 4\n"
            "            if _E22_MXFP8_TILE:\n"
            "                block_n, num_warps = _E22_MXFP8_TILE\n",
        ),
        (
            "from .trtllm_bmm import ExpertPlan\n",
            "from .trtllm_bmm import ExpertPlan\n\n"
            "_E22_MXFP8_TILE = __import__(\"os\").environ.get(\"E22_MXFP8_TILE\", \"\")\n"
            "_E22_MXFP8_TILE = tuple(int(v) for v in _E22_MXFP8_TILE.split(\",\")) if _E22_MXFP8_TILE else None\n"
            "assert _E22_MXFP8_TILE is None or (len(_E22_MXFP8_TILE) == 2 and _E22_MXFP8_TILE[0] in (32, 64, 128)\n"
            "                                   and _E22_MXFP8_TILE[1] in (2, 4, 8)), _E22_MXFP8_TILE\n",
        ),
    ],
    "attention.py": [
        (
            "        max_query_len = md.max_query_len\n        if mixed:\n",
            "        max_query_len = md.max_query_len\n"
            "        if __import__(\"os\").environ.get(\"E22_ATTN_QLEN_CLAMP\", \"0\") == \"1\":\n"
            "            max_query_len = max(1, min(max_query_len, num_tokens))\n"
            "        if mixed:\n",
        ),
    ],
}
for name, edits in EDITS.items():
    path = ROOT / name
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: anchor not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {path} (E22_MXFP8_TILE / E22_ATTN_QLEN_CLAMP)")
