# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/sconv.py (Apache-2.0, Copyright the vLLM project).
"""E22 short-conv decode tiles (E22_SCONV_TILE, E22_SCONV_TILE_MID = <block_t>,<block_c>): `_sconv_kernel` tiles.

On the 5090 the hidden-stream short conv runs as its own launch 96 times per decode step (patch-free
`conv_mix` fallback on sm_120). At up to 8 tokens it takes one token x 1024 channels per program: (T, 3) programs
of 4 warps, ~2.3 us each, latency-bound (slot, block-table and cache-tap loads in series). The conv is per
channel, so any tile gives bit-identical outputs. E22_SCONV_TILE sets the tile at <= 8 tokens (unset: 1,1024),
E22_SCONV_TILE_MID at 9..256 tokens (unset: 2,512). Measured at 1 stream (4 prompts, greedy): 1,1024 2.0969 s,
1,512 2.0887, 1,256 2.0867 / 2.0813, 1,128 2.0758 (-1.0%), 1,2048 2.1095.
  python3 -I 26_sconv_tile.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/sconv.py"
OLD = (
    "    if num_tokens <= 8:\n        block_t, block_c = 1, 1024\n"
    "    else:\n        block_t, block_c = (4, 256) if prefill else (2, 512)\n"
)
NEW = (
    "    if num_tokens <= 8:\n        block_t, block_c = 1, 1024\n"
    "        if _E22_SCONV_TILE:\n"
    "            block_t, block_c = _E22_SCONV_TILE\n"
    "    else:\n        block_t, block_c = (4, 256) if prefill else (2, 512)\n"
    "        if _E22_SCONV_TILE_MID and not prefill:\n"
    "            block_t, block_c = _E22_SCONV_TILE_MID\n"
)
FLAG = (
    "\n_E22_SCONV_TILE = __import__(\"os\").environ.get(\"E22_SCONV_TILE\", \"\")\n"
    "_E22_SCONV_TILE = tuple(int(v) for v in _E22_SCONV_TILE.split(\",\")) if _E22_SCONV_TILE else None\n"
    "assert _E22_SCONV_TILE is None or (len(_E22_SCONV_TILE) == 2 and _E22_SCONV_TILE[0] in (1, 2, 4)\n"
    "                                   and _E22_SCONV_TILE[1] in (128, 256, 512, 1024, 2048)), _E22_SCONV_TILE\n"
    "_E22_SCONV_TILE_MID = __import__(\"os\").environ.get(\"E22_SCONV_TILE_MID\", \"\")\n"
    "_E22_SCONV_TILE_MID = tuple(int(v) for v in _E22_SCONV_TILE_MID.split(\",\")) if _E22_SCONV_TILE_MID else None\n"
    "assert _E22_SCONV_TILE_MID is None or len(_E22_SCONV_TILE_MID) == 2, _E22_SCONV_TILE_MID\n"
)
ANCHOR = "from vllm.triton_utils import tl, triton\n"
text = PATH.read_text()
for old in (OLD, ANCHOR):
    if text.count(old) != 1:
        raise SystemExit(f"sconv.py: anchor not found exactly once: {old[:60]!r}")
PATH.write_text(text.replace(OLD, NEW).replace(ANCHOR, ANCHOR + FLAG))
print(f"patched {PATH} (E22_SCONV_TILE, E22_SCONV_TILE_MID)")
