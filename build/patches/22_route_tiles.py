# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/moe.py and ops/linear.py (Apache-2.0, Copyright the vLLM project).
"""E22 router GEMM tiles (E22_ROUTE_TILES=1): more, narrower router programs for the 128-expert router at decode sizes.

The router GEMM (T x 2304 @ 2304 x 128) runs at every MoE visit (48 per step). At T <= 16 the fused router
(`_fused_route_kernel`) splits it into BN 32 x 3 K groups = 12 programs, each looping over a 1024-wide K group in
series. At 17..32 tokens `k_group_partials` uses BM 16 / BN 64 tiles, i.e. [2, 2, 3] = 12 programs, with each
weight tile read twice (once per row tile). With E22_ROUTE_TILES=1:
  fused router (T <= 16): BN 16, so 8 x 3 = 24 programs;
  k_group_partials, 17..32 tokens and N <= 256: BM 32 / BN 16, so [8, 1, 3] = 24 programs, each weight tile read once.
Each output element keeps its K order (BK 128 chunks of one 1024-wide group, summed in order), so outputs are
expected to be bit-identical (the gate records check it). Suggested by Gemini Neon review round 2.
  python3 -I 22_route_tiles.py      (inside the image)
"""
from pathlib import Path

import vllm

OPS = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops"
FLAG = (
    '_E22_ROUTE_TILES = __import__("os").environ.get("E22_ROUTE_TILES", "0")\n'
    'assert _E22_ROUTE_TILES in ("0", "1"), f"E22_ROUTE_TILES must be 0 or 1, got {_E22_ROUTE_TILES!r}"\n'
    '_E22_ROUTE_TILES = _E22_ROUTE_TILES == "1"\n'
)
EDITS = {
    "moe.py": [
        ("from vllm.triton_utils import tl, tldevice, triton\n",
         "from vllm.triton_utils import tl, tldevice, triton\n\n" + FLAG),
        ("        block_n = 32\n", "        block_n = 16 if _E22_ROUTE_TILES else 32\n"),
    ],
    "linear.py": [
        ("from vllm.triton_utils import tl, triton\n", "from vllm.triton_utils import tl, triton\n\n" + FLAG),
        ("    block_n = 32 if tokens <= 16 else 64 if tokens <= 256 else 128\n",
         "    block_n = 32 if tokens <= 16 else 64 if tokens <= 256 else 128\n"
         "    if _E22_ROUTE_TILES and 16 < tokens <= 32 and n <= 256:\n"
         "        block_m, block_n = 32, 16\n"),
    ],
}
for name, edits in EDITS.items():
    path = OPS / name
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: anchor not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {path} (E22_ROUTE_TILES)")
