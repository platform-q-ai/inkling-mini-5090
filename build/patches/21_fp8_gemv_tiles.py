# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py (Apache-2.0, Copyright the vLLM project).
"""E22 FP8 GEMV tiles by row count (E22_FP8_TILES=2): patch 07's tile table, re-tuned for 17..32 rows.

Patch 07's `_e22_fp8_config(n, k)` was tuned at decode sizes of one stream. At 4 streams the GEMV takes 17..32 rows
on the 32-row tile, and there the same table is far from the best. Measured on the 5090 (r2/gemv_tune.py, cold L2,
CUDA-graph timing) at 32 rows:
  q side 6560x2304   17.2 -> 11.6 us   (BN 64, BK 128)        qkvr 8608x2304   18.1 -> 14.1 us (BN 64, BK 128)
  wo_ud 2304x3072    10.5 ->  8.7 us   (BN 16, BK 256)        drafter kv 2048x2304 8.3 -> 6.1 us (BN 16, BK 256)
At up to 8 rows only the N <= 3072 shapes gain, ~5% with BN 16. Every swept tile gave bit-identical outputs: each
output element's fp32 accumulation over K keeps its order whatever the tile. The table takes the row count, and
the multi-segment GEMV (patch 20) picks its tile from the total rows of its three segments.
  python3 -I 21_fp8_gemv_tiles.py      (inside the image, after patches 07 and 20)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/gemv.py"
PATCHES = [
    (
        'def _e22_fp8_config(n: int, k: int) -> tuple[int, int, int, int]:\n'
        '    """(BN, BK, warps, stages) from host/gemv_bench.py on the 5090."""\n',
        '_E22_FP8_TILES = __import__("os").environ.get("E22_FP8_TILES", "1")\n'
        'assert _E22_FP8_TILES in ("1", "2"), f"E22_FP8_TILES must be 1 or 2, got {_E22_FP8_TILES!r}"\n'
        '_E22_FP8_TILES = int(_E22_FP8_TILES)\n\n\n'
        'def _e22_fp8_config(n: int, k: int, m: int = 1) -> tuple[int, int, int, int]:\n'
        '    """(BN, BK, warps, stages) from host/gemv_bench.py on the 5090; E22_FP8_TILES=2 adds the row count\n'
        '    (r2/gemv_tune.py): the N <= 3072 shapes take BN 16, and above 16 rows the large ones take BN 64 / BK 128."""\n'
        '    if _E22_FP8_TILES == 2 and k < 9216:\n'
        '        if n <= 3072:\n'
        '            return 16, 256, 4, 4\n'
        '        if m > 16 and n < 100_000:\n'
        '            return 64, 128, 4, 4\n',
    ),
    (
        "            bn, bk, warps, stages = _e22_fp8_config(n, k)\n",
        "            bn, bk, warps, stages = _e22_fp8_config(n, k, m)\n",
    ),
    (
        "    bn, bk, warps, stages = _e22_fp8_config(sum(ns), k)  # the fused-projection tile\n",
        "    bn, bk, warps, stages = _e22_fp8_config(sum(ns), k, m)  # the fused-projection tile\n",
    ),
]
text = PATH.read_text()
for old, new in PATCHES:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once in {PATH}: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_FP8_TILES)")
