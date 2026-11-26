# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py (Apache-2.0, Copyright the vLLM project).
"""E22 4-stream dense: E22_GEMV_MAX_M=32 lets vLLM's SM120 low-M GEMV (`ops/gemv.py`) take 17..32 rows with a 32-row
tile (MP 32) instead of handing them to cuBLAS F.linear (sm80 wmma kernels, ~1.0-1.2 TB/s at these shapes).
host/gemv_m_bench.py on the 5090: 1.04-1.37x faster at M 17..32 on Mini's dense shapes, same bf16 inputs and fp32
accumulation (outputs bit-identical to cuBLAS on most shapes, <= 7e-3 relative where the K order differs).
Default 16 = unchanged. Applies after patch_pdl.py / patch_fp8dense.py (also widens the FP8 option's tile).
  python3 -I patch_gemv_maxm.py      (inside the image; anchors must match the stated counts)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/gemv.py"
text = PATH.read_text()
old = "MAX_M = 16\n"
assert text.count(old) == 1, "MAX_M anchor"
text = text.replace(old, "MAX_M = int(__import__(\"os\").environ.get(\"E22_GEMV_MAX_M\", \"16\"))\n"
                         "assert MAX_M in (16, 32), f\"E22_GEMV_MAX_M must be 16 or 32, got {MAX_M}\"\n")
n = text.count("MP=16,")
assert n == 2, f"expected the bf16 and the FP8 launch (MP=16) - found {n}"
text = text.replace("MP=16,", "MP=16 if m <= 16 else 32,")
PATH.write_text(text)
print(f"patched {PATH} (E22_GEMV_MAX_M)")
