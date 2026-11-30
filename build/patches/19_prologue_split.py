# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/sconv.py (Apache-2.0, Copyright the vLLM project).
"""E22 prologue split (E22_PROLOGUE_SPLIT=<tokens>): where the attention prologue switches to its prefill layout.

From `_PROLOGUE_SPLIT_MIN_TOKENS` (2048) tokens, the attention prologue runs q/r in their own launch (8 tokens per
program) beside the K/V convs (8 per program). vLLM's own comment says the fused launch's one-token q/r programs
"dominate prefill". With `--max-num-batched-tokens 1024` no prefill chunk ever reaches 2048, so prefill always takes
the fused one-token layout. This makes the threshold a switch. Decode (at most 32 tokens) is unaffected for any
value above 32. Unset keeps 2048.
  python3 -I 19_prologue_split.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/sconv.py"
OLD = "_PROLOGUE_SPLIT_MIN_TOKENS = 2048\n"
NEW = (
    '_PROLOGUE_SPLIT_MIN_TOKENS = int(__import__("os").environ.get("E22_PROLOGUE_SPLIT", "2048"))\n'
    'assert _PROLOGUE_SPLIT_MIN_TOKENS > 32, f"E22_PROLOGUE_SPLIT must exceed 32, got {_PROLOGUE_SPLIT_MIN_TOKENS}"\n'
)
text = PATH.read_text()
if text.count(OLD) != 1:
    raise SystemExit(f"anchor not found exactly once in {PATH}: {OLD!r}")
PATH.write_text(text.replace(OLD, NEW))
print(f"patched {PATH} (E22_PROLOGUE_SPLIT)")
