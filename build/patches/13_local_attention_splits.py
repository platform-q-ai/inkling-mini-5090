# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/attention.py (Apache-2.0, Copyright the vLLM project).
"""E22 phase 4: one key block per split for local (sliding-window) decode attention up to 64 KV-head works
(E22_LSPLIT=1); off by default.

`ops/attention.py::plan_decode_attention` gives a local layer one window block per split only while
num_reqs * num_kv_heads <= 8 (16 for <= 2 rows); above that 5 / 3 / 2 / 1 splits. The loop core's attention runs
its 3 streams as 4 requests (work 32), so it gets 3 splits: each CTA walks ~3 of the window's 9 key blocks in series
(profile: ~10 us per visit, flat in rows). With E22_LSPLIT=1, work <= 64 also gets one block per split
(cdiv(window - 1, BLOCK_N) + 1 splits). The split partials merge in a different order (exact class, fp32 summation
order only), so outputs are not bit-identical.
  python3 -I patch_lsplit.py      (inside the image)
"""
from pathlib import Path

import vllm

D = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops"
path = D / "attention.py"
text = path.read_text()
OLD = '''    if is_local:
        if work <= (16 if max_query_len <= 2 else 8):
            return triton.cdiv(rel_extent - 1, _FA4_BLOCK_N) + 1
'''
NEW = '''    if is_local:
        if work <= (16 if max_query_len <= 2 else 8) or (_E22_LSPLIT and work <= 64):
            return triton.cdiv(rel_extent - 1, _FA4_BLOCK_N) + 1
'''
assert text.count(OLD) == 1, "plan anchor"
text = text.replace(OLD, NEW)
ANCHOR = "\n\ndef plan_decode_attention("
assert text.count(ANCHOR) == 1
text = text.replace(ANCHOR, '''

_E22_LSPLIT = __import__("os").environ.get("E22_LSPLIT", "0")
assert _E22_LSPLIT in ("0", "1"), f"E22_LSPLIT must be 0 or 1, got {_E22_LSPLIT!r}"
_E22_LSPLIT = _E22_LSPLIT == "1"''' + ANCHOR)
path.write_text(text)
print("patched", path)
