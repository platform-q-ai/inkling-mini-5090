# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/attention.py (Apache-2.0, Copyright the vLLM project).
"""E22 phase 4: split-combine loads its partials without waiting on the LSE (E22_CMB=1); off by default.

`ops/attention.py::_rel_decode_combine_kernel` masks the partial-output load with `w > 0`, which needs the LSE
load first: two dependent global round trips per call after the PDL wait. Every split of `_rel_attention_kernel`
stores its partial for every valid row (a split without keys stores o = 0, lse = -inf), so with E22_CMB=1 the
partials load is masked only by `split < NUM_SPLITS` and issues together with the LSE load. Splits with w = 0
contribute 0 * 0 exactly as the masked `other=0.0` did, so outputs are bit-identical.
  python3 -I patch_cmb.py      (inside the image)
"""
from pathlib import Path

import vllm

D = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops"
path = D / "attention.py"
text = path.read_text()
OLD = '''    o_s = tl.load(
        OPart + part[:, None] * D + offs_d[None, :],
        mask=(w > 0.0)[:, None],
        other=0.0,
    )
'''
NEW = '''    o_s = tl.load(
        OPart + part[:, None] * D + offs_d[None, :],
        mask=((splits < NUM_SPLITS) if _E22_CMB else (w > 0.0))[:, None],
        other=0.0,
    )
'''
assert text.count(OLD) == 1, "combine anchor"
text = text.replace(OLD, NEW)
ANCHOR = "\n\n@triton.jit\ndef _rel_decode_combine_kernel("
assert text.count(ANCHOR) == 1, "kernel anchor"
text = text.replace(ANCHOR, '''

_E22_CMB_ENV = __import__("os").environ.get("E22_CMB", "0")
assert _E22_CMB_ENV in ("0", "1"), f"E22_CMB must be 0 or 1, got {_E22_CMB_ENV!r}"
_E22_CMB = tl.constexpr(_E22_CMB_ENV == "1")''' + ANCHOR)
path.write_text(text)
print("patched", path)
