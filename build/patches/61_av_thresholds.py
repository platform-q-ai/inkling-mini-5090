# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM v1/worker/gpu/spec_decode/adaptive_verification.py (after patch 02).
"""E22 adaptive verification: threshold by batch size (E22_AV_THRESHOLDS="t1,t2,...").

Patch 02's threshold budget verifies each request's drafts while their survival probability stays at or above
E22_AV_THRESHOLD, whatever the batch. Verifying a draft costs more as the batch grows, so the best threshold does
too: with the DFlash 2 drafter, 0.1 is best at one stream and 0.2 at four (bench_a T=1, 4 streams: 892 / 972 / 853
-> 951 / 1011 / 897 tok/s code / JSON / prose). With E22_AV_THRESHOLDS set, entry i is the threshold for i + 1
requests in the batch (prefilling ones included) and the last entry holds for larger batches; it overrides
E22_AV_THRESHOLD. serve.sh sets 0.1,0.1,0.15,0.2 for DFlash 2 (EXTRA_ENV="E22_AV_THRESHOLDS=" goes back to
E22_AV_THRESHOLD). Which drafts are verified changes, never how a verified draft is accepted, so the output
distribution is unchanged.
  python3 -I 61_av_thresholds.py      (inside the image, after 02)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "v1/worker/gpu/spec_decode/adaptive_verification.py"
EDITS = [
    (
        "assert 0 <= _E22_MIN <= 7, _E22_MIN\n",
        "assert 0 <= _E22_MIN <= 7, _E22_MIN\n"
        "_E22_THRESHOLDS = tuple(float(v) for v in _e22_os.environ[\"E22_AV_THRESHOLDS\"].split(\",\")) if (\n"
        "    _e22_os.environ.get(\"E22_AV_THRESHOLDS\", \"\").strip()) else ()\n"
        "assert all(0.0 <= v <= 1.0 for v in _E22_THRESHOLDS), _E22_THRESHOLDS  # E22 patch 61\n",
    ),
    (
        "        if _E22_THRESHOLD is not None:  # E22 Track A: Ingine-style threshold budget\n"
        "            above = (survival_probability >= _E22_THRESHOLD) & valid\n",
        "        threshold = (_E22_THRESHOLDS[min(max(num_reqs, 1), len(_E22_THRESHOLDS)) - 1] if _E22_THRESHOLDS\n"
        "                     else _E22_THRESHOLD)  # E22 patch 61: by batch size\n"
        "        if threshold is not None:  # E22 Track A: Ingine-style threshold budget\n"
        "            above = (survival_probability >= threshold) & valid\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once: {old[:70]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_AV_THRESHOLDS)")
