# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/moe.py (Apache-2.0, Copyright the vLLM project).
"""E22 router top-k by max passes (E22_ROUTE_MAXK=1): `_top_keys` without the bitonic `tl.topk`.

Each MoE visit's routing (`_fused_route_kernel` at T <= 16, `_route_tokens_kernel` above) takes the top 8 of
the 128 experts' selection keys with `tl.topk` over uint64 keys, a bitonic network inside each token's program
on the routing critical path. The keys are unique (the low bits are the reversed expert index), so 8 passes of
`tl.max` (the `SORT=False` path of `_select_experts` already does this) find the same 8 keys in the same
descending order. Outputs are expected to be bit-identical. Suggested by Gemini Neon review round 2.
  python3 -I 24_route_maxk.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/moe.py"
EDITS = [
    (
        "    return logits, keys, tl.topk(keys, TOPK)\n",
        "    if not _E22_ROUTE_MAXK:\n"
        "        return logits, keys, tl.topk(keys, TOPK)\n"
        "    # The keys are unique: k max passes give tl.topk's keys in its (descending) order.\n"
        "    slots = tl.arange(0, TOPK)[None, :]\n"
        "    top = tl.zeros((tokens.shape[0], TOPK), tl.uint64)\n"
        "    work = keys\n"
        "    for k in tl.static_range(TOPK):\n"
        "        best = tl.max(work, 1)[:, None]\n"
        "        top = tl.where(slots == k, best, top)\n"
        "        work = tl.where(work == best, 0, work)\n"
        "    return logits, keys, top\n",
    ),
    (
        "from vllm.triton_utils import tl, tldevice, triton\n",
        "from vllm.triton_utils import tl, tldevice, triton\n\n"
        "_E22_ROUTE_MAXK = __import__(\"os\").environ.get(\"E22_ROUTE_MAXK\", \"0\")\n"
        "assert _E22_ROUTE_MAXK in (\"0\", \"1\"), f\"E22_ROUTE_MAXK must be 0 or 1, got {_E22_ROUTE_MAXK!r}\"\n"
        "_E22_ROUTE_MAXK = tl.constexpr(_E22_ROUTE_MAXK == \"1\")\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"moe.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_ROUTE_MAXK)")
