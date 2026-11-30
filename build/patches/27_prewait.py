# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/attn_res.py and ops/attention_sm90.py (Apache-2.0, Copyright the vLLM
# project).
"""E22 more work before the PDL wait: AttnRes stack scores (E22_AR_PREWAIT=1), attention padding exit
(E22_ATTN_EARLY_EXIT=1). Both from Gemini Neon review round 3; both keep every operation and its order.

E22_AR_PREWAIT: `_attn_res_row_kernel` (121 launches per decode step) waits for its predecessor, then scores
each source. In `conv_mix` the predecessor is `_sconv_kernel`, which releases it at entry. Only the last source
(the conv output, or the partial plus it) comes from that kernel. The stored stack blocks and the queries were
written before the layer's projections, whose FP8 GEMVs are launched without PDL and so complete before anything
after them starts. This scores the stored sources (load, rstd, dot) before the wait, so that work overlaps the
short conv. After the wait it does the last source and the mix pass as before.

E22_ATTN_EARLY_EXIT: `_rel_attention_kernel`'s grid covers every request slot of the captured graph, so at one
stream three of its four request slots are padding. Their programs wait for the prologue, then return because
`first_tok >= q_len`. The exit only needs `CuSeqlensQ` (step metadata, written before the step's kernels), so it
moves before the wait.
  python3 -I 27_prewait.py      (inside the image)
"""
from pathlib import Path

import vllm

OPS = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops"
FLAG = (
    '_E22_{name} = __import__("os").environ.get("E22_{name}", "0")\n'
    'assert _E22_{name} in ("0", "1"), f"E22_{name} must be 0 or 1, got {{_E22_{name}!r}}"\n'
    '_E22_{name} = tl.constexpr(_E22_{name} == "1")\n'
)
EDITS = {
    "attn_res.py": [
        (
            "    tl.extra.cuda.gdc_wait()\n"
            "    # Small batches: one program per (token, query) holds the row in registers\n",
            "    if not _E22_AR_PREWAIT:\n"
            "        tl.extra.cuda.gdc_wait()\n"
            "    # Small batches: one program per (token, query) holds the row in registers\n",
        ),
        (
            "    for n in tl.static_range(N_STACK + 1):\n"
            "        xa = _load_source(*src, da, mask_a, n, N_STACK, HAS_ADDEND)\n"
            "        xb = _load_source(*src, db, mask_b, n, N_STACK, HAS_ADDEND)\n"
            "        rstd = rsqrt(",
            "    for n in tl.static_range(N_STACK + 1):\n"
            "        if _E22_AR_PREWAIT and n == N_STACK:\n"
            "            tl.extra.cuda.gdc_wait()  # the stored sources are scored; the last comes from the predecessor\n"
            "        xa = _load_source(*src, da, mask_a, n, N_STACK, HAS_ADDEND)\n"
            "        xb = _load_source(*src, db, mask_b, n, N_STACK, HAS_ADDEND)\n"
            "        rstd = rsqrt(",
        ),
        ("from vllm.triton_utils import tl, tldevice, triton\n",
         "from vllm.triton_utils import tl, tldevice, triton\n\n" + FLAG.format(name="AR_PREWAIT")),
    ],
    "attention_sm90.py": [
        (
            "        tl.extra.cuda.gdc_launch_dependents()\n"
            "        tl.extra.cuda.gdc_wait()\n"
            "    TOKENS: tl.constexpr = BLOCK_M // G\n",
            "        tl.extra.cuda.gdc_launch_dependents()\n"
            "        if not _E22_ATTN_EARLY_EXIT:\n"
            "            tl.extra.cuda.gdc_wait()\n"
            "    TOKENS: tl.constexpr = BLOCK_M // G\n",
        ),
        (
            "    if first_tok >= q_len:\n        return\n    seqlen_k = tl.load(SeqLens + req)\n",
            "    if first_tok >= q_len:\n        return\n"
            "    if _E22B_PDL_CHAIN and _E22_ATTN_EARLY_EXIT:\n"
            "        tl.extra.cuda.gdc_wait()  # after the padding exit, which reads only the step metadata\n"
            "    seqlen_k = tl.load(SeqLens + req)\n",
        ),
    ],
}
for name, edits in EDITS.items():
    path = OPS / name
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: anchor not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    if name == "attention_sm90.py":
        anchor = "from vllm.triton_utils import tl, triton\n"
        if text.count(anchor) != 1:
            raise SystemExit(f"{name}: anchor not found exactly once: {anchor!r}")
        text = text.replace(anchor, anchor + "\n" + FLAG.format(name="ATTN_EARLY_EXIT"))
    path.write_text(text)
    print(f"patched {path} (E22_AR_PREWAIT / E22_ATTN_EARLY_EXIT)")
