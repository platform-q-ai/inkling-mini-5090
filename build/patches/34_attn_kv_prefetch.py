# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/attention_sm90.py (Apache-2.0, Copyright the vLLM project).
"""E22 decode attention: earlier steps' K/V prefetched to L2 before the PDL wait (E22_ATTN_PREFETCH=1).

`_rel_attention_kernel` (51 launches per decode step, ~5.4 us each at 1 stream) is PDL-launched behind the
attention prologue, which writes this step's K/V rows, and waits for it at entry. Keys of earlier steps
(position < past) are already in the cache, and the request's lengths and block table are step metadata, written
before the step's kernels (see patch 27). With E22_ATTN_PREFETCH=1 each live program computes its first two key
blocks from that metadata and issues `prefetch.global.L2` for their K and V rows (keys < past only) before the wait.
Then it waits, and everything after is unchanged. Padding programs wait too, so no program exits before the wait
(Neon round 4, hazard 27-B1). A prefetch changes no value: bit-identical. Suggested by Gemini Neon review round 4.
  python3 -I 34_attn_kv_prefetch.py      (inside the image, after 27_prewait.py)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/attention_sm90.py"
EDITS = [
    (
        "        tl.extra.cuda.gdc_launch_dependents()\n"
        "        if not _E22_ATTN_EARLY_EXIT:\n"
        "            tl.extra.cuda.gdc_wait()\n"
        "    TOKENS: tl.constexpr = BLOCK_M // G\n"
        "    E_PAD: tl.constexpr = E + 256\n"
        "    LOG2E: tl.constexpr = 1.4426950408889634\n"
        "    m_tile = tl.program_id(0)\n"
        "    kv_head = tl.program_id(1) // num_splits\n"
        "    split = tl.program_id(1) % num_splits\n"
        "    req = tl.program_id(2)\n",
        "        tl.extra.cuda.gdc_launch_dependents()\n"
        "        if not _E22_ATTN_EARLY_EXIT and not _E22_ATTN_PREFETCH:\n"
        "            tl.extra.cuda.gdc_wait()\n"
        "    TOKENS: tl.constexpr = BLOCK_M // G\n"
        "    E_PAD: tl.constexpr = E + 256\n"
        "    LOG2E: tl.constexpr = 1.4426950408889634\n"
        "    m_tile = tl.program_id(0)\n"
        "    kv_head = tl.program_id(1) // num_splits\n"
        "    split = tl.program_id(1) % num_splits\n"
        "    req = tl.program_id(2)\n"
        "    if _E22B_PDL_CHAIN and _E22_ATTN_PREFETCH:\n"
        "        # E22: earlier steps' K/V of this program's first two key blocks -> L2 while the prologue runs.\n"
        "        pq_start = tl.load(CuSeqlensQ + req)\n"
        "        pq_len = tl.load(CuSeqlensQ + req + 1) - pq_start\n"
        "        pfirst = m_tile * TOKENS\n"
        "        if pfirst < pq_len:\n"
        "            pseq = tl.load(SeqLens + req)\n"
        "            ppast = pseq - pq_len\n"
        "            if DRAFT:\n"
        "                plo = pseq - 1\n"
        "            else:\n"
        "                plo = ppast + pfirst\n"
        "            pn_lo = 0\n"
        "            if WINDOW > 0:\n"
        "                pn_lo = tl.maximum(plo - (WINDOW - 1), 0) // BLOCK_N\n"
        "            pbt = BlockTable + req.to(tl.int64) * stride_bt\n"
        "            LINE: tl.constexpr = 1024 // K.dtype.element_ty.primitive_bitwidth\n"
        "            NLINES: tl.constexpr = (D + LINE - 1) // LINE\n"
        "            plines = tl.arange(0, NLINES) * LINE\n"
        "            for pi in tl.static_range(2):\n"
        "                pkeys = (pn_lo + split + pi * num_splits) * BLOCK_N + tl.arange(0, BLOCK_N)\n"
        "                pmask = pkeys < ppast\n"
        "                ppage = tl.load(pbt + pkeys // PAGE, mask=pmask, other=0)\n"
        "                pptr = (\n"
        "                    ppage.to(tl.int64) * stride_kv_blk\n"
        "                    + (pkeys % PAGE) * stride_kv_slot\n"
        "                    + kv_head * stride_kv_h\n"
        "                )[:, None] + plines[None, :]\n"
        "                pon = (pmask[:, None] & (plines[None, :] < D)).to(tl.int32)\n"
        "                tl.inline_asm_elementwise(\n"
        "                    \"{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }\",\n"
        "                    \"=r,l,r\",\n"
        "                    [K + pptr, pon],\n"
        "                    dtype=tl.int32,\n"
        "                    is_pure=False,\n"
        "                    pack=1,\n"
        "                )\n"
        "                tl.inline_asm_elementwise(\n"
        "                    \"{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }\",\n"
        "                    \"=r,l,r\",\n"
        "                    [V + pptr, pon],\n"
        "                    dtype=tl.int32,\n"
        "                    is_pure=False,\n"
        "                    pack=1,\n"
        "                )\n"
        "        tl.extra.cuda.gdc_wait()  # every program, padding included, before any exit\n",
    ),
    (
        "from vllm.triton_utils import tl, triton\n",
        "from vllm.triton_utils import tl, triton\n\n"
        "_E22_ATTN_PREFETCH = __import__(\"os\").environ.get(\"E22_ATTN_PREFETCH\", \"0\")\n"
        "assert _E22_ATTN_PREFETCH in (\"0\", \"1\"), f\"E22_ATTN_PREFETCH must be 0 or 1, got {_E22_ATTN_PREFETCH!r}\"\n"
        "_E22_ATTN_PREFETCH = tl.constexpr(_E22_ATTN_PREFETCH == \"1\")\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"attention_sm90.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_ATTN_PREFETCH)")
