# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/sconv.py (Apache-2.0, Copyright the vLLM project).
"""E22 attention prologue: K/V conv cached taps loaded before the PDL wait (E22_PRO_PREWAIT=1).

`_attn_prologue_kernel` (48 per decode step) runs each layer's K/V short convs and the q/r clipping. It waits on
its first line. With patch 33, 40 of them launch during the q/k/v/r FP8 GEMV's tail. The hidden-stream short conv
already loads its earlier steps' conv taps before the wait (`CACHE_FIRST`). That path is static-only, though, and
the K/V convs have dynamic taps, which index lags the other way round. With E22_PRO_PREWAIT=1 the K/V programs load
the same four cached taps (the same `_cached_tap` masks and loads `_tap_sum`'s cache path uses: rows of earlier
forwards, written in earlier steps; this step writes only its own tokens' rows, and the hidden-stream convs write
other columns) from step metadata and the block table, then wait. Then they trigger the attention kernel, so it
still launches after the wait, and add the taps in `_tap_sum`. The q/r programs keep the wait on their first line.
Every program waits. Bit-identical. Suggested by Gemini Neon review rounds 4 and 5.
  python3 -I 36_prologue_prewait.py      (inside the image, after 35_sconv_prew.py)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/sconv.py"
EDITS = [
    (
        "    CACHE_FIRST: tl.constexpr = False,\n    tile_reads_cache=True,\n):\n",
        "    CACHE_FIRST: tl.constexpr = False,\n    tile_reads_cache=True,\n    CACHE_FIRST_DYN: tl.constexpr = False,\n):\n",
    ),
    (
        "    dtype = cache_ptr.dtype.element_ty\n"
        "    cur = tl.load(x_ptr + toff[:, None] * stride_x + coff[None, :], mask=tc_mask)\n",
        "    if CACHE_FIRST_DYN:  # E22_PRO_PREWAIT: earlier steps' taps, in _tap_sum's k order, before the wait\n"
        "        tl.static_assert(W == 4)\n"
        "        dtaps = (\n"
        "            cache_ptr, cache_col, stride_c_blk, stride_c_n, N, c_mask, block_table_ptr, stride_bt,\n"
        "            max_blocks, req, pos, toff, qstart, valid,\n"
        "        )\n"
        "        if dyn_ptr is not None:  # lag = k\n"
        "            dcached = (_cached_tap(*dtaps, 0), _cached_tap(*dtaps, 1), _cached_tap(*dtaps, 2), _cached_tap(*dtaps, 3))\n"
        "        else:  # lag = W - 1 - k\n"
        "            dcached = (_cached_tap(*dtaps, 3), _cached_tap(*dtaps, 2), _cached_tap(*dtaps, 1), _cached_tap(*dtaps, 0))\n"
        "        tl.extra.cuda.gdc_wait()\n"
        "        tl.extra.cuda.gdc_launch_dependents()  # the attention kernel still launches after the wait\n"
        "    dtype = cache_ptr.dtype.element_ty\n"
        "    cur = tl.load(x_ptr + toff[:, None] * stride_x + coff[None, :], mask=tc_mask)\n",
    ),
    (
        "    if CACHE_FIRST:\n        preloaded = (cached0, cached1, cached2, cached3)\n",
        "    if CACHE_FIRST_DYN:\n"
        "        acc = _tap_sum(*tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, dcached)\n"
        "    elif CACHE_FIRST:\n        preloaded = (cached0, cached1, cached2, cached3)\n",
    ),
    (
        "        stride_dyn,\n        D,\n    )\n    y = y.to(k_ptr.dtype.element_ty).to(tl.float32)\n",
        "        stride_dyn,\n        D,\n        CACHE_FIRST_DYN=_E22_PRO_PREWAIT,\n    )\n"
        "    y = y.to(k_ptr.dtype.element_ty).to(tl.float32)\n",
    ),
    (
        "    tl.extra.cuda.gdc_wait()\n"
        "    # The decode attention kernel prefetches cached keys meanwhile.\n"
        "    tl.extra.cuda.gdc_launch_dependents()\n",
        "    if _E22_PRO_PREWAIT:  # the K/V programs wait inside _conv, after loading their cached taps\n"
        "        if FUSE_QR and tl.program_id(2) >= 2:\n"
        "            tl.extra.cuda.gdc_wait()\n"
        "            tl.extra.cuda.gdc_launch_dependents()\n"
        "    else:\n"
        "        tl.extra.cuda.gdc_wait()\n"
        "        # The decode attention kernel prefetches cached keys meanwhile.\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n",
    ),
    (
        "from vllm.triton_utils import tl, triton\n",
        "from vllm.triton_utils import tl, triton\n\n"
        "_E22_PRO_PREWAIT = __import__(\"os\").environ.get(\"E22_PRO_PREWAIT\", \"0\")\n"
        "assert _E22_PRO_PREWAIT in (\"0\", \"1\"), f\"E22_PRO_PREWAIT must be 0 or 1, got {_E22_PRO_PREWAIT!r}\"\n"
        "_E22_PRO_PREWAIT = tl.constexpr(_E22_PRO_PREWAIT == \"1\")\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"sconv.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_PRO_PREWAIT)")
