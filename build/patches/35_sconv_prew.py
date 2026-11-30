# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/sconv.py (Apache-2.0, Copyright the vLLM project).
"""E22 short conv: static tap weights loaded before the PDL wait (E22_SCONV_PREW=1).

At decode (`CACHE_FIRST`, the static W = 4 conv) `_sconv_kernel` loads the earlier steps' cached taps before
waiting on the producer of `x`, but loads its four static per-channel weights inside the tap sum, after the wait.
96 launches per decode step; with patch 33 the 48 attention-side ones launch during the FP8 GEMV's tail. With
E22_SCONV_PREW=1 the weights are loaded with the cached taps, before the wait, and passed to `_tap_sum`, which uses
them instead of loading them. Same values, same operations: bit-identical. Suggested by Gemini Neon review round 5.
  python3 -I 35_sconv_prew.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/sconv.py"
EDITS = [
    (
        "    preloaded=None,\n    READ_CACHE: tl.constexpr = False,\n):\n",
        "    preloaded=None,\n    READ_CACHE: tl.constexpr = False,\n    preloaded_w=None,\n):\n",
    ),
    (
        "        else:\n"
        "            w = tl.load(\n"
        "                weight_ptr + coff * stride_w0 + k * stride_w1, mask=c_mask, other=0\n"
        "            )\n"
        "            w = w.to(dtype).to(tl.float32)[None, :]\n",
        "        elif preloaded_w is not None:  # E22_SCONV_PREW: loaded before the PDL wait\n"
        "            w = preloaded_w[k]\n"
        "        else:\n"
        "            w = tl.load(\n"
        "                weight_ptr + coff * stride_w0 + k * stride_w1, mask=c_mask, other=0\n"
        "            )\n"
        "            w = w.to(dtype).to(tl.float32)[None, :]\n",
    ),
    (
        "        cached3 = _cached_tap(*taps, 0)\n        tl.extra.cuda.gdc_wait()\n",
        "        cached3 = _cached_tap(*taps, 0)\n"
        "        if _E22_SCONV_PREW:  # static weights, as _tap_sum loads them\n"
        "            wdt = cache_ptr.dtype.element_ty\n"
        "            pw0 = tl.load(weight_ptr + coff * stride_w0, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]\n"
        "            pw1 = tl.load(weight_ptr + coff * stride_w0 + stride_w1, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]\n"
        "            pw2 = tl.load(weight_ptr + coff * stride_w0 + 2 * stride_w1, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]\n"
        "            pw3 = tl.load(weight_ptr + coff * stride_w0 + 3 * stride_w1, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]\n"
        "        tl.extra.cuda.gdc_wait()\n",
    ),
    (
        "        preloaded = (cached0, cached1, cached2, cached3)\n"
        "        acc = _tap_sum(*tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, preloaded)\n",
        "        preloaded = (cached0, cached1, cached2, cached3)\n"
        "        if _E22_SCONV_PREW:\n"
        "            acc = _tap_sum(*tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, preloaded, preloaded_w=(pw0, pw1, pw2, pw3))\n"
        "        else:\n"
        "            acc = _tap_sum(*tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, preloaded)\n",
    ),
    (
        "from vllm.triton_utils import tl, triton\n",
        "from vllm.triton_utils import tl, triton\n\n"
        "_E22_SCONV_PREW = __import__(\"os\").environ.get(\"E22_SCONV_PREW\", \"0\")\n"
        "assert _E22_SCONV_PREW in (\"0\", \"1\"), f\"E22_SCONV_PREW must be 0 or 1, got {_E22_SCONV_PREW!r}\"\n"
        "_E22_SCONV_PREW = tl.constexpr(_E22_SCONV_PREW == \"1\")\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"sconv.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_SCONV_PREW)")
