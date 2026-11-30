# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/{ops/loop_splitk.py, sconv.py, attention.py} (Apache-2.0, Copyright the vLLM project).
"""E22 full attention: K and V dynamic conv taps in one split-K launch pair (E22_KV_TAPS_PAIR=1).

Each full-attention visit (8 per decode step) projects its K and V dynamic conv taps with two `low_m_bmm_nt` calls
(E22 track B split-K: `_down_partial_kernel` + `_down_reduce_kernel` each), 32 launches per step. Both have the same
shapes, so with E22_KV_TAPS_PAIR=1 one call with S = 2 does both. Stream s of the batched kernels addresses its x and
weight by s times the element distance between the K and V tensors, so nothing is copied. Each stream's chunks,
products and fixed-order reduction are the ones of its own call: bit-identical, with 16 launches fewer per step.
Other shapes, dtypes or paths keep the two calls. Suggested by Gemini Neon's Frankengine comparison (packed
`dense::proj`).
  python3 -I 39_kv_taps_pair.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
EDITS = {
    "ops/loop_splitk.py": [
        (
            "    _down_reduce_kernel[(s, t)](part, y, t, nc, y.stride(0), y.stride(1), R=r, MP=mp, num_warps=1)\n    return y\n",
            "    _down_reduce_kernel[(s, t)](part, y, t, nc, y.stride(0), y.stride(1), R=r, MP=mp, num_warps=1)\n    return y\n\n\n"
            "def low_m_mm_nt_pair(\n"
            "    x0: torch.Tensor, x1: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor\n"
            ") -> tuple[torch.Tensor, torch.Tensor] | None:\n"
            "    \"\"\"E22_KV_TAPS_PAIR: `low_m_bmm_nt` of (T, K) @ (R, K)^T for two same-shape pairs in one launch pair;\n"
            "    stream 1 is addressed by its element distance from stream 0. None if they do not fit.\"\"\"\n"
            "    t, k = x0.shape\n"
            "    r = w0.shape[0]\n"
            "    if not (\n"
            "        0 < t <= MAX_T and x1.shape == x0.shape and w0.shape == w1.shape == (r, k) and r in (16, 32, 64, 128)\n"
            "        and x0.dtype == x1.dtype == w0.dtype == w1.dtype == torch.bfloat16\n"
            "        and x0.stride() == x1.stride() and x0.stride(1) == 1 and w0.stride() == w1.stride() and w0.stride(1) == 1\n"
            "        and x0.device == x1.device == w0.device == w1.device\n"
            "    ):\n"
            "        return None\n"
            "    dx, dw = x1.data_ptr() - x0.data_ptr(), w1.data_ptr() - w0.data_ptr()\n"
            "    if dx % 2 or dw % 2:\n"
            "        return None\n"
            "    nc = max(1, min(32, triton.cdiv(k, 2 * _BK)))\n"
            "    kchunk = triton.cdiv(triton.cdiv(k, nc), _BK) * _BK\n"
            "    nc = triton.cdiv(k, kchunk)\n"
            "    mp = 16 if t <= 16 else 32\n"
            "    part = torch.empty((2, nc, mp, r), device=x0.device, dtype=torch.float32)\n"
            "    y = torch.empty((2, t, r), device=x0.device, dtype=torch.bfloat16)\n"
            "    _down_partial_kernel[(2, nc)](x0, w0, part, t, k, kchunk, dx // 2, x0.stride(0), dw // 2, w0.stride(0),\n"
            "                                  R=r, MP=mp, BK=_BK, num_warps=4, launch_pdl=_PDL_PY)\n"
            "    _down_reduce_kernel[(2, t)](part, y, t, nc, y.stride(0), y.stride(1), R=r, MP=mp, num_warps=1)\n"
            "    return y[0], y[1]\n",
        ),
    ],
    "sconv.py": [
        (
            "from .ops.loop_splitk import low_m_bmm_nt\n",
            "from .ops.loop_splitk import low_m_bmm_nt, low_m_mm_nt_pair\n",
        ),
        (
            "K_STREAM, V_STREAM, ATTN_STREAM, MLP_STREAM = range(4)\n",
            "K_STREAM, V_STREAM, ATTN_STREAM, MLP_STREAM = range(4)\n\n"
            "_E22_KV_TAPS_PAIR = __import__(\"os\").environ.get(\"E22_KV_TAPS_PAIR\", \"0\")\n"
            "assert _E22_KV_TAPS_PAIR in (\"0\", \"1\"), f\"E22_KV_TAPS_PAIR must be 0 or 1, got {_E22_KV_TAPS_PAIR!r}\"\n"
            "_E22_KV_TAPS_PAIR = _E22_KV_TAPS_PAIR == \"1\"\n\n\n"
            "def e22_kv_dynamic_taps(k_conv, v_conv, x_k: torch.Tensor, x_v: torch.Tensor):\n"
            "    \"\"\"`(k_conv.dynamic_taps(x_k), v_conv.dynamic_taps(x_v))`; with E22_KV_TAPS_PAIR both split-K\n"
            "    projections run in one launch pair when both would take that path.\"\"\"\n"
            "    if (\n"
            "        _E22_KV_TAPS_PAIR\n"
            "        and SPLITK_TAPS\n"
            "        and k_conv.dynamic\n"
            "        and v_conv.dynamic\n"
            "        and x_k.dim() == 2\n"
            "        and 0 < x_k.shape[0] <= _SPLITK_MAX_T\n"
            "        and all(\n"
            "            c.weight_proj.shape[0] in (1, 2, 4) or c.weight_proj.shape[1] < 2560 for c in (k_conv, v_conv)\n"
            "        )\n"
            "    ):\n"
            "        pair = low_m_mm_nt_pair(x_k, x_v, k_conv.weight_proj, v_conv.weight_proj)\n"
            "        if pair is not None:\n"
            "            return pair\n"
            "    return k_conv.dynamic_taps(x_k), v_conv.dynamic_taps(x_v)\n",
        ),
    ],
    "attention.py": [
        (
            "from .sconv import K_STREAM, V_STREAM, Inkling2ShortConv, conv_metadata\n",
            "from .sconv import K_STREAM, V_STREAM, Inkling2ShortConv, conv_metadata, e22_kv_dynamic_taps\n",
        ),
        (
            "            self.k_sconv.dynamic_taps(x_k),\n            self.v_sconv.dynamic_taps(x_v),\n",
            "            *e22_kv_dynamic_taps(self.k_sconv, self.v_sconv, x_k, x_v),\n",
        ),
    ],
}
for name, edits in EDITS.items():
    path = ROOT / name
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: anchor not found exactly once: {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {path} (E22_KV_TAPS_PAIR)")
