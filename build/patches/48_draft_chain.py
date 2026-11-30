# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/dspark.py and models/inkling2/nvidia/ops/dspark.py.
"""E22 DSpark draft layer chain (E22_DRAFT_CHAIN=1).

In each of the three draft layers the FP8 qkv and gate_up GEMVs release their dependents before they finish, but
the kernels after them (Q/K norm + RoPE, SiLU-and-mul) were plain launches, so that release was wasted; and a
`new_zeros` fill of the attention output sat between the norm/RoPE kernel and the KV cache write. With
E22_DRAFT_CHAIN=1 the draft Q/K norm + RoPE and SiLU-and-mul kernels are PDL-launched and wait at entry, before any
load or store (so they read the GEMV outputs only once those are complete), and the attention output is
`new_empty` when attention writes every row: `cu_seqlens_q` gives every request a full block of queries, and a
request with no keys stores zeros, so all `num_reqs * block` rows are written. Same arithmetic: bit-identical.
The context-KV RoPE (rope_) is unchanged. Suggested by Gemini Neon review round 7.
  python3 -I 48_draft_chain.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
EDITS = {
    "ops/dspark.py": [
        (
            "    EPS: tl.constexpr,\n    NORM: tl.constexpr,\n):\n"
            "    t = tl.program_id(0).to(tl.int64)\n    h = tl.program_id(1)\n",
            "    EPS: tl.constexpr,\n    NORM: tl.constexpr,\n    PDL: tl.constexpr = False,\n):\n"
            "    if PDL:  # E22_DRAFT_CHAIN: wait for the qkv GEMV before any load or store\n"
            "        tl.extra.cuda.gdc_wait()\n"
            "    t = tl.program_id(0).to(tl.int64)\n    h = tl.program_id(1)\n",
        ),
        (
            "            EPS=eps,\n            NORM=True,\n        )\n",
            "            EPS=eps,\n            NORM=True,\n"
            "            **({\"PDL\": True, \"launch_pdl\": True} if _E22_DRAFT_CHAIN else {}),\n        )\n",
        ),
        (
            "def _silu_and_mul_kernel(X, Y, stride_x, N: tl.constexpr, BLOCK: tl.constexpr):\n",
            "def _silu_and_mul_kernel(X, Y, stride_x, N: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = False):\n"
            "    if PDL:  # E22_DRAFT_CHAIN: wait for the gate_up GEMV before any load or store\n"
            "        tl.extra.cuda.gdc_wait()\n",
        ),
        (
            "            x, out, x.stride(0), n, 1024, num_warps=4\n        )\n",
            "            x, out, x.stride(0), n, 1024, num_warps=4,\n"
            "            **({\"PDL\": True, \"launch_pdl\": True} if _E22_DRAFT_CHAIN else {}),\n        )\n",
        ),
        (
            "from vllm.triton_utils import tl, tldevice, triton\n",
            "from vllm.triton_utils import tl, tldevice, triton\n\n"
            "_E22_DRAFT_CHAIN = __import__(\"os\").environ.get(\"E22_DRAFT_CHAIN\", \"0\") == \"1\"  # patch 48\n",
        ),
    ],
    "dspark.py": [
        (
            "        out = q.new_zeros((q.shape[0], self.q_size))\n        md = self._metadata()\n",
            "        md = self._metadata()\n"
            "        # E22_DRAFT_CHAIN (patch 48): attention writes every row when the batch is whole blocks.\n"
            "        if (\n"
            "            __import__(\"os\").environ.get(\"E22_DRAFT_CHAIN\", \"0\") == \"1\"\n"
            "            and md is not None\n"
            "            and min(q.shape[0] // self.block, md.seq_lens.shape[0]) * self.block == q.shape[0]\n"
            "        ):\n"
            "            out = q.new_empty((q.shape[0], self.q_size))\n"
            "        else:\n"
            "            out = q.new_zeros((q.shape[0], self.q_size))\n",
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
    print(f"patched {path} (E22_DRAFT_CHAIN)")
