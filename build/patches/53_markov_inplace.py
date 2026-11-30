# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/dspark.py and models/inkling2/nvidia/ops/dspark.py.
"""E22 DSpark Markov step: in-place rnn_proj and an early release (E22_MARKOV_IP=1).

Each of the 7 Markov steps per draft adds the [state, previous token] term of rnn_proj to that step's precomputed
fp32 context with torch.addmm(context, inputs, W.T, out_dtype=float32), which copies the context into a new tensor
before cuBLAS accumulates into it (beta = 1). The step's context row is used by that step only (the speculator
passes context[i]), so with E22_MARKOV_IP=1 the addmm writes in place (out=context): the same cuBLAS kernel and
values without the copy (bitwise equal at 1 to 8 streams). The gate kernel that follows also releases its PDL
successor at entry: the fold GEMV only L2-prefetches its static weights before its own wait. Bit-identical.
Suggested by Gemini Neon review round 7.
  python3 -I 53_markov_inplace.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
EDITS = {
    "dspark.py": [
        (
            "        raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)\n",
            "        # E22 patch 53: context is this step's only (the speculator passes context[i])\n"
            "        if _E22_MARKOV_IP and context.is_contiguous() and context.dtype == torch.float32:\n"
            "            raw = torch.addmm(context, inputs, weight.T, out=context, out_dtype=torch.float32)\n"
            "        else:\n"
            "            raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)\n",
        ),
        (
            "class Inkling2MarkovHead(nn.Module):\n",
            "_E22_MARKOV_IP = __import__(\"os\").environ.get(\"E22_MARKOV_IP\", \"0\") == \"1\"  # patch 53\n\n\n"
            "class Inkling2MarkovHead(nn.Module):\n",
        ),
    ],
    "ops/dspark.py": [
        (
            "def _markov_gate_kernel(RAW, STATE, OUT, LATENT, RANK: tl.constexpr):\n",
            "def _markov_gate_kernel(RAW, STATE, OUT, LATENT, RANK: tl.constexpr, TRIG: tl.constexpr = False):\n"
            "    if TRIG:  # E22_MARKOV_IP: the fold GEMV only prefetches static weights before its wait\n"
            "        tl.extra.cuda.gdc_launch_dependents()\n",
        ),
        (
            "        _markov_gate_kernel[(rows,)](raw, state, out, latent, rank)\n",
            "        _markov_gate_kernel[(rows,)](\n"
            "            raw, state, out, latent, rank,\n"
            "            TRIG=__import__(\"os\").environ.get(\"E22_MARKOV_IP\", \"0\") == \"1\",\n"
            "        )\n",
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
    print(f"patched {path} (E22_MARKOV_IP)")
