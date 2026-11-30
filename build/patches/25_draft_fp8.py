# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/dspark.py (Apache-2.0, Copyright the vLLM project).
"""E22 drafter GEMVs: FP8 reduced draft head (E22_DRAFT_FP8=1) and Markov fold via the decode GEMV (E22_DRAFT_FOLD=1).

Both change only the drafter's logits. The target's distribution stays exact (rejection sampling).
  1. The reduced draft head `_e22_head` (16384 x 2304, the E22_DRAFT_VOCAB rows of the LM head) is a plain
     tensor. E22_DENSE_FP8 quantizes only model parameters, so it stays bf16. At 1 stream its GEMV reads 75.5 MB
     in 46.6 us per step. Made an (unregistered) Parameter, it is quantized on first use like the other dense
     weights and its GEMV reads half the bytes.
  2. The Markov head's per-step `torch.addmm(fold_bias, latent, fold_weight.T)` (16384 x 256, 7 per step)
     dispatches to cuBLAS gemv at one row: 8.2 us each. It goes through the decode GEMV (`sm12x_bf16_gemv`, bf16
     weights since fold_weight is derived) when that accepts the shapes.
Measured (1 stream, 4 prompts, greedy, outputs identical): both -0.6%, fold alone ~-0.3%. At temperature 1
the FP8 head gave run-to-run different acceptance on the same seeds (JSON 0.168 vs 0.234; bf16 configs repeat
exactly), so only the fold is a shipped default. Suggested by Gemini Neon review round 2.
  python3 -I 25_draft_fp8.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/dspark.py"
EDITS = [
    (
        "                self._e22_head = self.lm_head.weight.index_select(0, self._e22_ids)\n",
        "                self._e22_head = self.lm_head.weight.index_select(0, self._e22_ids)\n"
        "                if _E22_DRAFT_FP8:  # a Parameter (not registered): E22_DENSE_FP8 quantizes it on first use\n"
        "                    object.__setattr__(self, \"_e22_head\", nn.Parameter(self._e22_head, requires_grad=False))\n",
    ),
    (
        "        return state, torch.addmm(self.fold_bias, latent, self.fold_weight.T)\n",
        "        if _E22_DRAFT_FOLD and _e22_use_gemv(latent, self.fold_weight, self.fold_bias):\n"
        "            return state, _e22_gemv(latent, self.fold_weight, self.fold_bias)\n"
        "        return state, torch.addmm(self.fold_bias, latent, self.fold_weight.T)\n",
    ),
    (
        "from .ops.linear import linear\n",
        "from .ops.linear import linear\n"
        "from .ops.gemv import sm12x_bf16_gemv as _e22_gemv, use_sm12x_bf16_gemv as _e22_use_gemv\n\n"
        "_E22_DRAFT_FP8 = __import__(\"os\").environ.get(\"E22_DRAFT_FP8\", \"0\")\n"
        "assert _E22_DRAFT_FP8 in (\"0\", \"1\"), f\"E22_DRAFT_FP8 must be 0 or 1, got {_E22_DRAFT_FP8!r}\"\n"
        "_E22_DRAFT_FP8 = _E22_DRAFT_FP8 == \"1\"\n"
        "_E22_DRAFT_FOLD = __import__(\"os\").environ.get(\"E22_DRAFT_FOLD\", \"0\")\n"
        "assert _E22_DRAFT_FOLD in (\"0\", \"1\"), f\"E22_DRAFT_FOLD must be 0 or 1, got {_E22_DRAFT_FOLD!r}\"\n"
        "_E22_DRAFT_FOLD = _E22_DRAFT_FOLD == \"1\"\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"dspark.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_DRAFT_FP8, E22_DRAFT_FOLD)")
