# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/loop.py and ops/attn_res.py (Apache-2.0, Copyright the vLLM project).
"""E22 loop messages once per pass (E22_MSG_BATCH=1): one AttnRes launch for all core layers' messages.

On each looped visit, `_run_layer` mixes the pass's message bank (the previous pass's two blocks, fixed for the
whole pass) with that layer's 4 message queries: 24 `_attn_res_row_kernel` launches per decode step (12 core layers
x passes 1 and 2), ~2.7 us each. The bank does not change within a pass, and the 12 layers' queries are one
contiguous (12, 4, D) buffer. With E22_MSG_BATCH=1 the pass restart runs one launch over all 48 queries and each
visit takes its 4-row slice.

The row kernel's program (query, token) computes the same thing whatever the number of queries in the launch, so
the slices are bit-identical to the per-layer launches. The batch is used only while tokens x 4 <= 256, where the
per-layer calls take the row kernel too. A new `force_row` argument keeps the 48-query launch on the row kernel.
Suggested by Gemini Neon review round 3.
  python3 -I 28_message_batch.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
EDITS = {
    "ops/attn_res.py": [
        ("    eps: float = 1e-6,\n) -> torch.Tensor:\n    \"\"\"Mix `[*stack, last (+ addend)]` with each pseudo-query.\n",
         "    eps: float = 1e-6,\n    force_row: bool = False,\n) -> torch.Tensor:\n"
         "    \"\"\"Mix `[*stack, last (+ addend)]` with each pseudo-query.\n"),
        ("    if num_tokens * num_q <= 256:\n", "    if num_tokens * num_q <= 256 or force_row:\n"),
    ],
    "loop.py": [
        (
            "            messages = attn_res(\n"
            "                bank[:1],\n"
            "                bank[1],\n"
            "                None,\n"
            "                self.message_queries[i - self.loop_core.start],\n"
            "                None,\n"
            "                0.0,\n"
            "                True,\n"
            "            )\n",
            "            batched = getattr(self, \"_e22_messages\", None)\n"
            "            if batched is not None:  # E22_MSG_BATCH: this layer's rows of the pass's one launch\n"
            "                n = self.message_queries.shape[1]\n"
            "                j = i - self.loop_core.start\n"
            "                messages = batched[j * n : (j + 1) * n]\n"
            "            else:\n"
            "                messages = attn_res(\n"
            "                    bank[:1],\n"
            "                    bank[1],\n"
            "                    None,\n"
            "                    self.message_queries[i - self.loop_core.start],\n"
            "                    None,\n"
            "                    0.0,\n"
            "                    True,\n"
            "                )\n",
        ),
        (
            "                bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()\n",
            "                bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()\n"
            "                if _E22_MSG_BATCH and num_tokens * self.message_queries.shape[1] <= 256:\n"
            "                    self._e22_messages = attn_res(\n"
            "                        bank[:1],\n"
            "                        bank[1],\n"
            "                        None,\n"
            "                        self.message_queries.view(-1, hidden),\n"
            "                        None,\n"
            "                        0.0,\n"
            "                        True,\n"
            "                        force_row=True,\n"
            "                    )\n",
        ),
        (
            "        aux_hidden_states = []\n        next_norm: nn.Module | None\n",
            "        aux_hidden_states = []\n        self._e22_messages = None\n        next_norm: nn.Module | None\n",
        ),
        (
            "from .ops.attn_res import attn_res\n",
            "from .ops.attn_res import attn_res\n\n"
            "_E22_MSG_BATCH = __import__(\"os\").environ.get(\"E22_MSG_BATCH\", \"0\")\n"
            "assert _E22_MSG_BATCH in (\"0\", \"1\"), f\"E22_MSG_BATCH must be 0 or 1, got {_E22_MSG_BATCH!r}\"\n"
            "_E22_MSG_BATCH = _E22_MSG_BATCH == \"1\"\n",
        ),
    ],
}
for name, edits in EDITS.items():
    path = ROOT / name
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: anchor not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {path} (E22_MSG_BATCH)")
