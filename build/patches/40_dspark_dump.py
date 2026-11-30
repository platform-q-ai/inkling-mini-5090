# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/speculator.py (Apache-2.0, Copyright the vLLM project).
"""E22 drafter training tooling: dump DSpark draft inputs and outputs (E22_DSPARK_DUMP=<dir>, eager only).

For training or fine-tuning the DSpark drafter outside vLLM. With E22_DSPARK_DUMP set (and --enforce-eager: the
dumps run on the host between kernels, which CUDA graphs would skip), the Inkling2 speculator writes, per call:
  ctx-<n>.pt    every target-feature row it stores as draft context: positions, the group-0 context slots (-1: not
                stored, e.g. rejected rows), and the four raw target taps (visits 5, 23, 41 and the final-norm output)
  draft-<n>.pt  every draft step: the block hidden states after the draft's final norm (one row per mask position),
                the mask positions, the anchor token, the base logits and the drafted tokens
Off (unset) by default; nothing else changes.
  python3 -I 40_dspark_dump.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/speculator.py"
EDITS = [
    (
        "class Inkling2DSparkSpeculator(DSparkSpeculator):\n",
        "_E22_DUMP = __import__(\"os\").environ.get(\"E22_DSPARK_DUMP\") or None\n"
        "_E22_DUMP_N = [0]\n\n\n"
        "def _e22_dump(kind: str, **tensors) -> None:\n"
        "    \"\"\"E22_DSPARK_DUMP: one CPU copy of `tensors` per call.\"\"\"\n"
        "    path = Path(_E22_DUMP) / f\"{kind}-{_E22_DUMP_N[0]:08d}.pt\"\n"
        "    _E22_DUMP_N[0] += 1\n"
        "    torch.save({k: v.detach().cpu().clone() for k, v in tensors.items()}, path)\n\n\n"
        "class Inkling2DSparkSpeculator(DSparkSpeculator):\n",
    ),
    (
        "import torch\nimport torch.nn as nn\n",
        "from pathlib import Path\n\nimport torch\nimport torch.nn as nn\n",
    ),
    (
        "    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:\n",
        "    def _precompute_context_kv(self, start: int, end: int, dummy_run: bool = False) -> None:\n"
        "        super()._precompute_context_kv(start, end, dummy_run)\n"
        "        if _E22_DUMP and not dummy_run and end > start and not torch.cuda.is_current_stream_capturing():\n"
        "            _e22_dump(\n"
        "                \"ctx\",\n"
        "                positions=self.context_positions[start:end],\n"
        "                slots=self._context_slot_mappings[0][start:end],\n"
        "                features=self.hidden_states[start:end],\n"
        "            )\n\n"
        "    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:\n",
    ),
    (
        "            self.draft_tokens[:num_reqs, i] = prev\n",
        "            self.draft_tokens[:num_reqs, i] = prev\n"
        "        if _E22_DUMP and not torch.cuda.is_current_stream_capturing():\n"
        "            _e22_dump(\n"
        "                \"draft\",\n"
        "                hidden=hidden.view(num_reqs, n_spec, -1),\n"
        "                positions=sample_pos,\n"
        "                anchor=self.input_buffers.input_ids[self._anchor_idx[:num_reqs]],\n"
        "                base_logits=base_logits,\n"
        "                tokens=self.draft_tokens[:num_reqs],\n"
        "            )\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"speculator.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_DSPARK_DUMP)")
