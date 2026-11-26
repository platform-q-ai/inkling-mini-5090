# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/dspark.py, models/inkling2/speculator.py (Apache-2.0, Copyright the vLLM project).
"""E22 Track A step 2: reduced draft vocabulary for Inkling2 DSpark (E22_DRAFT_VOCAB=<file of target token ids>).

Per decode step the drafter reads the full bf16 LM head twice over: the base logits (7 rows x 201k x 2304, 0.93 GB,
~0.55 ms) and the Markov fold (7 sequential steps x 201k x 256, ~0.46 ms) - ~1 ms of the ~2.2 ms drafter at 1 stream.
With a reduced vocabulary both read only the kept rows. Exactness: probabilistic drafts are scattered back into the
target vocabulary (-inf elsewhere) before sampling, exactly as vLLM's generic DSpark does for checkpoints with a
reduced draft vocab (`_d2t_scatter_index`), so rejection sampling sees the true draft distribution and the output
distribution is unchanged; only acceptance can drop (a token outside the set can never be drafted).
Unset E22_DRAFT_VOCAB = unchanged behaviour. Anchored edits; each must match exactly once.
  python3 -I patch_draftvocab.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent


def patch(rel, old, new, what):
    path = ROOT / rel
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"anchor for {what} not found exactly once in {path}")
    path.write_text(text.replace(old, new))
    print(f"patched {path} ({what})")


DS = "models/inkling2/nvidia/dspark.py"
patch(DS, "class Inkling2DSparkModel(nn.Module):\n",
      "def _e22_draft_vocab(num_rows: int, device: torch.device) -> torch.Tensor | None:\n"
      "    \"\"\"E22 Track A: sorted int64 target ids of the reduced draft vocab, or None.\"\"\"\n"
      "    import os\n"
      "\n"
      "    path = os.environ.get(\"E22_DRAFT_VOCAB\")\n"
      "    if not path:\n"
      "        return None\n"
      "    ids = sorted({int(line) for line in open(path) if line.strip()})\n"
      "    assert ids and ids[0] >= 0 and ids[-1] < num_rows, (len(ids), num_rows)\n"
      "    return torch.tensor(ids, dtype=torch.int64, device=device)\n"
      "\n"
      "\n"
      "class Inkling2DSparkModel(nn.Module):\n",
      "draft vocab loader")
patch(DS, "        head.fold(self.lm_head.weight)\n",
      "        if getattr(self, \"_e22_ids\", None) is None:  # E22 Track A: reduced draft vocab\n"
      "            self._e22_ids = _e22_draft_vocab(\n"
      "                self.lm_head.weight.shape[0], self.lm_head.weight.device\n"
      "            )\n"
      "            self._e22_head = None\n"
      "        if self._e22_ids is None:\n"
      "            head.fold(self.lm_head.weight)\n"
      "        else:\n"
      "            if self._e22_head is None:\n"
      "                self._e22_head = self.lm_head.weight.index_select(0, self._e22_ids)\n"
      "            else:  # in place: CUDA graphs keep pointing at it\n"
      "                torch.index_select(\n"
      "                    self.lm_head.weight, 0, self._e22_ids, out=self._e22_head\n"
      "                )\n"
      "            head.fold(self._e22_head)\n",
      "fold over the kept rows")
patch(DS, "        assert self.lm_head is not None\n        return linear(hidden_states, self.lm_head.weight)\n",
      "        assert self.lm_head is not None\n"
      "        if getattr(self, \"_e22_head\", None) is not None:  # E22 Track A\n"
      "            return linear(hidden_states, self._e22_head)\n"
      "        return linear(hidden_states, self.lm_head.weight)\n",
      "reduced base logits")
patch(DS, "        return greedy_argmax(self.markov_logits(base_logits, bias))\n",
      "        return self.map_draft_to_target(\n"
      "            greedy_argmax(self.markov_logits(base_logits, bias))\n"
      "        )\n",
      "greedy drafts mapped to target ids")
patch(DS, "    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:\n        return draft_ids\n",
      "    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:\n"
      "        if getattr(self, \"_e22_ids\", None) is not None:  # E22 Track A\n"
      "            return self._e22_ids[draft_ids]\n"
      "        return draft_ids\n",
      "draft->target id map")
patch("models/inkling2/speculator.py",
      "        model.attach_target(target_model.get_language_model())\n        return model\n",
      "        model.attach_target(target_model.get_language_model())\n"
      "        ids = getattr(model, \"_e22_ids\", None)  # E22 Track A: reduced draft vocab\n"
      "        if ids is not None:\n"
      "            assert self.use_draft_logits, \"E22_DRAFT_VOCAB needs probabilistic drafts\"\n"
      "            # Same scatter as DSparkSpeculator.load_draft_model's reduced-vocab path.\n"
      "            self._d2t_scatter_index = ids\n"
      "            self._draft_scatter_buf = torch.full(\n"
      "                (self.max_num_reqs, self.vocab_size),\n"
      "                float(\"-inf\"),\n"
      "                dtype=self.draft_logits_spec(self.vllm_config)[0],\n"
      "                device=self.device,\n"
      "            )\n"
      "        return model\n",
      "scatter reduced draft logits into target vocab")
