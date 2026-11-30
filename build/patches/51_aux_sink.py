# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/loop.py and models/inkling2/speculator.py.
"""E22 DSpark target features written in place (E22_AUX_SINK=1).

The target forward cloned its three tapped blocks and returned them with its output; after the forward the
speculator concatenated the four into a temporary and copied it into its feature buffer (`hidden_states`,
(tokens, 4 * hidden)). With E22_AUX_SINK=1 the speculator binds that buffer to the target model, which copies each
tap straight into its column range (instead of a clone) and its output into the last one, and the speculator skips
the store when the features already sit there. Same values in the same buffer: bit-identical. The buffer is only
read by the draft, which runs after the target forward on the same stream. Suggested by Gemini Neon review round 7.
  python3 -I 51_aux_sink.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2"
LOOP = [
    (
        "            if visit in self.aux_hidden_state_layers:\n"
        "                aux_hidden_states.append(stack[num_blocks].clone())\n",
        "            if visit in self.aux_hidden_state_layers:\n"
        "                if sink is not None:  # E22_AUX_SINK: straight into the speculator's feature buffer\n"
        "                    k = len(aux_hidden_states)\n"
        "                    dst = sink[:num_tokens, k * hidden : (k + 1) * hidden]\n"
        "                    dst.copy_(stack[num_blocks])\n"
        "                    aux_hidden_states.append(dst)\n"
        "                else:\n"
        "                    aux_hidden_states.append(stack[num_blocks].clone())\n",
    ),
    (
        "        aux_hidden_states = []\n        self._e22_messages = None\n",
        "        aux_hidden_states = []\n        self._e22_messages = None\n"
        "        sink = getattr(self, \"_e22_aux_sink\", None)  # E22_AUX_SINK (patch 51)\n"
        "        if sink is not None and not (\n"
        "            num_tokens <= sink.shape[0]\n"
        "            and sink.shape[1] == (len(self.aux_hidden_state_layers) + 1) * hidden\n"
        "            and sink.dtype == inputs_embeds.dtype\n"
        "        ):\n"
        "            sink = None\n",
    ),
    (
        "        if self.aux_hidden_state_layers:\n            return out, [*aux_hidden_states, out]\n        return out\n",
        "        if self.aux_hidden_state_layers:\n"
        "            if sink is not None:\n"
        "                k = len(aux_hidden_states)\n"
        "                dst = sink[:num_tokens, k * hidden : (k + 1) * hidden]\n"
        "                dst.copy_(out)\n"
        "                return out, [*aux_hidden_states, dst]\n"
        "            return out, [*aux_hidden_states, out]\n"
        "        return out\n",
    ),
]
SPEC = [
    (
        "        model.attach_target(target_model.get_language_model())\n",
        "        model.attach_target(target_model.get_language_model())\n"
        "        if __import__(\"os\").environ.get(\"E22_AUX_SINK\", \"0\") == \"1\":  # E22 patch 51\n"
        "            lm = target_model.get_language_model()\n"
        "            getattr(lm, \"model\", lm)._e22_aux_sink = self.hidden_states\n",
    ),
    (
        "    def prepare_context_anchor(\n",
        "    def _store_hidden_states(self, num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens=0):\n"
        "        # E22_AUX_SINK (patch 51): the target forward already wrote the features into hidden_states.\n"
        "        if aux_hidden_states and self._aux_staging is None and all(\n"
        "            h.data_ptr() == self.hidden_states[0, k * h.shape[1]].data_ptr()\n"
        "            and h.stride(0) == self.hidden_states.stride(0)\n"
        "            and h.shape[0] >= num_tokens\n"
        "            for k, h in enumerate(aux_hidden_states)\n"
        "        ) and len(aux_hidden_states) * aux_hidden_states[0].shape[1] == self.hidden_states.shape[1]:\n"
        "            return\n"
        "        super()._store_hidden_states(num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens)\n\n"
        "    def prepare_context_anchor(\n",
    ),
]
for name, edits in (("nvidia/loop.py", LOOP), ("speculator.py", SPEC)):
    path = ROOT / name
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: anchor not found exactly once: {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {path} (E22_AUX_SINK)")
