# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/loop.py (Apache-2.0, Copyright the vLLM project).
"""E22 no AttnRes mix at a loop pass's end (E22_PASS_END_CONV=1).

The last core layer of loop passes 0 and 1 ends, like every layer, with the MLP short conv plus the AttnRes mix of
its output with the next visit's query (`conv_mix`). The next visit is the core's first layer in a new pass, which
restarts from the prelude's mixes, so `forward` discards those mixes: 2 wasted `_attn_res_row_kernel` launches per
decode step. With E22_PASS_END_CONV=1 those two visits run only the MLP short conv (`Inkling2ShortConv.forward`,
same `short_conv` call and arguments as `conv_mix`'s sm_120 path), writing the same stack row. Restricted to
sm_120 without the fused all-reduce, where `conv_mix` is exactly that `short_conv` + `attn_res`.
Suggested by Gemini Neon review round 3.
  python3 -I 30_pass_end_conv.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/loop.py"
EDITS = [
    (
        "            # The MoE output is all-reduced (in bf16) inside layer.mlp.\n"
        "            outputs = layer.mlp_sconv.conv_mix(\n",
        "            # The MoE output is all-reduced (in bf16) inside layer.mlp.\n"
        "            if (\n"
        "                _E22_PASS_END_CONV\n"
        "                and getattr(self, \"_e22_discard_mix\", False)\n"
        "                and conv_metadata(owner) is not None\n"
        "                and __import__(\"vllm.platforms\", fromlist=[\"x\"]).current_platform.is_device_capability_family(120)\n"
        "            ):\n"
        "                # E22: a pass restart discards this visit's mixes; run the short conv alone.\n"
        "                layer.mlp_sconv(\n"
        "                    layer.mlp(mlp_in[0], pass_idx=pass_idx),\n"
        "                    positions,\n"
        "                    addend=attn_out,\n"
        "                    residual=residual,\n"
        "                    out=stack[num_blocks],\n"
        "                    owner=owner,\n"
        "                )\n"
        "                return num_blocks, stack[num_blocks : num_blocks + 1]\n"
        "            outputs = layer.mlp_sconv.conv_mix(\n",
    ),
    (
        "            num_blocks, inputs = self._run_layer(\n",
        "            self._e22_discard_mix = (\n"
        "                visit + 1 < len(visits) and visits[visit + 1][0] == core.start and visits[visit + 1][1] > 0\n"
        "            )\n"
        "            num_blocks, inputs = self._run_layer(\n",
    ),
    (
        "from .ops.attn_res import attn_res\n",
        "from .ops.attn_res import attn_res\n\n"
        "_E22_PASS_END_CONV = __import__(\"os\").environ.get(\"E22_PASS_END_CONV\", \"0\")\n"
        "assert _E22_PASS_END_CONV in (\"0\", \"1\"), f\"E22_PASS_END_CONV must be 0 or 1, got {_E22_PASS_END_CONV!r}\"\n"
        "_E22_PASS_END_CONV = _E22_PASS_END_CONV == \"1\"\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"loop.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_PASS_END_CONV)")
