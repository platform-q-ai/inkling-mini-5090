# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/loop.py (after patches 28 and 30).
"""E22 loop pass restarts without copies (E22_PASS_NOCOPY=1, with E22_MSG_BATCH=1).

Every forward cloned the prelude's partial block before core pass 0 and, at each later pass restart, cloned the
previous pass's two blocks as the messages' bank and copied the saved partial back: five device copies per step,
each a plain launch that also broke the PDL chain around it. When the core starts on an AttnRes block boundary
(core.start % block_size == 0, as in Inkling 2 Mini) the core's first layer opens a new block, so the prelude's
partial block stack[prelude_blocks] is never written again: the clone and the restore are no-ops. With the batched
messages (E22_MSG_BATCH, one launch at the restart) the bank's blocks are read right away, and they are next
written by the first core layer's MLP short conv, behind that layer's plain (non-PDL) GEMV launches: the bank
clone is not needed either. The restore copy was also the barrier that let the first core layer's attention blend
load the batched messages before its PDL wait (E22_PAIR_PREWAIT); without it that layer's blends load them after
the wait (its predecessor, the prelude mix or the messages kernel, waits on the messages kernel before it
finishes). The later 11 core layers are behind plain GEMV launches and keep the early load. Same values:
bit-identical. Suggested by Gemini Neon review round 7.
  python3 -I 50_pass_nocopy.py      (inside the image, after 28 and 30)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/loop.py"
EDITS = [
    (
        "_E22_MSG_BATCH = _E22_MSG_BATCH == \"1\"\n",
        "_E22_MSG_BATCH = _E22_MSG_BATCH == \"1\"\n"
        "_E22_PASS_NOCOPY = __import__(\"os\").environ.get(\"E22_PASS_NOCOPY\", \"0\") == \"1\"  # patch 50\n",
    ),
    (
        "        inputs = bank = prelude_blocks = prelude_partial = prelude_dests = None\n",
        "        inputs = bank = prelude_blocks = prelude_partial = prelude_dests = None\n"
        "        # E22_PASS_NOCOPY: the core opens a block, so the prelude's partial block is never written again.\n"
        "        nocopy = _E22_PASS_NOCOPY and core.start % self.block_size == 0\n"
        "        self._e22_nocopy = False\n",
    ),
    (
        "                prelude_blocks = num_blocks\n"
        "                prelude_partial = stack[num_blocks].clone()\n",
        "                prelude_blocks = num_blocks\n"
        "                prelude_partial = stack[num_blocks] if nocopy else stack[num_blocks].clone()\n",
    ),
    (
        "                bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()\n"
        "                if _E22_MSG_BATCH and num_tokens * self.message_queries.shape[1] <= 256:\n",
        "                batch_msgs = _E22_MSG_BATCH and num_tokens * self.message_queries.shape[1] <= 256\n"
        "                self._e22_nocopy = nocopy and batch_msgs\n"
        "                if self._e22_nocopy:  # read now by the messages launch, written behind plain launches\n"
        "                    bank = stack[prelude_blocks + 1 : num_blocks + 1]\n"
        "                else:\n"
        "                    bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()\n"
        "                if batch_msgs:\n",
    ),
    (
        "                num_blocks = prelude_blocks\n"
        "                stack[num_blocks].copy_(prelude_partial)\n",
        "                num_blocks = prelude_blocks\n"
        "                if not nocopy:\n"
        "                    stack[num_blocks].copy_(prelude_partial)\n",
    ),
    (
        "                layer._e22_msg_ready = True  # written at the pass restart\n",
        "                # Written at the pass restart; without the restore copy (E22_PASS_NOCOPY) the first core\n"
        "                # layer's blends follow the messages launch through PDL only, so they load after the wait.\n"
        "                layer._e22_msg_ready = not (getattr(self, \"_e22_nocopy\", False) and j == 0)\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once: {old[:70]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_PASS_NOCOPY)")
