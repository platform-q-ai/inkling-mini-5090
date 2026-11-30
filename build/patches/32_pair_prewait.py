# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/loop.py and loop.py (Apache-2.0, Copyright the vLLM project).
"""E22 loop controller: message loaded before the PDL wait (E22_PAIR_PREWAIT=1).

Each looped visit's controller chain starts with `_pair_rms_norm_kernel` (48 per decode step), PDL-launched under
E22_PDL2 behind the AttnRes kernel that writes its `dest`. With E22_MSG_BATCH (patch 28) the `message` rows were
written at the pass restart, well before. With E22_PAIR_PREWAIT=1 such calls load the message and compute its rstd
before the wait. Both stores stay after the wait: the output may reuse memory the predecessor still reads (the
allocator relies on stream order). Calls whose message comes from the immediately preceding launch (no batch) keep
the original order. Bit-identical. Suggested by Gemini Neon review round 4.
  python3 -I 32_pair_prewait.py      (inside the image, after 28_message_batch.py)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
EDITS = {
    "ops/loop.py": [
        (
            "    D: tl.constexpr,\n    BLOCK: tl.constexpr,\n):\n"
            "    if _E22_PDL2:\n"
            "        tl.extra.cuda.gdc_launch_dependents()\n"
            "        tl.extra.cuda.gdc_wait()\n"
            "    s = tl.program_id(0).to(tl.int64)\n"
            "    t = tl.program_id(1).to(tl.int64)\n"
            "    cols = tl.arange(0, BLOCK)\n"
            "    mask = cols < D\n"
            "    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)\n"
            "    message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)\n",
            "    D: tl.constexpr,\n    BLOCK: tl.constexpr,\n    MSG_READY: tl.constexpr = False,\n):\n"
            "    if _E22_PDL2:\n"
            "        tl.extra.cuda.gdc_launch_dependents()\n"
            "    s = tl.program_id(0).to(tl.int64)\n"
            "    t = tl.program_id(1).to(tl.int64)\n"
            "    cols = tl.arange(0, BLOCK)\n"
            "    mask = cols < D\n"
            "    if MSG_READY:  # E22: written before the predecessor; load it (and its rstd) before the wait\n"
            "        message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)\n"
            "        message_rstd = rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)\n"
            "    if _E22_PDL2:\n"
            "        tl.extra.cuda.gdc_wait()\n"
            "    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)\n"
            "    if not MSG_READY:\n"
            "        message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)\n",
        ),
        (
            "    dest_rstd = rsqrt(tl.div_rn(tl.sum(dest * dest), D) + eps)\n"
            "    message_rstd = rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)\n",
            "    dest_rstd = rsqrt(tl.div_rn(tl.sum(dest * dest), D) + eps)\n"
            "    if not MSG_READY:\n"
            "        message_rstd = rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)\n",
        ),
        (
            "def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:\n",
            "def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor, msg_ready: bool = False) -> torch.Tensor:\n",
        ),
        (
            "            BLOCK=triton.next_power_of_2(d),\n            num_warps=8,\n            launch_pdl=_E22_PDL2_PY,\n",
            "            BLOCK=triton.next_power_of_2(d),\n            MSG_READY=msg_ready,\n            num_warps=8,\n"
            "            launch_pdl=_E22_PDL2_PY,\n",
        ),
    ],
    "loop.py": [
        (
            "        pair = pair_rms_norm(dest, message)\n",
            "        pair = pair_rms_norm(dest, message, _E22_PAIR_PREWAIT and getattr(self, \"_e22_msg_ready\", False))\n",
        ),
        (
            "                messages = batched[j * n : (j + 1) * n]\n",
            "                messages = batched[j * n : (j + 1) * n]\n"
            "                layer._e22_msg_ready = True  # written at the pass restart\n",
        ),
        (
            "            else:\n"
            "                messages = attn_res(\n"
            "                    bank[:1],\n",
            "            else:\n"
            "                layer._e22_msg_ready = False\n"
            "                messages = attn_res(\n"
            "                    bank[:1],\n",
        ),
        (
            "from .ops.attn_res import attn_res\n",
            "from .ops.attn_res import attn_res\n\n"
            "_E22_PAIR_PREWAIT = __import__(\"os\").environ.get(\"E22_PAIR_PREWAIT\", \"0\")\n"
            "assert _E22_PAIR_PREWAIT in (\"0\", \"1\"), f\"E22_PAIR_PREWAIT must be 0 or 1, got {_E22_PAIR_PREWAIT!r}\"\n"
            "_E22_PAIR_PREWAIT = _E22_PAIR_PREWAIT == \"1\"\n",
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
    print(f"patched {path} (E22_PAIR_PREWAIT)")
