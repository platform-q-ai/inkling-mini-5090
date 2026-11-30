# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM v1/worker/gpu/spec_decode/adaptive_verification.py (Apache-2.0, Copyright the vLLM project).
"""E22 adaptive verification: the verify batch's logit and query offsets in one kernel (E22_AV_LOCS=1).

After the draft budget is assigned, `reallocate_drafts` writes `_cu_num_logits` = [0, cumsum(capacities + bonus)]
and `query_start_loc` = [0, cumsum(capacities + non-draft tokens), num_tokens...] with nine small PyTorch launches
(two zero_, two adds, two CUB cumsums of two launches each, one fill_) and a host-to-device copy of the per-request
non-draft token counts, every decode step. With E22_AV_LOCS=1 one single-program Triton kernel computes both prefix
sums in int32 and writes the same values; for one request the non-draft count is a kernel argument (no copy).
Integer arithmetic, same values: bit-identical. Suggested by Gemini Neon review round 7.
  python3 -I 46_av_locs.py      (inside the image, after 02_adaptive_verification.py)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "v1/worker/gpu/spec_decode/adaptive_verification.py"
KERNEL = '''

_E22_AV_LOCS = _e22_os.environ.get("E22_AV_LOCS", "0") == "1"  # patch 46


@triton.jit(do_not_specialize=["num_reqs", "non_draft0", "num_tokens", "qsl_len"])
def _e22_av_locs_kernel(
    Cap, NonDraft, CuLogits, Qsl, num_reqs, non_draft0, bonus, num_tokens, qsl_len,
    ND_SCALAR: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_Q: tl.constexpr,
):
    # E22_AV_LOCS: _cu_num_logits = [0, cumsum(cap + bonus)]; query_start_loc = [0, cumsum(cap + non-draft),
    # num_tokens, ...] (int32, as the PyTorch ops computed them).
    r = tl.arange(0, BLOCK_R)
    rm = r < num_reqs
    cap = tl.load(Cap + r, rm, other=0)
    if ND_SCALAR:
        nd = tl.where(r == 0, non_draft0, 0)
    else:
        nd = tl.load(NonDraft + r, rm, other=0)
    cl = tl.cumsum(tl.where(rm, cap + bonus, 0), axis=0)
    qs = tl.cumsum(tl.where(rm, cap + nd, 0), axis=0)
    tl.store(CuLogits, 0)
    tl.store(CuLogits + 1 + r, cl.to(CuLogits.dtype.element_ty), rm)
    q = tl.arange(0, BLOCK_Q)
    tl.store(Qsl + q, tl.where(q == 0, 0, num_tokens).to(Qsl.dtype.element_ty), (q == 0) | ((q > num_reqs) & (q < qsl_len)))
    tl.store(Qsl + 1 + r, qs.to(Qsl.dtype.element_ty), rm)
'''
EDITS = [
    ("import os as _e22_os  # E22 Track A\n", None),  # presence check only (patch 02)
    (
        "\n\n@triton.jit(do_not_specialize=[\"num_reqs\", \"draft_budget\"])\ndef _assign_draft_token_budget_kernel(",
        KERNEL + "\n\n@triton.jit(do_not_specialize=[\"num_reqs\", \"draft_budget\"])\ndef _assign_draft_token_budget_kernel(",
    ),
    (
        "        num_non_draft_tokens_gpu = self._num_non_draft_tokens[:num_reqs]\n"
        "        async_tensor_h2d(num_non_draft_tokens, out=num_non_draft_tokens_gpu)\n"
        "        self._cu_num_logits[:1].zero_()\n"
        "        torch.cumsum(\n"
        "            capacities + self.num_bonus_tokens,\n"
        "            dim=0,\n"
        "            out=self._cu_num_logits[1 : num_reqs + 1],\n"
        "        )\n"
        "        self.query_start_loc[:1].zero_()\n"
        "        torch.cumsum(\n"
        "            capacities + num_non_draft_tokens_gpu,\n"
        "            dim=0,\n"
        "            out=self.query_start_loc[1 : num_reqs + 1],\n"
        "        )\n"
        "        self.query_start_loc[num_reqs + 1 :].fill_(num_tokens)\n",
        "        num_non_draft_tokens_gpu = self._num_non_draft_tokens[:num_reqs]\n"
        "        qsl_len = self.query_start_loc.shape[0]\n"
        "        if _E22_AV_LOCS and 0 < num_reqs <= 1024 and qsl_len <= 4096:\n"
        "            if num_reqs > 1:\n"
        "                async_tensor_h2d(num_non_draft_tokens, out=num_non_draft_tokens_gpu)\n"
        "            _e22_av_locs_kernel[(1,)](\n"
        "                capacities, num_non_draft_tokens_gpu, self._cu_num_logits, self.query_start_loc,\n"
        "                num_reqs, int(num_non_draft_tokens[0]), self.num_bonus_tokens, num_tokens, qsl_len,\n"
        "                ND_SCALAR=num_reqs == 1, BLOCK_R=triton.next_power_of_2(num_reqs),\n"
        "                BLOCK_Q=triton.next_power_of_2(qsl_len), num_warps=1,\n"
        "            )\n"
        "        else:\n"
        "            async_tensor_h2d(num_non_draft_tokens, out=num_non_draft_tokens_gpu)\n"
        "            self._cu_num_logits[:1].zero_()\n"
        "            torch.cumsum(\n"
        "                capacities + self.num_bonus_tokens,\n"
        "                dim=0,\n"
        "                out=self._cu_num_logits[1 : num_reqs + 1],\n"
        "            )\n"
        "            self.query_start_loc[:1].zero_()\n"
        "            torch.cumsum(\n"
        "                capacities + num_non_draft_tokens_gpu,\n"
        "                dim=0,\n"
        "                out=self.query_start_loc[1 : num_reqs + 1],\n"
        "            )\n"
        "            self.query_start_loc[num_reqs + 1 :].fill_(num_tokens)\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once: {old[:70]!r}")
    if new is not None:
        text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_AV_LOCS)")
