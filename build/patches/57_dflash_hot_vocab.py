# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM model_executor/models/qwen3_dflash2.py and v1/worker/gpu/spec_decode/dflash2/speculator.py
# (after patches 54 and 55).
"""E22 DFlash 2 candidates from a hot vocabulary (E22_DFLASH_HOT=<ranked token file>, E22_DFLASH_HOT_K).

The drafter's candidate head projects every draft position onto the target's full 201k-row head (the FP8 copy
after patch 54: ~0.46 GB read, ~280 us per step) to take each position's top 16 tokens. With E22_DFLASH_HOT set to
a JSON file {"ranked": [token ids, most frequent first]} (e.g. counted from the target's own completions), the
candidates come from the first E22_DFLASH_HOT_K (default 32768) of them instead (padded with the lowest unlisted
ids): those rows of the target head, quantized once at load with the same per-row E4M3 scale as the full head
(so their logits are the full head's), then top 16 and the global ids. A token outside the hot rows is never
drafted, so its position is rejected and the target's own sample is kept: only acceptance can change, never the
output distribution. The scale and soft cap apply to the 16 values as before.
  python3 -I 57_dflash_hot_vocab.py      (inside the image, after 54 and 55)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent
HELPERS = '''

def e22_dflash_hot(model: nn.Module, path: str, k: int) -> int:
    """E22_DFLASH_HOT (patch 57): build the hot-vocabulary candidate head; returns its rows."""
    import json

    proc = model.candidate_logits_processor
    vocab = proc.org_vocab_size
    weight = model.lm_head.weight
    assert weight.dtype == torch.bfloat16 and weight.stride(1) == 1, "the hot head needs the bf16 head at load"
    with open(path) as f:
        ranked = [int(i) for i in json.load(f)["ranked"] if 0 <= int(i) < vocab]
    assert model.model.candidate_selector.top_k <= k <= vocab and proc.scale > 0
    hot = list(dict.fromkeys(ranked))[:k]
    if len(hot) < k:
        seen = set(hot)
        hot += [i for i in range(vocab) if i not in seen][: k - len(hot)]
    from vllm.models.inkling2.nvidia.ops import gemv

    assert gemv._E22_FP8_FULL, "E22_DFLASH_HOT needs E22_DENSE_FP8=2 (FP8-only weights)"
    assert getattr(model.lm_head, "tp_size", 1) == 1 and getattr(model.lm_head, "bias", None) is None
    ids = torch.tensor(hot, dtype=torch.int64, device=weight.device)
    rows = torch.nn.Parameter(weight.data.index_select(0, ids), requires_grad=False)
    _e22_fp8_only(rows)  # FP8 only: per-row E4M3, as the full head
    object.__setattr__(model, "_e22_hot", (rows, ids))
    return len(hot)


def e22_hot_candidates(model, hidden_states):
    """compute_candidates over the hot rows: top-k of their logits, as LogitsProcessor.get_top_k_tokens."""
    from vllm.model_executor.layers.logits_processor import _topk
    from vllm.models.inkling2.nvidia.ops.gemv import e22_fp8_linear

    rows, ids = model._e22_hot
    proc = model.candidate_logits_processor
    logits = e22_fp8_linear(hidden_states, rows, out_dtype=torch.bfloat16)
    values, idx = _topk(logits, model.model.candidate_selector.top_k)
    values = values.float()
    if proc.scale != 1.0:
        values = values * proc.scale
    if proc.soft_cap is not None:
        values = torch.tanh(values / proc.soft_cap) * proc.soft_cap
    return ids[idx.to(torch.int64)], values

'''
EDITS = {
    "model_executor/models/qwen3_dflash2.py": [
        ("\n_E22_DFLASH_LINEAR_BASE = None\n", HELPERS + "\n_E22_DFLASH_LINEAR_BASE = None\n"),
        (
            "        return self.candidate_logits_processor.get_top_k_tokens(\n",
            "        if getattr(self, \"_e22_hot\", None) is not None:  # E22_DFLASH_HOT (patch 57)\n"
            "            return e22_hot_candidates(self, hidden_states)\n"
            "        return self.candidate_logits_processor.get_top_k_tokens(\n",
        ),
    ],
    "v1/worker/gpu/spec_decode/dflash2/speculator.py": [
        (
            "        import os as _e22_os  # E22 patch 54\n",
            "        import os as _e22_os  # E22 patch 54\n"
            "        if _e22_os.environ.get(\"E22_DFLASH_HOT\"):  # E22 patch 57: before the head may become FP8 only\n"
            "            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_hot\n"
            "            from vllm.logger import init_logger\n"
            "            init_logger(__name__).warning(\"E22_DFLASH_HOT: %d-token candidate head\", e22_dflash_hot(\n"
            "                model, _e22_os.environ[\"E22_DFLASH_HOT\"], int(_e22_os.environ.get(\"E22_DFLASH_HOT_K\", \"32768\"))))\n",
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
    print(f"patched {path} (E22_DFLASH_HOT)")
