# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/attention.py, models/inkling2/speculator.py, models/inkling/nvidia/sconv_swa_attn.py, v1/worker/gpu/spec_decode/adaptive_verification.py (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 Track A: let vLLM's adaptive verification (confidence-sized DSpark verify) run on Inkling 2.

Four anchored edits, each must match exactly once (the build fails otherwise):
  1. models/inkling2/speculator.py: drop the `not self.enable_adaptive_verification` veto. The Inkling2
     Markov loop already samples through DSparkSpeculator._sample_logits, which feeds the online
     acceptance estimator (`_maybe_predict_acceptance`), so confidences need no new code.
  2. models/inkling/nvidia/sconv_swa_attn.py: declare that the short-conv builder's FULL decode graphs
     replay variable-length decode batches up to max_decode_query_len. Why it is safe: seq_idx and
     query_start are rebuilt on device from query_start_loc each replay (_seq_metadata_kernel), padded
     tokens carry slot_mapping -1 and are masked out of both the cache write and the taps, and varlen
     graphs are captured with max_num_reqs requests so the baked binary-search depth covers every replay.
  3. models/inkling2/nvidia/attention.py: the same declaration for Inkling2's attention builder. Decode
     batches run _rel_verify_kernel, which reads each request's q_start/q_len/seq_len on device
     (CuSeqlensQ, SeqLens); max_query_len is only an upper bound (asserted <= the verify tile) and the
     host plan (num_splits) only affects speed. Prefill requests (FA4, host-planned) are never trimmed.
  4. v1/worker/gpu/spec_decode/adaptive_verification.py: optional Ingine-style threshold budget. With
     E22_AV_THRESHOLD=t set, each request contributes its leading drafts whose survival (cumulative
     product of draft confidences) is >= t, but at least E22_AV_MIN (default 1); the batch budget is
     their sum instead of vLLM's cost-model argmax. Which slots get verified is still vLLM's on-device
     ranking, and rejection sampling is untouched, so the output distribution stays exact. Unset = vLLM.
Idea credit: confidence-allocated verify width, Ingine (Apache-2.0); the mechanism used is vLLM's own.
  python3 -I patch_adaptive.py      (inside the image)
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


patch("models/inkling2/speculator.py",
      "        assert self._draft_topk is None and not self.enable_adaptive_verification\n",
      "        assert self._draft_topk is None  # E22 Track A: adaptive verification allowed\n",
      "adaptive verification allowed")
patch("models/inkling/nvidia/sconv_swa_attn.py",
      "    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH\n",
      "    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH\n"
      "\n"
      "    @classmethod\n"
      "    def get_varlen_cudagraph_max_query_len(cls, vllm_config, kv_cache_spec):\n"
      "        # E22 Track A: device-driven seq metadata + slot -1 padding replay varlen decode.\n"
      "        from vllm.v1.attention.backend import max_decode_query_len\n"
      "\n"
      "        return max_decode_query_len(vllm_config)\n",
      "sconv varlen decode graphs")
patch("models/inkling2/nvidia/attention.py",
      "        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)\n",
      "        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)\n"
      "\n"
      "    @classmethod\n"
      "    def get_varlen_cudagraph_max_query_len(cls, vllm_config, kv_cache_spec):\n"
      "        # E22 Track A: decode attention reads per-request query lengths on device.\n"
      "        from vllm.v1.attention.backend import max_decode_query_len\n"
      "\n"
      "        return max_decode_query_len(vllm_config)\n",
      "Inkling2 attention varlen decode graphs")
patch("v1/worker/gpu/spec_decode/adaptive_verification.py",
      "        draft_budget = int(np.argmax(num_tokens_to_estimated_accepted_tokens / costs))\n",
      "        draft_budget = int(np.argmax(num_tokens_to_estimated_accepted_tokens / costs))\n"
      "        if _E22_THRESHOLD is not None:  # E22 Track A: Ingine-style threshold budget\n"
      "            above = (survival_probability >= _E22_THRESHOLD) & valid\n"
      "            per_req = np.maximum(above.sum(axis=1), np.minimum(_E22_MIN, scheduled_drafts))\n"
      "            draft_budget = min(int(per_req.sum()), max_draft_budget)\n",
      "threshold budget")
patch("v1/worker/gpu/spec_decode/adaptive_verification.py",
      "logger = init_logger(__name__)\n",
      "logger = init_logger(__name__)\n"
      "import os as _e22_os  # E22 Track A\n"
      "_E22_THRESHOLD = (float(_e22_os.environ[\"E22_AV_THRESHOLD\"])\n"
      "                  if _e22_os.environ.get(\"E22_AV_THRESHOLD\") else None)\n"
      "_E22_MIN = int(_e22_os.environ.get(\"E22_AV_MIN\", \"1\"))\n"
      "assert _E22_THRESHOLD is None or 0.0 <= _E22_THRESHOLD <= 1.0, _E22_THRESHOLD\n"
      "assert 0 <= _E22_MIN <= 7, _E22_MIN\n",
      "threshold env")
