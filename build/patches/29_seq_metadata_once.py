# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling/nvidia/sconv_swa_attn.py (Apache-2.0, Copyright the vLLM project).
"""E22 short-conv sequence metadata once per step (E22_SEQ_MD_ONCE=1).

Every conv-state layer has its own KV-cache group and so its own `InklingSconvMetadataBuilder`. Each one's
`build` launches `_seq_metadata_kernel` to fill its private seq_idx / query_start buffers from the step's
`query_start_loc`: 48 launches per decode step (0.8 us each on the GPU, plus a Triton launch on the CPU), all
writing the same values. With E22_SEQ_MD_ONCE=1 the builders on a device share one pair of buffers (allocated
at init, before graph capture). The first-constructed builder launches on every build; the others, built after
it in the same step, skip the launch when the step's `query_start_loc` tensor and request/token counts match the
leader's. They cannot compare contents: the device fills `query_start_loc` (varlen decode replay), so equal CPU
values do not imply equal GPU values across steps. A follower that needs other data raises: it would overwrite what earlier builds of the
step, and their captured graphs, read. Not seen at 1, 2 or 4 streams with prefills (debug mode). The consumers only read the buffers. E22_SEQ_MD_ONCE=2 also recomputes every skipped launch into
private buffers and asserts equality (debug; it syncs). Suggested by Gemini Neon review round 3.
  python3 -I 29_seq_metadata_once.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling/nvidia/sconv_swa_attn.py"
EDITS = [
    (
        "        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens\n"
        "        self.seq_idx_buffer = torch.empty(\n"
        "            max_num_tokens, dtype=torch.int32, device=device\n"
        "        )\n"
        "        self.query_start_buffer = torch.empty(\n"
        "            max_num_tokens, dtype=torch.int32, device=device\n"
        "        )\n",
        "        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens\n"
        "        if _E22_SEQ_MD_ONCE:  # one pair of buffers per device, shared by every conv-state builder\n"
        "            skey = (id(vllm_config), str(device), max_num_tokens)  # per engine instance\n"
        "            shared = _E22_SEQ_MD_SHARED.get(skey)\n"
        "            if shared is None:\n"
        "                shared = _E22_SEQ_MD_SHARED[skey] = {\n"
        "                    \"bufs\": (\n"
        "                        torch.empty(max_num_tokens, dtype=torch.int32, device=device),\n"
        "                        torch.empty(max_num_tokens, dtype=torch.int32, device=device),\n"
        "                    ),\n"
        "                    \"key\": None,\n"
        "                    \"leader\": self,  # the first builder: it launches on every build\n"
        "                }\n"
        "            self._e22_shared = shared\n"
        "            self.seq_idx_buffer, self.query_start_buffer = shared[\"bufs\"]\n"
        "        else:\n"
        "            self._e22_shared = None\n"
        "            self.seq_idx_buffer = torch.empty(\n"
        "                max_num_tokens, dtype=torch.int32, device=device\n"
        "            )\n"
        "            self.query_start_buffer = torch.empty(\n"
        "                max_num_tokens, dtype=torch.int32, device=device\n"
        "            )\n",
    ),
    (
        "        sconv_seq_metadata(\n"
        "            common_attn_metadata.query_start_loc,\n"
        "            num_reqs,\n"
        "            num_actual_tokens,\n"
        "            self.seq_idx_buffer,\n"
        "            self.query_start_buffer,\n"
        "            num_padded_tokens,\n"
        "        )\n",
        "        shared = self._e22_shared\n"
        "        key = leader = None\n"
        "        if shared is not None:\n"
        "            key = (common_attn_metadata.query_start_loc.data_ptr(), num_reqs, num_actual_tokens, num_padded_tokens)\n"
        "            leader = shared[\"leader\"] is self\n"
        "        if shared is None or leader or key != shared[\"key\"]:\n"
        "            if shared is not None and not leader:\n"
        "                # A follower needing other data would overwrite what earlier builds of this step (and their\n"
        "                # captured graphs) read: the invariant is broken, so fail instead of decoding with wrong taps.\n"
        "                raise RuntimeError(f\"E22_SEQ_MD_ONCE: follower metadata {key} != leader {shared['key']}; \"\n"
        "                                   \"run with E22_SEQ_MD_ONCE=0\")\n"
        "            sconv_seq_metadata(\n"
        "                common_attn_metadata.query_start_loc,\n"
        "                num_reqs,\n"
        "                num_actual_tokens,\n"
        "                self.seq_idx_buffer,\n"
        "                self.query_start_buffer,\n"
        "                num_padded_tokens,\n"
        "            )\n"
        "            if shared is not None:\n"
        "                shared[\"key\"] = key if leader else None\n"
        "        elif _E22_SEQ_MD_CHECK:  # debug: recompute into private buffers and compare\n"
        "            ref = (torch.empty_like(self.seq_idx_buffer), torch.empty_like(self.query_start_buffer))\n"
        "            sconv_seq_metadata(common_attn_metadata.query_start_loc, num_reqs, num_actual_tokens,\n"
        "                               ref[0], ref[1], num_padded_tokens)\n"
        "            n = num_padded_tokens\n"
        "            assert torch.equal(ref[0][:n], self.seq_idx_buffer[:n]) and torch.equal(\n"
        "                ref[1][:n], self.query_start_buffer[:n]), (\"E22_SEQ_MD_ONCE stale\", key)\n"
        "            shared[\"checks\"] = shared.get(\"checks\", 0) + 1\n",
    ),
    (
        "from .ops.sconv import sconv_seq_metadata\n",
        "from .ops.sconv import sconv_seq_metadata\n\n"
        "_E22_SEQ_MD_ONCE = __import__(\"os\").environ.get(\"E22_SEQ_MD_ONCE\", \"0\")\n"
        "assert _E22_SEQ_MD_ONCE in (\"0\", \"1\", \"2\"), f\"E22_SEQ_MD_ONCE must be 0, 1 or 2, got {_E22_SEQ_MD_ONCE!r}\"\n"
        "_E22_SEQ_MD_CHECK = _E22_SEQ_MD_ONCE == \"2\"  # debug: verify every skipped launch (syncs)\n"
        "_E22_SEQ_MD_ONCE = _E22_SEQ_MD_ONCE != \"0\"\n"
        "_E22_SEQ_MD_SHARED: dict = {}\n",
    ),
]
text = PATH.read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"sconv_swa_attn.py: anchor not found exactly once: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_SEQ_MD_ONCE)")
