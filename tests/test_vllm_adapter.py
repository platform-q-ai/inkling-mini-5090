"""The vLLM adapter against the installed vLLM (container only).

Set THINK_NUDGE_TEST_MODEL=/model to also resolve the markers with the real
Inkling tokenizer.
"""

import os
import types

import numpy as np
import pytest
import torch

vllm = pytest.importorskip("vllm")

from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor  # noqa: E402
from vllm.v1.worker.gpu.sample.logits_processor import loader  # noqa: E402

from think_nudge.adapters import vllm_processor  # noqa: E402
from think_nudge.adapters.vllm_processor import ThinkNudge, resolve_token_ids  # noqa: E402
from think_nudge.domain.policy import PolicyError, load_server_config  # noqa: E402

FQCN = "think_nudge.adapters.vllm_processor:ThinkNudge"
CT, EM, MM, TXT = 200008, 200010, 200001, 200004
VOCAB = 200100


class FakeTokenizer:
    VOCAB = {"<|content_thinking|>": [CT], "<|end_message|>": [EM], "<|end_message|><|message_model|>": [EM, MM]}

    def encode(self, text, add_special_tokens=False):
        return list(self.VOCAB[text])

    def batch_decode(self, seqs):
        return [
            {13: "\n\n", 14: ".", 15: ":  ", 16: ".\n"}.get(s[0], "x") for s in seqs]

    def __len__(self):
        return VOCAB


def test_vllm_loads_it_by_fqcn():
    classes = loader._load_v2_logitsprocs_by_fqcns([FQCN])
    assert classes == [ThinkNudge] and issubclass(ThinkNudge, LogitsProcessor)


def test_frontend_validator_refuses_bad_args():
    validate = loader.build_custom_logits_processors_params_validator([FQCN])
    validate(SamplingParams(extra_args={"think_cap": 100}))
    validate(SamplingParams())
    with pytest.raises(Exception, match="think_cap"):
        validate(SamplingParams(extra_args={"think_cap": "lots"}))


@pytest.mark.skipif(not os.environ.get("THINK_NUDGE_TEST_MODEL"), reason="needs the model's tokenizer")
def test_markers_from_the_inkling_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["THINK_NUDGE_TEST_MODEL"])
    ids = resolve_token_ids(tok, load_server_config({}))
    assert (ids.think_start, ids.think_end, ids.close) == (CT, EM, (EM, MM))


def test_multi_token_marker_is_refused():
    class Split(FakeTokenizer):
        VOCAB = {**FakeTokenizer.VOCAB, "<|content_thinking|>": [1, 2]}

    with pytest.raises(PolicyError):
        resolve_token_ids(Split(), load_server_config({}))


@pytest.fixture
def processor(monkeypatch):
    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda model_config: FakeTokenizer())
    n, max_len = 4, 64
    req_states = types.SimpleNamespace(
        device=torch.device("cpu"),
        max_num_reqs=n,
        vocab_size=VOCAB,
        all_token_ids=types.SimpleNamespace(gpu=torch.zeros((n, max_len), dtype=torch.int32)),
        prompt_len=types.SimpleNamespace(gpu=torch.zeros(n, dtype=torch.int32)),
        prefill_len=types.SimpleNamespace(gpu=torch.zeros(n, dtype=torch.int32)),
        total_len=types.SimpleNamespace(gpu=torch.zeros(n, dtype=torch.int32)),
    )
    vllm_processor.server_config.cache_clear()
    proc = ThinkNudge(types.SimpleNamespace(model_config=None), req_states)
    return proc, req_states


def ctx_for(slots, local, inputs, pos):
    return LogitsContext(
        expanded_idx_mapping=torch.tensor([s for s in slots], dtype=torch.int32),
        idx_mapping=torch.tensor(sorted(set(slots), key=slots.index), dtype=torch.int32),
        idx_mapping_np=np.array(sorted(set(slots), key=slots.index), dtype=np.int32),
        expanded_local_pos=torch.tensor(local, dtype=torch.int32),
        input_ids=torch.tensor(inputs, dtype=torch.int32),
        pos=torch.tensor(pos, dtype=torch.int64),
        seq_lens_upper_bound_np=np.zeros(len(set(slots)), dtype=np.int32),
    )


def test_processor_forces_at_cap_through_the_vllm_interface(processor):
    proc, rs = processor
    seq = [5, EM, MM, CT] + [7] * 3
    rs.all_token_ids.gpu[0, : len(seq)] = torch.tensor(seq, dtype=torch.int32)
    rs.prompt_len.gpu[0] = 2
    rs.total_len.gpu[0] = len(seq)
    assert proc.add_request(0, SamplingParams(extra_args={"think_cap": 5, "think_end_boost": "off"}))
    assert not proc.add_request(1, SamplingParams(extra_args={"think_nudge": "off"}))
    proc.apply_staged_writes()
    # slot 0: row 0 (last committed) + 2 drafts (7, 7) -> rows see 3, 4, 5 thinking tokens
    t = len(seq)
    ctx = ctx_for([0, 0, 0, 1], [0, 1, 2, 0], [7, 7, 7, 9], [t - 1, t, t + 1, 0])
    logits = torch.zeros((4, VOCAB))
    out = proc.apply(logits, ctx)
    assert torch.all(out[0] == 0) and torch.all(out[1] == 0)
    assert out[2, EM] == 0 and torch.isinf(out[2]).sum() == VOCAB - 1, "the third row is at the cap"
    assert torch.all(out[3] == 0), "the disabled request is untouched"


def test_row_kinds_from_the_tokenizer():
    from think_nudge.adapters.vllm_processor import token_row_kinds

    assert token_row_kinds(FakeTokenizer(), VOCAB) == {13: 1, 14: 2, 15: 2, 16: 1}


@pytest.mark.skipif(not os.environ.get("THINK_NUDGE_TEST_MODEL"), reason="needs the model's tokenizer")
def test_inkling_newline_tokens():
    from transformers import AutoTokenizer

    from think_nudge.adapters.vllm_processor import token_row_kinds

    tok = AutoTokenizer.from_pretrained(os.environ["THINK_NUDGE_TEST_MODEL"])
    kinds = token_row_kinds(tok, len(tok))
    nl = sorted(i for i, k in kinds.items() if k & 1)
    ends = [i for i, k in kinds.items() if k & 2]
    assert tok.encode("x.", add_special_tokens=False)[-1] in ends
    assert tok.encode("\n\n", add_special_tokens=False)[-1] in nl
    assert all(tok.decode([i]).endswith("\n") for i in nl[:50])
    assert 10 < len(nl) < 5000  # Inkling: 42, newlines are their own tokens
