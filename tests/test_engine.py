"""The engine in a simulated V2 runner, on the reference backend."""

import pytest
import torch

from sim import (
    CONTENT_TEXT,
    IDS,
    NEWLINE,
    PERIOD,
    ROW_KINDS,
    MESSAGE_MODEL,
    TEXT,
    THINK_END,
    THINK_START,
    FakeRunner,
    model_drafter,
    random_drafter,
    thinking_forever,
)
from think_nudge.adapters.torch_ref_backend import TorchRefBackend
from think_nudge.application.engine import NudgeEngine
from think_nudge.domain.policy import NudgeParams
from think_nudge.domain.state_machine import replay

PROMPT = [2, 3, THINK_END]
CAP = NudgeParams(start=1000, per1k=0, max=0, cap=12)
OFF = NudgeParams(enabled=False)


def make(backend=None, n=8, model=thinking_forever):
    engine = NudgeEngine(n, torch.device("cpu"), IDS, backend or TorchRefBackend(), row_kinds=ROW_KINDS, vocab_size=64)
    return FakeRunner(engine, max_num_reqs=n, model=model)


def run(runner, steps, drafts=0):
    for _ in range(steps):
        runner.step(num_drafts=drafts)


def thinking_tokens(prompt, output, params):
    return replay(prompt, output, params, IDS).total


class TestHardCap:
    def test_forces_close_then_answer_follows(self):
        r = make()
        req = r.add(0, PROMPT, CAP)
        run(r, 30)
        out = req.output
        assert out[:2] == [MESSAGE_MODEL, THINK_START]
        end = out.index(THINK_END)
        assert end - 2 == 12, "exactly cap thinking tokens"
        assert out[end + 1] == MESSAGE_MODEL
        assert out[end + 2] == CONTENT_TEXT, "the reopen is banned, so the model answers"
        assert THINK_START not in out[end:]

    @pytest.mark.parametrize("drafts", [1, 3, 7])
    def test_spec_decode_with_a_nudge_blind_drafter_is_exact(self, drafts):
        r = make()
        req = r.add(0, PROMPT, CAP, drafter=model_drafter(thinking_forever))
        run(r, 40, drafts=drafts)
        out = req.output
        end = out.index(THINK_END)
        assert end - 2 == 12
        assert out[end + 1 : end + 3] == [MESSAGE_MODEL, CONTENT_TEXT]

    @pytest.mark.parametrize("seed", range(5))
    def test_spec_decode_with_random_drafts_matches_no_spec(self, seed):
        pool = [TEXT, THINK_END, MESSAGE_MODEL, THINK_START, CONTENT_TEXT]
        plain = make()
        a = plain.add(0, PROMPT, CAP)
        run(plain, 40)
        spec = make()
        b = spec.add(0, PROMPT, CAP, drafter=random_drafter(seed, pool))
        while len(b.output) < len(a.output):
            spec.step(num_drafts=7)
        assert b.output[: len(a.output)] == a.output


class TestSoftBoost:
    def test_boost_ends_thinking_before_any_cap(self):
        params = NudgeParams(start=5, per1k=1000, max=10, cap=0)
        r = make()
        req = r.add(0, PROMPT, params)
        run(r, 30)
        end = req.output.index(THINK_END)
        # raw gap TEXT - THINK_END is 6 logits; the boost passes it after 6 more tokens
        assert 5 < end - 2 < 15

    def test_boost_off_keeps_thinking(self):
        r = make()
        req = r.add(0, PROMPT, NudgeParams(per1k=0, cap=0))
        run(r, 30)
        assert THINK_END not in req.output


class TestBatches:
    def test_requests_are_independent_and_order_free(self):
        r = make()
        a = r.add(3, PROMPT, NudgeParams(start=1000, per1k=0, cap=5))
        b = r.add(1, PROMPT, NudgeParams(start=1000, per1k=0, cap=9))
        c = r.add(6, PROMPT, OFF)
        for i in range(25):
            order = [3, 1, 6] if i % 2 else [6, 3, 1]
            r.step(order=order)
        assert a.output.index(THINK_END) - 2 == 5
        assert b.output.index(THINK_END) - 2 == 9
        assert THINK_END not in c.output, "a disabled request is never touched"

    def test_mixed_draft_lengths_in_one_batch(self):
        r = make()
        a = r.add(0, PROMPT, NudgeParams(start=1000, per1k=0, cap=7), drafter=model_drafter(thinking_forever))
        b = r.add(1, PROMPT, NudgeParams(start=1000, per1k=0, cap=11))
        run(r, 30, drafts=3)
        assert a.output.index(THINK_END) - 2 == 7
        assert b.output.index(THINK_END) - 2 == 11

    def test_a_request_not_scheduled_for_a_while_catches_up(self):
        r = make()
        a = r.add(0, PROMPT, CAP)
        r.step()
        # simulate steps where vLLM did not schedule slot 0 but tokens were committed
        assert a.output == [MESSAGE_MODEL]
        r._commit(a, [THINK_START] + [TEXT] * 5)
        run(r, 20)
        assert thinking_tokens(PROMPT, a.output, CAP) == 12


class TestLifecycle:
    def test_slot_reuse_starts_clean(self):
        r = make()
        a = r.add(2, PROMPT, CAP)
        run(r, 30)
        assert THINK_END in a.output
        r.finish(2)
        b = r.add(2, PROMPT, NudgeParams(start=1000, per1k=0, cap=4))
        run(r, 20)
        assert b.output.index(THINK_END) - 2 == 4

    def test_slot_reuse_by_a_disabled_request(self):
        r = make()
        r.add(2, PROMPT, CAP)
        run(r, 30)
        r.finish(2)
        b = r.add(2, PROMPT, OFF)
        run(r, 20)
        assert THINK_END not in b.output

    def test_preemption_resume_counts_the_output_already_made(self):
        r = make()
        a = r.add(0, PROMPT, CAP)
        run(r, 8)  # 2 header tokens + 6 thinking
        partial = list(a.output)
        r.finish(0)
        resumed = r.add(0, PROMPT, CAP, output=partial)  # vLLM re-adds with prefill = prompt + output
        run(r, 20)
        out = resumed.output
        assert out[: len(partial)] == partial
        assert out.index(THINK_END) - 2 == 12

    def test_prompt_left_open_counts_against_the_cap(self):
        prompt = [2, THINK_END, MESSAGE_MODEL, THINK_START] + [TEXT] * 8
        r = make()
        req = r.add(0, prompt, CAP)
        run(r, 10)
        assert req.output.index(THINK_END) == 4  # 8 in the prompt + 4 more

    def test_resume_after_a_forced_close_keeps_banning_reopen(self):
        r = make()
        a = r.add(0, PROMPT, CAP)
        run(r, 16)
        partial = list(a.output)
        assert THINK_END in partial
        r.finish(0)
        resumed = r.add(0, PROMPT, CAP, output=partial)
        run(r, 10)
        assert THINK_START not in resumed.output[partial.index(THINK_END):]


class TestFastPath:
    def test_batch_without_nudged_requests_is_returned_as_is(self):
        r = make()
        r.add(0, PROMPT, OFF)
        before = thinking_forever(PROMPT)
        out = r.step()
        assert torch.equal(out[0], before)


def lines_model(seq, end=NEWLINE):
    """Thinks in 'lines': TEXT x3 then `end`, and wants to go on."""
    lg = thinking_forever(seq)
    if seq and seq[-1] not in (THINK_END, MESSAGE_MODEL):
        run = 0
        for t in reversed(seq):
            if t != TEXT:
                break
            run += 1
        if run >= 3:
            lg[end] = 6.0
    return lg


class TestBaseAndNewlineGate:
    def test_base_closes_once_start_is_passed(self):
        # gap TEXT - THINK_END is 6: base 7 closes on the first row past start
        r = make()
        req = r.add(0, PROMPT, NudgeParams(start=10, per1k=0.001, max=7, base=7, cap=0))
        run(r, 20)
        assert req.output.index(THINK_END) - 2 == 11

    def test_newline_gate_closes_only_after_a_newline(self):
        r = make(model=lines_model)
        req = r.add(0, PROMPT, NudgeParams(start=5, per1k=0.001, max=8, base=8, cap=0, at="newline"))
        run(r, 30)
        end = req.output.index(THINK_END)
        assert end > 2 + 5 and req.output[end - 1] == NEWLINE

    def test_pause_gate_closes_after_a_sentence_end(self):
        r = make(model=lambda s: lines_model(s, end=PERIOD))
        req = r.add(0, PROMPT, NudgeParams(start=5, per1k=0.001, max=8, base=8, cap=0, at="pause"))
        run(r, 30)
        end = req.output.index(THINK_END)
        assert end > 2 + 5 and req.output[end - 1] == PERIOD

    def test_newline_gate_ignores_sentence_ends(self):
        r = make(model=lambda s: lines_model(s, end=PERIOD))
        req = r.add(0, PROMPT, NudgeParams(start=5, per1k=0.001, max=8, base=8, cap=0, at="newline"))
        run(r, 30)
        assert THINK_END not in req.output

    def test_without_the_gate_it_closes_mid_line(self):
        r = make(model=lines_model)
        req = r.add(0, PROMPT, NudgeParams(start=5, per1k=0.001, max=8, base=8, cap=0))
        run(r, 30)
        end = req.output.index(THINK_END)
        assert req.output[end - 1] == TEXT

    def test_newline_gate_under_spec_decode(self):
        from sim import model_drafter

        r = make(model=lines_model)
        req = r.add(0, PROMPT, NudgeParams(start=5, per1k=0.001, max=8, base=8, cap=0, at="pause"),
                    drafter=model_drafter(lines_model))
        run(r, 30, drafts=5)
        end = req.output.index(THINK_END)
        assert req.output[end - 1] == NEWLINE
