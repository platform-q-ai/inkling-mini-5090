import pytest

from think_nudge.domain.policy import NudgeParams, TokenIds
from think_nudge.domain.state_machine import Action, SlotState, decide, init_from_prompt, replay, step

CT, EM, MM, TXT = 8, 10, 1, 4
IDS = TokenIds(think_start=CT, think_end=EM, close=(EM, MM))
P = NudgeParams(start=5, per1k=1000.0, max=3.0, cap=10)
W = 50  # an ordinary token
PROMPT = [2, 3, EM]  # ends between messages, like Inkling's template


def think(n):
    return [MM, CT] + [W] * n


class TestCounting:
    def test_prompt_without_open_block_starts_closed(self):
        assert init_from_prompt(PROMPT, IDS) == SlotState()

    def test_counts_tokens_inside_a_block_only(self):
        s = replay(PROMPT, think(4), P, IDS)
        assert (s.open, s.total) == (True, 4)

    def test_markers_and_headers_are_not_counted(self):
        s = replay(PROMPT, think(3) + [EM, MM, TXT, W, W], P, IDS)
        assert (s.open, s.total) == (False, 3)

    def test_total_spans_several_segments(self):
        s = replay(PROMPT, think(3) + [EM] + think(2), P, IDS)
        assert (s.open, s.total) == (True, 5)

    def test_closed_blocks_in_the_prompt_do_not_count(self):
        prompt = [MM, CT, W, W, W, EM, 2, EM]
        assert init_from_prompt(prompt, IDS) == SlotState()

    def test_a_block_the_prompt_leaves_open_counts(self):
        prompt = [2, EM, MM, CT, W, W, W]
        assert init_from_prompt(prompt, IDS) == SlotState(open=True, total=3)
        assert replay(prompt, [W, W], P, IDS).total == 5

    def test_think_start_inside_an_open_block_keeps_counting(self):
        s = replay(PROMPT, think(2) + [CT, W], P, IDS)
        assert (s.open, s.total) == (True, 3)


class TestDecisions:
    def test_nothing_outside_thinking(self):
        assert decide(SlotState(), P, IDS).action is Action.NONE

    def test_nothing_before_start(self):
        assert decide(SlotState(open=True, total=5), P, IDS).action is Action.NONE

    def test_boost_ramps_then_saturates(self):
        d = decide(SlotState(open=True, total=6), P, IDS)
        assert (d.action, d.token, d.boost) == (Action.BOOST, EM, pytest.approx(1.0))
        assert decide(SlotState(open=True, total=9), P, IDS).boost == pytest.approx(3.0)

    def test_force_end_at_cap(self):
        d = decide(SlotState(open=True, total=10), P, IDS)
        assert (d.action, d.token) == (Action.FORCE, EM)

    def test_forced_close_continues_with_message_model(self):
        s = replay(PROMPT, think(10), P, IDS)
        assert decide(s, P, IDS).token == EM
        step(s, EM, P, IDS)
        assert (s.open, s.prog) == (False, 1)
        d = decide(s, P, IDS)
        assert (d.action, d.token) == (Action.FORCE, MM)
        step(s, MM, P, IDS)
        assert s.prog == 0
        d = decide(s, P, IDS)
        assert (d.action, d.token) == (Action.BAN_REOPEN, CT)

    def test_after_the_cap_the_answer_and_tool_call_are_free(self):
        s = replay(PROMPT, think(10) + [EM, MM], P, IDS)
        for tok in [TXT, W, W, EM]:
            assert decide(s, P, IDS).action is Action.BAN_REOPEN
            step(s, tok, P, IDS)
        assert s.prog == 0  # a text block's end is not a forced close

    def test_a_natural_close_before_the_cap_forces_nothing(self):
        s = replay(PROMPT, think(7) + [EM], P, IDS)
        assert (s.prog, decide(s, P, IDS).action) == (0, Action.NONE)

    def test_cap_counts_across_segments(self):
        s = replay(PROMPT, think(6) + [EM] + think(4), P, IDS)
        assert decide(s, P, IDS).action is Action.FORCE

    def test_single_token_close_has_no_follow_up(self):
        ids = TokenIds(think_start=CT, think_end=EM, close=(EM,))
        s = replay(PROMPT, think(10) + [EM], P, ids)
        assert (s.prog, decide(s, P, ids).action) == (0, Action.BAN_REOPEN)

    def test_three_token_close(self):
        ids = TokenIds(think_start=CT, think_end=EM, close=(EM, MM, TXT))
        s = replay(PROMPT, think(10) + [EM, MM], P, ids)
        assert (decide(s, P, ids).action, decide(s, P, ids).token) == (Action.FORCE, TXT)

    def test_broken_close_resets_progress(self):
        s = replay(PROMPT, think(10) + [EM, W], P, IDS)
        assert s.prog == 0

    def test_disabled_request_is_untouched(self):
        off = NudgeParams(enabled=False)
        assert decide(SlotState(open=True, total=10**6), off, IDS).action is Action.NONE

    def test_cap_only(self):
        cap_only = NudgeParams(per1k=0, cap=10)
        assert decide(SlotState(open=True, total=9), cap_only, IDS).action is Action.NONE
        assert decide(SlotState(open=True, total=10), cap_only, IDS).action is Action.FORCE

    def test_boost_only_never_forces(self):
        boost_only = NudgeParams(start=5, per1k=1000, max=3, cap=0)
        assert decide(SlotState(open=True, total=10**6), boost_only, IDS).action is Action.BOOST


class TestNewlineGate:
    def test_boost_only_after_a_newline(self):
        p = NudgeParams(start=5, per1k=1000, max=3, cap=0, at="newline")
        s = SlotState(open=True, total=7)
        assert decide(s, p, IDS, row_kind=0).action is Action.NONE
        assert decide(s, p, IDS, row_kind=2).action is Action.NONE
        assert decide(s, p, IDS, row_kind=1).action is Action.BOOST

    def test_gate_never_blocks_the_cap(self):
        p = NudgeParams(start=5, per1k=1000, max=3, cap=10, at="pause")
        d = decide(SlotState(open=True, total=10), p, IDS, row_kind=0)
        assert (d.action, d.token) == (Action.FORCE, EM)
