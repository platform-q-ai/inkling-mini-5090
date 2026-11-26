"""The per-request thinking state machine, as plain Python.

This is the specification. The triton kernels (adapters/triton_backend.py)
implement exactly these transitions, and the tests compare the two.

State (per request):

* `open`  - a thinking block is open: the last marker seen is the think start.
* `total` - thinking tokens counted so far (see "Counting" below).
* `prog`  - progress through a forced close: the number of close-sequence
  tokens already emitted after a cap-forced think end; 0 = none pending.

Counting. A token is a thinking token when it is not a marker and the
latest marker before it is the think start. `total` sums them over the whole
response, across every thinking segment (Inkling may write several), plus the
tokens of a block the *prompt* leaves open (a continued assistant message), so
continuing a long thought does not reset its budget. Blocks the prompt closes
(earlier turns' reasoning) do not count.

A think start while a block is already open keeps it open (the count goes on).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

from think_nudge.domain.policy import ROW_NEWLINE, ROW_SENTENCE_END, NudgeParams, TokenIds


@dataclass
class SlotState:
    open: bool = False
    total: int = 0
    prog: int = 0

    def copy(self) -> "SlotState":
        return SlotState(self.open, self.total, self.prog)


def _capped(state: SlotState, params: NudgeParams) -> bool:
    return params.cap_on and state.total >= params.cap


def step(state: SlotState, token: int, params: NudgeParams, ids: TokenIds) -> None:
    """Advance `state` past one token of the response (committed or drafted)."""
    assert 0 <= state.prog < len(ids.close), "close progress out of range"
    if token == ids.think_start:
        state.open = True
        state.prog = 0
    elif token == ids.think_end:
        closes_capped_block = state.open and _capped(state, params) and len(ids.close) > 1
        state.prog = 1 if closes_capped_block else 0
        state.open = False
    else:
        if state.open:
            state.total += 1
        if state.prog > 0:
            if token == ids.close[state.prog]:
                state.prog += 1
                if state.prog == len(ids.close):
                    state.prog = 0
            else:
                state.prog = 0


def init_from_prompt(prompt: Sequence[int], ids: TokenIds) -> SlotState:
    """The state at the end of the prompt: open with its tokens counted when
    the prompt's last marker is a think start, else closed with none."""
    for i in range(len(prompt) - 1, -1, -1):
        tok = prompt[i]
        if tok == ids.think_start:
            return SlotState(open=True, total=len(prompt) - 1 - i, prog=0)
        if tok == ids.think_end:
            return SlotState()
    return SlotState()


def replay(prompt: Sequence[int], response: Iterable[int], params: NudgeParams, ids: TokenIds) -> SlotState:
    state = init_from_prompt(prompt, ids)
    for tok in response:
        step(state, tok, params, ids)
    return state


class Action(Enum):
    NONE = "none"
    BOOST = "boost"
    FORCE = "force"
    BAN_REOPEN = "ban_reopen"


@dataclass(frozen=True)
class Decision:
    action: Action
    token: int = -1
    boost: float = 0.0


def decide(state: SlotState, params: NudgeParams, ids: TokenIds,
           row_kind: int = ROW_NEWLINE | ROW_SENTENCE_END) -> Decision:
    """What to do to the logits of the next token, given the state so far.
    `row_kind`: bit flags of the last visible token (for the `at` gate)."""
    if not params.active:
        return Decision(Action.NONE)
    capped = _capped(state, params)
    if state.open:
        if capped:
            return Decision(Action.FORCE, token=ids.close[0])
        gain = params.boost_at(state.total, row_kind)
        if gain > 0:
            return Decision(Action.BOOST, token=ids.think_end, boost=gain)
        return Decision(Action.NONE)
    if state.prog > 0:
        return Decision(Action.FORCE, token=ids.close[state.prog])
    if capped:
        return Decision(Action.BAN_REOPEN, token=ids.think_start)
    return Decision(Action.NONE)
