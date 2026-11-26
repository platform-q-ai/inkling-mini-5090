"""Reference backend: the domain state machine, run row by row on the host.

Slow (it reads tensors back), so it is for tests and CPU runs. It defines what
the triton backend must compute.
"""

from __future__ import annotations

import torch

from think_nudge.application.engine import CommittedView, Rows, SlotTables
from think_nudge.domain.policy import AT_MASKS, NudgeParams, TokenIds

_AT_BY_MASK = {mask: name for name, mask in AT_MASKS.items()}
from think_nudge.domain.state_machine import Action, SlotState, decide, init_from_prompt, step


def _params(t: SlotTables, slot: int) -> NudgeParams:
    return NudgeParams(
        enabled=bool(int(t.enabled.gpu[slot])),
        start=int(t.start.gpu[slot]),
        per1k=float(t.per1k.gpu[slot]),
        max=float(t.max.gpu[slot]),
        cap=int(t.cap.gpu[slot]),
        base=float(t.base.gpu[slot]),
        at=_AT_BY_MASK[int(t.at_mask.gpu[slot])],
    )


def _load(t: SlotTables, slot: int) -> SlotState:
    return SlotState(open=bool(int(t.open[slot])), total=int(t.total[slot]), prog=int(t.prog[slot]))


def _store(t: SlotTables, slot: int, s: SlotState) -> None:
    t.open[slot] = int(s.open)
    t.total[slot] = s.total
    t.prog[slot] = s.prog


class TorchRefBackend:
    def commit(self, tables: SlotTables, ids: TokenIds, close: torch.Tensor, slots: torch.Tensor,
               committed: CommittedView) -> None:
        for slot in slots.tolist():
            if int(tables.enabled.gpu[slot]) == 0:
                continue
            params = _params(tables, slot)
            total_len = int(committed.total_len[slot])
            scanned = int(tables.scanned[slot])
            if int(tables.seen_epoch[slot]) != int(tables.epoch.gpu[slot]) or scanned > total_len:
                plen = min(int(committed.prompt_len[slot]), total_len)
                state = init_from_prompt(committed.all_token_ids[slot, :plen].tolist(), ids)
                scanned = plen
                tables.seen_epoch[slot] = int(tables.epoch.gpu[slot])
            else:
                state = _load(tables, slot)
            for tok in committed.all_token_ids[slot, scanned:total_len].tolist():
                step(state, tok, params, ids)
            _store(tables, slot, state)
            tables.scanned[slot] = total_len

    def apply(self, logits: torch.Tensor, tables: SlotTables, ids: TokenIds, close: torch.Tensor,
              rows: Rows, row_kind: torch.Tensor) -> None:
        slots = rows.expanded_idx_mapping.tolist()
        local = rows.expanded_local_pos.tolist()
        inputs = rows.input_ids.tolist()
        for row, slot in enumerate(slots):
            if int(tables.enabled.gpu[slot]) == 0:
                continue
            params = _params(tables, slot)
            state = _load(tables, slot)
            first = row - local[row]
            assert first >= 0, "a request's rows must be contiguous"
            for j in range(1, local[row] + 1):
                step(state, inputs[first + j], params, ids)
            last = inputs[row]  # the last visible token: row 0's is committed, the rest are drafts
            kind = int(row_kind[last]) if 0 <= last < row_kind.shape[0] else 0
            d = decide(state, params, ids, kind)
            if d.action is Action.FORCE:
                logits[row].fill_(float("-inf"))
                logits[row, d.token] = 0.0
            elif d.action is Action.BOOST:
                logits[row, d.token] += d.boost
            elif d.action is Action.BAN_REOPEN:
                logits[row, d.token] = float("-inf")
