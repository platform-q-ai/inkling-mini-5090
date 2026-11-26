"""A stand-in for vLLM's V2 model runner, enough to drive the engine.

It keeps vLLM's committed buffers (all_token_ids, total_len, prompt_len),
lays out rows the way the runner does (k + 1 contiguous rows per request
under speculative decoding, row 0 fed the last committed token, rows 1..k the
drafts), runs the engine, then verifies greedily: drafts are accepted while
each equals its row's argmax of the processed logits, and the first
mismatching row (or the bonus row) contributes its own argmax.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from think_nudge.application.engine import CommittedView, NudgeEngine, Rows
from think_nudge.domain.policy import NudgeParams, TokenIds

# Inkling-2 ids, plus small ids for ordinary text.
THINK_START = 8
THINK_END = 10
MESSAGE_MODEL = 1
CONTENT_TEXT = 4
EOS = 6
IDS = TokenIds(think_start=THINK_START, think_end=THINK_END, close=(THINK_END, MESSAGE_MODEL))
VOCAB = 64
TEXT = 20  # an ordinary token the fake model likes while thinking
NEWLINE = 12  # a token whose text ends with a newline
PERIOD = 14  # a sentence-ending token
ROW_KINDS = {NEWLINE: 1, PERIOD: 2}

# A "model": given the visible sequence, the raw logits for the next token.
Model = Callable[[list[int]], torch.Tensor]


def thinking_forever(seq: list[int]) -> torch.Tensor:
    """Always wants to keep thinking (TEXT), think end is a distant second."""
    lg = torch.full((VOCAB,), -5.0)
    lg[TEXT] = 5.0
    lg[THINK_END] = -1.0
    if seq and seq[-1] == THINK_END:  # after any block: open a new message
        lg[:] = -5.0
        lg[MESSAGE_MODEL] = 5.0
    elif seq and seq[-1] == MESSAGE_MODEL:  # header: wants to think again
        lg[:] = -5.0
        lg[THINK_START] = 5.0
        lg[CONTENT_TEXT] = 3.0
    return lg


@dataclass
class Req:
    slot: int
    prompt: list[int]
    output: list[int] = field(default_factory=list)
    drafter: Callable[[list[int], int], list[int]] | None = None


class FakeRunner:
    def __init__(self, engine: NudgeEngine, max_num_reqs: int = 8, max_len: int = 4096, model: Model = thinking_forever,
                 device: str | torch.device = "cpu"):
        self.engine = engine
        self.model = model
        self.device = torch.device(device)
        self.all_token_ids = torch.zeros((max_num_reqs, max_len), dtype=torch.int32, device=self.device)
        self.total_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=self.device)
        self.prompt_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=self.device)
        self.reqs: dict[int, Req] = {}

    def add(self, slot: int, prompt: list[int], params: NudgeParams, output: list[int] | None = None,
            drafter: Callable[[list[int], int], list[int]] | None = None) -> Req:
        """Admit a request (or re-admit a preempted one with its output)."""
        out = list(output or [])
        seq = prompt + out
        self.all_token_ids[slot].zero_()
        self.all_token_ids[slot, : len(seq)] = torch.tensor(seq, dtype=torch.int32, device=self.device)
        self.total_len[slot] = len(seq)
        self.prompt_len[slot] = len(prompt)
        self.engine.add_request(slot, params)
        req = Req(slot=slot, prompt=list(prompt), output=out, drafter=drafter)
        self.reqs[slot] = req
        return req

    def finish(self, slot: int) -> None:
        self.reqs.pop(slot)

    def committed(self) -> CommittedView:
        return CommittedView(self.all_token_ids, self.total_len, self.prompt_len)

    def step(self, num_drafts: int = 0, order: list[int] | None = None) -> torch.Tensor:
        """One engine step over the scheduled requests; returns processed logits."""
        self.engine.flush()
        slots = order if order is not None else list(self.reqs)
        row_slots: list[int] = []
        local: list[int] = []
        inputs: list[int] = []
        raw: list[torch.Tensor] = []
        drafts_of: dict[int, list[int]] = {}
        for slot in slots:
            req = self.reqs[slot]
            seq = req.prompt + req.output
            drafts = req.drafter(seq, num_drafts) if (req.drafter and num_drafts) else []
            drafts_of[slot] = drafts
            visible = list(seq)
            for j in range(len(drafts) + 1):
                row_slots.append(slot)
                local.append(j)
                inputs.append(visible[-1])
                raw.append(self.model(list(visible)))
                if j < len(drafts):
                    visible.append(drafts[j])
        dev = self.device
        logits = torch.stack(raw).float().to(dev)
        rows = Rows(
            idx_mapping=torch.tensor(slots, dtype=torch.int32, device=dev),
            idx_mapping_np=np.array(slots, dtype=np.int32),
            expanded_idx_mapping=torch.tensor(row_slots, dtype=torch.int32, device=dev),
            expanded_local_pos=torch.tensor(local, dtype=torch.int32, device=dev),
            input_ids=torch.tensor(inputs, dtype=torch.int32, device=dev),
        )
        out = self.engine.step(logits, rows, self.committed())
        # greedy verification, then commit
        r = 0
        for slot in slots:
            req = self.reqs[slot]
            drafts = drafts_of[slot]
            accepted: list[int] = []
            for j in range(len(drafts) + 1):
                best = int(torch.argmax(out[r + j]))
                if j < len(drafts) and drafts[j] == best:
                    accepted.append(best)
                    continue
                accepted.append(best)
                break
            r += len(drafts) + 1
            self._commit(req, accepted)
        return out

    def _commit(self, req: Req, toks: list[int]) -> None:
        n = int(self.total_len[req.slot])
        self.all_token_ids[req.slot, n : n + len(toks)] = torch.tensor(toks, dtype=torch.int32, device=self.device)
        self.total_len[req.slot] = n + len(toks)
        req.output.extend(toks)


def random_model(seed: int) -> Model:
    """Deterministic pseudo-random logits keyed by the recent context, with
    the markers kept plausible so every transition gets exercised."""

    def model(seq: list[int]) -> torch.Tensor:
        key = hash((seed, tuple(seq[-3:]), len(seq) % 7)) & 0xFFFFFFFF
        g = torch.Generator().manual_seed(key)
        lg = torch.randn(VOCAB, generator=g) * 2.0
        lg[TEXT] += 2.5
        for t in (THINK_START, THINK_END, MESSAGE_MODEL, CONTENT_TEXT, NEWLINE, PERIOD):
            lg[t] += 1.0
        return lg

    return model


def model_drafter(model: Model) -> Callable[[list[int], int], list[int]]:
    """A drafter that predicts the raw model's greedy continuation: it never
    knows about the nudge, like DSpark."""

    def draft(seq: list[int], k: int) -> list[int]:
        out: list[int] = []
        s = list(seq)
        for _ in range(k):
            t = int(torch.argmax(model(s)))
            out.append(t)
            s.append(t)
        return out

    return draft


def random_drafter(seed: int, pool: list[int]) -> Callable[[list[int], int], list[int]]:
    rng = np.random.default_rng(seed)

    def draft(seq: list[int], k: int) -> list[int]:
        return [int(x) for x in rng.choice(pool, size=k)]

    return draft
