"""The nudge engine: per-slot parameters and state, and one batch step.

Framework-free (torch and numpy only). The vLLM adapter feeds it vLLM's
request slots and batch layout; tests feed it stubs.

Batch layout (as vLLM's V2 model runner hands it to logits processors):

* a *slot* is a persistent request index, recycled after the request ends;
* a *row* is one logits row. Without speculative decoding a request owns
  one row; with k draft tokens it owns k + 1 contiguous rows, `local_pos`
  0..k. Row j's `input_id` is the token at position `total_len - 1 + j`:
  row 0 holds the last committed token, rows 1..k the drafts. So the tokens
  visible to row j are the committed ones plus the drafts of rows 1..j.

Each step the engine (1) advances every scheduled slot's committed state past
the tokens committed since its last step (`commit`), then (2) for every row
walks that row's draft prefix and edits its logits (`apply`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
import torch

from think_nudge.domain.policy import NudgeParams, TokenIds


class HostDeviceArray(Protocol):
    """A host array mirrored to the device (vLLM's UvaBackedTensor fits)."""

    np: np.ndarray
    gpu: torch.Tensor

    def copy_to_uva(self) -> torch.Tensor: ...


class PlainHostDeviceArray:
    """Fallback mirror: a host numpy array copied to the device on flush."""

    def __init__(self, size: int, dtype: torch.dtype, device: torch.device):
        self.cpu = torch.zeros(size, dtype=dtype)
        self.np = self.cpu.numpy()
        self._device = torch.device(device)
        self.gpu = self.cpu if self._device.type == "cpu" else self.cpu.to(self._device)

    def copy_to_uva(self) -> torch.Tensor:
        if self._device.type == "cpu":
            return self.gpu  # shares memory with the host array
        self.gpu = self.cpu.to(self._device)
        return self.gpu


BufferFactory = Callable[[int, torch.dtype], HostDeviceArray]


@dataclass
class SlotTables:
    """Per-slot device tensors. Parameters are host-written (mirrors); state
    is device-only and written by the kernels."""

    enabled: HostDeviceArray  # int32 0/1
    start: HostDeviceArray  # int32
    per1k: HostDeviceArray  # float32
    max: HostDeviceArray  # float32
    cap: HostDeviceArray  # int32, <= 0 = no cap
    base: HostDeviceArray  # float32, the step at start
    at_mask: HostDeviceArray  # int32 row-kind bits the boost needs (0 = every row)
    epoch: HostDeviceArray  # int32, bumped on every add_request
    open: torch.Tensor  # int32
    total: torch.Tensor  # int32
    prog: torch.Tensor  # int32
    scanned: torch.Tensor  # int32: next committed position to read
    seen_epoch: torch.Tensor  # int32: the epoch the state belongs to


@dataclass(frozen=True)
class CommittedView:
    """vLLM's committed-token buffers, read fresh every step."""

    all_token_ids: torch.Tensor  # [max_num_reqs, max_model_len]
    total_len: torch.Tensor  # [max_num_reqs]
    prompt_len: torch.Tensor  # [max_num_reqs]


@dataclass(frozen=True)
class Rows:
    """This step's batch layout."""

    idx_mapping: torch.Tensor  # [num_reqs] batch position -> slot
    idx_mapping_np: np.ndarray  # same, on the host
    expanded_idx_mapping: torch.Tensor  # [num_rows] row -> slot
    expanded_local_pos: torch.Tensor  # [num_rows] row -> offset in its request
    input_ids: torch.Tensor  # [num_rows] token fed at each row


class Backend(Protocol):
    def commit(self, tables: SlotTables, ids: TokenIds, close: torch.Tensor, slots: torch.Tensor,
               committed: CommittedView) -> None: ...

    def apply(self, logits: torch.Tensor, tables: SlotTables, ids: TokenIds, close: torch.Tensor,
              rows: Rows, row_kind: torch.Tensor) -> None: ...


class NudgeEngine:
    def __init__(
        self,
        max_num_reqs: int,
        device: torch.device,
        ids: TokenIds,
        backend: Backend,
        make_buffer: BufferFactory | None = None,
        row_kinds: "dict[int, int] | None" = None,
        vocab_size: int | None = None,
    ):
        """`row_kinds`: token id -> ROW_* bit flags (newline, sentence end) for the
        `at` gate; ids not listed are 0. `vocab_size` sizes the lookup table
        (default: the largest id named + 1)."""
        assert max_num_reqs > 0, "max_num_reqs must be positive"
        self.max_num_reqs = max_num_reqs
        self.device = torch.device(device)
        self.ids = ids
        self.backend = backend
        mk: BufferFactory = make_buffer or (lambda n, dt: PlainHostDeviceArray(n, dt, self.device))

        def state() -> torch.Tensor:
            return torch.zeros(max_num_reqs, dtype=torch.int32, device=self.device)

        self.tables = SlotTables(
            enabled=mk(max_num_reqs, torch.int32),
            start=mk(max_num_reqs, torch.int32),
            per1k=mk(max_num_reqs, torch.float32),
            max=mk(max_num_reqs, torch.float32),
            cap=mk(max_num_reqs, torch.int32),
            base=mk(max_num_reqs, torch.float32),
            at_mask=mk(max_num_reqs, torch.int32),
            epoch=mk(max_num_reqs, torch.int32),
            open=state(),
            total=state(),
            prog=state(),
            scanned=state(),
            seen_epoch=state() - 1,  # never equal to a fresh epoch (0 -> bumped to 1)
        )
        self.close = torch.tensor(ids.close, dtype=torch.int32, device=self.device)
        kinds = dict(row_kinds or {})
        size = vocab_size or (max([ids.think_start, ids.think_end, *ids.close, *kinds]) + 1)
        assert all(0 <= t < size for t in kinds), "row-kind ids outside the vocabulary"
        assert all(0 <= k <= 3 for k in kinds.values()), "row kinds are 2-bit flags"
        # one entry per vocab id: the row-kind bits of a row whose previous token it is
        table = torch.zeros(size, dtype=torch.int32)
        if kinds:
            table[torch.tensor(list(kinds), dtype=torch.long)] = torch.tensor(list(kinds.values()), dtype=torch.int32)
        self.row_kind = table.to(self.device)
        self._dirty = False
        self._next_epoch = 0

    def add_request(self, slot: int, params: NudgeParams) -> bool:
        """(Re)initialize `slot`. Returns whether the request is nudged."""
        assert 0 <= slot < self.max_num_reqs, f"slot {slot} out of range"
        t = self.tables
        active = params.active
        t.enabled.np[slot] = 1 if active else 0
        t.start.np[slot] = min(params.start, np.iinfo(np.int32).max)
        t.per1k.np[slot] = params.per1k if params.boost_on else 0.0
        t.max.np[slot] = params.max if params.boost_on else 0.0
        t.base.np[slot] = params.base if params.boost_on else 0.0
        t.at_mask.np[slot] = params.at_mask if params.boost_on else 0
        t.cap.np[slot] = min(params.cap, np.iinfo(np.int32).max) if params.cap_on else 0
        # A fresh epoch makes the next commit re-read the slot from its prompt,
        # whatever state the previous occupant left on the device.
        self._next_epoch = (self._next_epoch % (np.iinfo(np.int32).max - 1)) + 1
        t.epoch.np[slot] = self._next_epoch
        self._dirty = True
        return active

    def flush(self) -> None:
        """Publish host-side parameter writes to the device."""
        if not self._dirty:
            return
        t = self.tables
        for buf in (t.enabled, t.start, t.per1k, t.max, t.cap, t.base, t.at_mask, t.epoch):
            buf.copy_to_uva()
        self._dirty = False

    def any_enabled(self, idx_mapping_np: np.ndarray) -> bool:
        return bool(np.any(self.tables.enabled.np[idx_mapping_np]))

    def step(self, logits: torch.Tensor, rows: Rows, committed: CommittedView) -> torch.Tensor:
        assert logits.dim() == 2, "logits must be [rows, vocab]"
        assert logits.shape[0] == rows.expanded_idx_mapping.shape[0], "one slot per logits row"
        if rows.idx_mapping_np.size == 0 or not self.any_enabled(rows.idx_mapping_np):
            return logits
        assert not self._dirty, "flush() must run before a step reads new parameters"
        self.backend.commit(self.tables, self.ids, self.close, rows.idx_mapping, committed)
        self.backend.apply(logits, self.tables, self.ids, self.close, rows, self.row_kind)
        return logits

    def snapshot(self, slot: int) -> tuple[int, int, int]:
        """(open, total, prog) of a slot (syncs; for tests and debug)."""
        t = self.tables
        return int(t.open[slot]), int(t.total[slot]), int(t.prog[slot])
