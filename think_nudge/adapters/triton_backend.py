"""Triton backend: the state machine on the device, without host syncs.

Two kernels per step, as vLLM's built-in thinking budget does:

* `_commit_kernel`, one program per scheduled request: on a fresh slot, a
  backward block scan of the prompt finds its last marker; then a sequential
  walk over the committed tokens since the last step (normally 1 + accepted
  drafts, at most a few) advances the state.
* `_apply_kernel`, one program per logits row: walks the row's draft prefix
  (at most num_speculative_tokens tokens) from the committed state, then
  boosts, forces or bans.

Both implement `think_nudge.domain.state_machine.step` / `decide` exactly.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from think_nudge.application.engine import CommittedView, Rows, SlotTables
from think_nudge.domain.policy import TokenIds

_PROMPT_BLOCK = 1024
_VOCAB_BLOCK = 4096


@triton.jit
def _step(tok, is_open, total, prog, cap, close_ptr, THINK_START, THINK_END, CLOSE_LEN: tl.constexpr,
          MULTI: tl.constexpr):
    is_start = tok == THINK_START
    is_end = tok == THINK_END
    other = (~is_start) & (~is_end)
    capped = (cap > 0) & (total >= cap)
    # counting: a non-marker token inside an open block
    new_total = total + tl.where(other & (is_open == 1), 1, 0)
    # forced-close progress
    safe_prog = tl.where(prog > 0, prog, 0)
    want = tl.load(close_ptr + safe_prog)
    matched = other & (prog > 0) & (tok == want)
    prog_after_other = tl.where(matched, tl.where(prog + 1 >= CLOSE_LEN, 0, prog + 1), 0)
    prog_after_end = tl.where((is_open == 1) & capped, MULTI, 0)
    new_prog = tl.where(is_start, 0, tl.where(is_end, prog_after_end, prog_after_other))
    new_open = tl.where(is_start, 1, tl.where(is_end, 0, is_open))
    return new_open.to(tl.int32), new_total.to(tl.int32), new_prog.to(tl.int32)


@triton.jit
def _commit_kernel(
    slots_ptr,
    enabled_ptr,
    cap_ptr,
    epoch_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    prompt_len_ptr,
    open_ptr,
    total_ptr,
    prog_ptr,
    scanned_ptr,
    seen_epoch_ptr,
    close_ptr,
    THINK_START,
    THINK_END,
    CLOSE_LEN: tl.constexpr,
    MULTI: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.load(slots_ptr + tl.program_id(0)).to(tl.int64)
    if tl.load(enabled_ptr + slot) == 0:
        return
    cap = tl.load(cap_ptr + slot)
    epoch = tl.load(epoch_ptr + slot)
    total_len = tl.load(total_len_ptr + slot).to(tl.int32)
    scanned = tl.load(scanned_ptr + slot)
    is_open = tl.load(open_ptr + slot)
    total = tl.load(total_ptr + slot)
    prog = tl.load(prog_ptr + slot)
    row_ptr = all_token_ids_ptr + slot * all_token_ids_stride

    if (tl.load(seen_epoch_ptr + slot) != epoch) | (scanned > total_len):
        plen = tl.minimum(tl.load(prompt_len_ptr + slot).to(tl.int32), total_len)
        last_start = plen * 0 - 1
        last_end = plen * 0 - 1
        hi = plen
        while (hi > 0) & (last_start < 0) & (last_end < 0):
            lo = tl.maximum(hi - BLOCK, 0)
            offs = lo + tl.arange(0, BLOCK)
            toks = tl.load(row_ptr + offs, mask=offs < hi, other=-1)
            last_start = tl.max(tl.where(toks == THINK_START, offs, -1), axis=0)
            last_end = tl.max(tl.where(toks == THINK_END, offs, -1), axis=0)
            hi = lo
        is_open = tl.where(last_start > last_end, 1, 0).to(tl.int32)
        total = tl.where(last_start > last_end, plen - 1 - last_start, 0).to(tl.int32)
        prog = prog * 0
        scanned = plen
        tl.store(seen_epoch_ptr + slot, epoch)

    for i in range(scanned, total_len):
        tok = tl.load(row_ptr + i)
        is_open, total, prog = _step(tok, is_open, total, prog, cap, close_ptr, THINK_START, THINK_END, CLOSE_LEN, MULTI)

    tl.store(open_ptr + slot, is_open)
    tl.store(total_ptr + slot, total)
    tl.store(prog_ptr + slot, prog)
    tl.store(scanned_ptr + slot, total_len)


@triton.jit
def _apply_kernel(
    logits_ptr,
    logits_stride,
    vocab_size,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    input_ids_ptr,
    enabled_ptr,
    start_ptr,
    per1k_ptr,
    max_ptr,
    cap_ptr,
    base_ptr,
    at_mask_ptr,
    row_kind_ptr,
    row_kind_size,
    open_ptr,
    total_ptr,
    prog_ptr,
    close_ptr,
    THINK_START,
    THINK_END,
    CLOSE_LEN: tl.constexpr,
    MULTI: tl.constexpr,
    VBLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    if tl.load(enabled_ptr + slot) == 0:
        return
    cap = tl.load(cap_ptr + slot)
    is_open = tl.load(open_ptr + slot)
    total = tl.load(total_ptr + slot)
    prog = tl.load(prog_ptr + slot)
    local = tl.load(expanded_local_pos_ptr + row).to(tl.int64)
    first = row - local
    for j in range(1, local + 1):
        tok = tl.load(input_ids_ptr + first + j)
        is_open, total, prog = _step(tok, is_open, total, prog, cap, close_ptr, THINK_START, THINK_END, CLOSE_LEN, MULTI)

    capped = (cap > 0) & (total >= cap)
    logits_row = logits_ptr + row * logits_stride
    # FORCE: an open capped block closes; a pending close goes on
    force_open = (is_open == 1) & capped
    force_prog = (is_open == 0) & (prog > 0)
    if force_open | force_prog:
        target = tl.load(close_ptr + tl.where(force_open, 0, prog))
        for off in range(0, vocab_size, VBLOCK):
            offs = off + tl.arange(0, VBLOCK)
            vals = tl.where(offs == target, 0.0, float("-inf"))
            tl.store(logits_row + offs, vals, mask=offs < vocab_size)
    else:
        start = tl.load(start_ptr + slot)
        per1k = tl.load(per1k_ptr + slot)
        max_boost = tl.load(max_ptr + slot)
        base = tl.load(base_ptr + slot)
        # the row's own input is the last visible token (a placeholder draft is -1)
        last = tl.load(input_ids_ptr + row)
        in_range = (last >= 0) & (last < row_kind_size)
        kind = tl.load(row_kind_ptr + tl.where(in_range, last, 0)) * tl.where(in_range, 1, 0)
        mask = tl.load(at_mask_ptr + slot)
        row_ok = (mask == 0) | ((kind & mask) != 0)
        if (is_open == 1) & ((per1k > 0) | (base > 0)) & (max_boost > 0) & (total > start) & row_ok:
            gain = tl.minimum(max_boost, base + per1k * (total - start).to(tl.float32) / 1000.0)
            cur = tl.load(logits_row + THINK_END)
            tl.store(logits_row + THINK_END, cur + gain)
        if (is_open == 0) & capped:
            tl.store(logits_row + THINK_START, float("-inf"))


class TritonBackend:
    def commit(self, tables: SlotTables, ids: TokenIds, close: torch.Tensor, slots: torch.Tensor,
               committed: CommittedView) -> None:
        n = slots.shape[0]
        if n == 0:
            return
        _commit_kernel[(n,)](
            slots,
            tables.enabled.gpu,
            tables.cap.gpu,
            tables.epoch.gpu,
            committed.all_token_ids,
            committed.all_token_ids.stride(0),
            committed.total_len,
            committed.prompt_len,
            tables.open,
            tables.total,
            tables.prog,
            tables.scanned,
            tables.seen_epoch,
            close,
            ids.think_start,
            ids.think_end,
            CLOSE_LEN=len(ids.close),
            MULTI=1 if len(ids.close) > 1 else 0,
            BLOCK=_PROMPT_BLOCK,
        )

    def apply(self, logits: torch.Tensor, tables: SlotTables, ids: TokenIds, close: torch.Tensor,
              rows: Rows, row_kind: torch.Tensor) -> None:
        n = logits.shape[0]
        if n == 0:
            return
        assert logits.dtype == torch.float32, "vLLM hands processors float32 logits"
        _apply_kernel[(n,)](
            logits,
            logits.stride(0),
            logits.shape[1],
            rows.expanded_idx_mapping,
            rows.expanded_local_pos,
            rows.input_ids,
            tables.enabled.gpu,
            tables.start.gpu,
            tables.per1k.gpu,
            tables.max.gpu,
            tables.cap.gpu,
            tables.base.gpu,
            tables.at_mask.gpu,
            row_kind,
            row_kind.shape[0],
            tables.open,
            tables.total,
            tables.prog,
            close,
            ids.think_start,
            ids.think_end,
            CLOSE_LEN=len(ids.close),
            MULTI=1 if len(ids.close) > 1 else 0,
            VBLOCK=_VOCAB_BLOCK,
        )
