"""vLLM adapter: the nudge as a Model Runner V2 custom logits processor.

Load it with `--logits-processors think_nudge.adapters.vllm_processor:ThinkNudge`.

vLLM imports this module in the frontend too (to call `validate_params`), so
the top level stays light: torch, triton and the engine are imported only when
the worker builds the processor.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

from think_nudge.domain.policy import (
    NudgeParams,
    PolicyError,
    ServerConfig,
    TokenIds,
    load_server_config,
    resolve_request,
)

if TYPE_CHECKING:
    import torch

    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams

logger = init_logger("vllm.think_nudge")

_DEBUG_EVERY = 64


@functools.lru_cache(maxsize=1)
def server_config() -> ServerConfig:
    return load_server_config()


def resolve_token_ids(tokenizer: Any, cfg: ServerConfig) -> TokenIds:
    """Marker ids from the model's own tokenizer; each marker must be one token."""
    d = cfg.delimiters

    def single(text: str) -> int:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise PolicyError(f"marker {text!r} is {len(ids)} tokens ({ids}); want exactly one")
        return int(ids[0])

    close = tuple(int(t) for t in tokenizer.encode(d.close, add_special_tokens=False))
    return TokenIds(think_start=single(d.think_start), think_end=single(d.think_end), close=close)


SENTENCE_END_CHARS = frozenset(".?!:")


def token_row_kinds(tokenizer: Any, vocab_size: int) -> dict[int, int]:
    """Token id -> row-kind bits of the row after it: ROW_NEWLINE when its text
    ends with a newline, ROW_SENTENCE_END when it ends (before trailing spaces)
    with `.`, `?`, `!` or `:`. Ids of neither kind are left out."""
    from think_nudge.domain.policy import ROW_NEWLINE, ROW_SENTENCE_END

    ids = range(vocab_size)
    batch = getattr(tokenizer, "batch_decode", None)
    texts = batch([[i] for i in ids]) if batch is not None else [tokenizer.decode([i]) for i in ids]
    kinds: dict[int, int] = {}
    for i, text in zip(ids, texts):
        if not isinstance(text, str) or not text:
            continue
        kind = 0
        if text.endswith("\n"):
            kind |= ROW_NEWLINE
        stripped = text.rstrip(" ")
        if stripped and stripped[-1] in SENTENCE_END_CHARS:
            kind |= ROW_SENTENCE_END
        if kind:
            kinds[i] = kind
    return kinds


def _request_params(sampling_params: SamplingParams) -> NudgeParams:
    return resolve_request(getattr(sampling_params, "extra_args", None), server_config().defaults)


class ThinkNudge(LogitsProcessor):
    """Soft thinking budget (think-end boost) plus a hard thinking cap."""

    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState):
        from vllm.tokenizers import cached_tokenizer_from_config

        from think_nudge.application.engine import NudgeEngine

        cfg = server_config()
        tokenizer = cached_tokenizer_from_config(model_config=vllm_config.model_config)
        ids = resolve_token_ids(tokenizer, cfg)
        assert ids.think_start < req_states.vocab_size and ids.think_end < req_states.vocab_size, (
            "marker ids outside the vocabulary"
        )
        device = req_states.device
        if device.type == "cuda":
            from think_nudge.adapters.triton_backend import TritonBackend

            backend: Any = TritonBackend()
        else:
            from think_nudge.adapters.torch_ref_backend import TorchRefBackend

            backend = TorchRefBackend()
        self.req_states = req_states
        tok_vocab = min(req_states.vocab_size, len(tokenizer)) if hasattr(tokenizer, "__len__") else req_states.vocab_size
        kinds = token_row_kinds(tokenizer, tok_vocab)
        assert any(k & 1 for k in kinds.values()), "the tokenizer has no newline tokens"
        self.engine = NudgeEngine(req_states.max_num_reqs, device, ids, backend, make_buffer=_uva_factory(device),
                                  row_kinds=kinds, vocab_size=req_states.vocab_size)
        self.debug = cfg.debug
        self._steps = 0
        logger.warning(
            "think_nudge: on (%s backend); think start %d, think end %d, close %s; %d newline / %d sentence-end "
            "tokens; defaults %s",
            type(backend).__name__,
            ids.think_start,
            ids.think_end,
            list(ids.close),
            sum(1 for k in kinds.values() if k & 1),
            sum(1 for k in kinds.values() if k & 2),
            cfg.defaults,
        )

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        try:
            _request_params(sampling_params)
        except PolicyError as e:
            raise ValueError(str(e)) from e

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        try:
            params = _request_params(sampling_params)
        except PolicyError as e:  # validate_params refuses these at admission
            logger.error("think_nudge: bad arguments reached the worker (%s); nudge off for it", e)
            params = NudgeParams(enabled=False)
        return self.engine.add_request(req_idx, params)

    def apply_staged_writes(self) -> None:
        self.engine.flush()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        from think_nudge.application.engine import CommittedView, Rows

        rows = Rows(
            idx_mapping=ctx.idx_mapping,
            idx_mapping_np=ctx.idx_mapping_np,
            expanded_idx_mapping=ctx.expanded_idx_mapping,
            expanded_local_pos=ctx.expanded_local_pos,
            input_ids=ctx.input_ids,
        )
        rs = self.req_states
        committed = CommittedView(
            all_token_ids=rs.all_token_ids.gpu, total_len=rs.total_len.gpu, prompt_len=rs.prompt_len.gpu
        )
        out = self.engine.step(logits, rows, committed)
        if self.debug:
            self._debug(ctx, committed)
        return out

    def _debug(self, ctx: LogitsContext, committed: Any) -> None:
        """Every few steps: check that vLLM's committed length agrees with the
        rows' positions (row 0 of a request sits at total_len - 1), and log
        each nudged slot's state. Syncs the device; debug only."""
        self._steps += 1
        if self._steps % _DEBUG_EVERY:
            return
        local = ctx.expanded_local_pos.tolist()
        slots = ctx.expanded_idx_mapping.tolist()
        pos = ctx.pos.tolist()
        enabled = self.engine.tables.enabled.np
        for row, slot in enumerate(slots):
            if local[row] != 0 or not enabled[slot]:
                continue
            total_len = int(committed.total_len[slot])
            o, t, p = self.engine.snapshot(slot)
            note = "" if pos[row] + 1 == total_len else f" MISMATCH pos+1={pos[row] + 1}"
            logger.warning(
                "think_nudge debug: slot %d total_len %d open %d thinking %d prog %d%s",
                slot, total_len, o, t, p, note,
            )


def _uva_factory(device: torch.device) -> Any:
    """vLLM's UVA-backed mirror on CUDA (no copies, safe under async
    scheduling); the plain mirror elsewhere."""
    if device.type != "cuda":
        return None
    from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

    return lambda n, dtype: UvaBackedTensor(n, dtype=dtype)
