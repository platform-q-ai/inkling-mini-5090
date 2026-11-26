"""The triton kernels against the reference backend, step for step.

Runs on CUDA when available, else on CPU under the triton interpreter
(TRITON_INTERPRET=1 must be set before triton is imported; conftest does it).
Skipped when triton is not installed (the laptop).
"""

import os

import pytest
import torch

triton = pytest.importorskip("triton")

from sim import (  # noqa: E402
    CONTENT_TEXT,
    IDS,
    MESSAGE_MODEL,
    NEWLINE,
    PERIOD,
    ROW_KINDS,
    TEXT,
    THINK_END,
    THINK_START,
    FakeRunner,
    random_drafter,
    random_model,
)
from think_nudge.adapters.torch_ref_backend import TorchRefBackend  # noqa: E402
from think_nudge.adapters.triton_backend import TritonBackend  # noqa: E402
from think_nudge.application.engine import NudgeEngine  # noqa: E402
from think_nudge.domain.policy import NudgeParams, TokenIds  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1" else "cpu"
POOL = [TEXT, THINK_END, MESSAGE_MODEL, THINK_START, CONTENT_TEXT, NEWLINE, PERIOD, 30, 31, -1]
PROMPTS = [
    [2, 3, THINK_END],
    [2, THINK_END, MESSAGE_MODEL, THINK_START, TEXT, TEXT, TEXT],  # left open
    [MESSAGE_MODEL, THINK_START, TEXT, THINK_END, 2, THINK_END],  # closed reasoning in history
    [5] * 2500 + [THINK_END, MESSAGE_MODEL, THINK_START] + [TEXT] * 3,  # > one scan block
    [2, 3, THINK_END],
    [2, THINK_END, MESSAGE_MODEL, THINK_START, NEWLINE],
    [2, THINK_END, MESSAGE_MODEL, THINK_START, PERIOD, TEXT],
]
PARAMS = [
    NudgeParams(start=3, per1k=700.0, max=4.0, cap=15),
    NudgeParams(start=0, per1k=250.0, max=9.0, cap=0),
    NudgeParams(start=1000, per1k=0.0, max=0.0, cap=6),
    NudgeParams(enabled=False),
    NudgeParams(start=2, per1k=300.0, max=12.0, base=5.0, cap=20, at="newline"),
    NudgeParams(start=1, per1k=500.0, max=9.0, base=2.0, cap=25, at="pause"),
    NudgeParams(start=4, per1k=0.0, max=6.0, base=6.0, cap=0),
]


def pair(ids=IDS, n=10, seed=0):
    model = random_model(seed)
    mk = lambda backend, dev: FakeRunner(NudgeEngine(n, torch.device(dev), ids, backend, row_kinds=ROW_KINDS,
                                                     vocab_size=64), max_num_reqs=n,
                                         max_len=4096, model=model, device=dev)
    return mk(TorchRefBackend(), "cpu"), mk(TritonBackend(), DEVICE)


def admit(runners, slot, prompt, params, seed, output=None):
    return [r.add(slot, prompt, params, output=output, drafter=random_drafter(seed, POOL)) for r in runners]


def check(ref, tri, steps, drafts):
    for _ in range(steps):
        a = ref.step(num_drafts=drafts)
        b = tri.step(num_drafts=drafts).cpu()
        assert torch.allclose(a, b, atol=1e-4, rtol=0, equal_nan=True), (a - b).abs().max()
        for slot in ref.reqs:
            assert ref.engine.snapshot(slot) == tri.engine.snapshot(slot), slot
            assert ref.reqs[slot].output == tri.reqs[slot].output


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("drafts", [0, 3, 7])
def test_random_batches_match(seed, drafts):
    ref, tri = pair(seed=seed)
    for i, (prompt, params) in enumerate(zip(PROMPTS, PARAMS)):
        admit((ref, tri), i, prompt, params, seed * 10 + i)
    check(ref, tri, 25, drafts)
    # a request ends, its slot is reused, another is preempted and resumed
    for r in (ref, tri):
        r.finish(1)
    admit((ref, tri), 1, PROMPTS[0], PARAMS[2], seed + 100)
    partial = list(ref.reqs[0].output)
    for r in (ref, tri):
        r.finish(0)
    admit((ref, tri), 0, PROMPTS[0], PARAMS[0], seed + 200, output=partial)
    check(ref, tri, 20, drafts)


@pytest.mark.parametrize("close", [(THINK_END,), (THINK_END, MESSAGE_MODEL, CONTENT_TEXT)])
def test_other_close_lengths_match(close):
    ids = TokenIds(think_start=THINK_START, think_end=THINK_END, close=close)
    ref, tri = pair(ids=ids, seed=3)
    admit((ref, tri), 0, PROMPTS[0], PARAMS[0], 1)
    admit((ref, tri), 2, PROMPTS[1], PARAMS[2], 2)
    check(ref, tri, 30, 5)
