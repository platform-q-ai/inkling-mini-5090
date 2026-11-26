# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Adds to / modifies vLLM models/inkling2/nvidia/ops/e22b_flags.py (new file) (Apache-2.0, Copyright the vLLM project).
"""E22 track B switches, read once from the server's environment (A/B in one image). Each is "0" or "1".

  E22B_FUSE_GATE   (default 1)  loop message controller tail in one kernel (ops/fused_gate.py)
  E22B_SPLITK_TAPS (default 1)  dynamic conv-tap projection on the split-K kernel instead of cuBLAS
  E22B_PDL         (default 0 in this copy; nothing applies patch_pdl.py)  low-M GEMV launched with PDL: prefetches its weight tile, waits, then lets its
                                dependents start (the contract vLLM's other kernels already follow)
  E22B_PDL_CHAIN   (default 0 in this copy)  small kernels between two weight readers let their dependents start BEFORE their own
                                wait, so the next GEMV's prefetch overlaps the whole small-op chain
"""
import os


def _flag(name: str, default: str) -> bool:
    value = os.environ.get(name, default)
    assert value in ("0", "1"), f"{name} must be 0 or 1, got {value!r}"
    return value == "1"


FUSE_GATE = _flag("E22B_FUSE_GATE", "1")
SPLITK_TAPS = _flag("E22B_SPLITK_TAPS", "1")
PDL = _flag("E22B_PDL", "0")  # off unless E22B_PDL=1 (the image sets it)
PDL_CHAIN = _flag("E22B_PDL_CHAIN", "0") and PDL

# Triton kernels may only read module globals that are constexpr instances.
from vllm.triton_utils import tl  # noqa: E402

PDL_CX = tl.constexpr(PDL)
PDL_CHAIN_CX = tl.constexpr(PDL_CHAIN)
