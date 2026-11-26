# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Adds to / modifies vLLM models/inkling2/nvidia/ops/e22_gate.py (new file) (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 phase 4 (E22_GATE=1): the loop message-controller chain as one CUDA cluster kernel (see e22_gate.cu).

Installed as vllm/models/inkling2/nvidia/ops/e22_gate.py; the extension is prebuilt at image build time in
/opt/e22gate/build and only loaded here. Allowlist: decode rows (T <= 8), D = 2304, rank 64, the reference's
layouts and 16-byte weight alignment, and a device that can co-schedule the 16-CTA cluster; anything else takes
vLLM's chain.
"""
import os

import torch

_FLAG = os.environ.get("E22_GATE", "0")
assert _FLAG in ("0", "1"), f"E22_GATE must be 0 or 1, got {_FLAG!r}"
ENABLED = _FLAG == "1"
SRC = "/opt/e22gate/e22_gate.cu"
BUILD = "/opt/e22gate/build"
CFLAGS = ["-O3", "-gencode=arch=compute_120,code=sm_120", "--expt-relaxed-constexpr", "-Xptxas=-v"]
_STATE: dict = {}


def module():
    mod = _STATE.get("mod")
    if mod is None:
        from torch.utils.cpp_extension import load

        mod = _STATE["mod"] = load(name="e22_gate", sources=[SRC], build_directory=BUILD, extra_cuda_cflags=CFLAGS,
                                   verbose=False)
    return mod


def _supported(device: torch.device) -> bool:
    ok = _STATE.get(("ok", device))
    if ok is None:
        n = module().max_active_clusters()
        ok = _STATE[("ok", device)] = n >= 1
        if not ok:
            from vllm.logger import init_logger

            init_logger(__name__).warning("E22_GATE: 16-CTA cluster not schedulable (%d); using vLLM's chain", n)
    return ok


def usable(dest, message, down, gain_forget, norm_weight) -> bool:
    if not ENABLED:
        return False
    return (
        message.is_cuda
        and message.dim() == 3
        and 1 <= message.shape[1] <= 8
        and message.shape[2] == 2304
        and message.dtype == dest.dtype == torch.float32
        and message.is_contiguous()
        and tuple(dest.shape) == tuple(message.shape)
        and dest.stride(1) == 2304
        and dest.stride(2) == 1
        and down.dtype == gain_forget.dtype == norm_weight.dtype == torch.bfloat16
        and tuple(down.shape) == (message.shape[0], 64, 4608)
        and down.stride(1) == 4608
        and down.stride(2) == 1
        and tuple(gain_forget.shape) == (message.shape[0], 4608, 64)
        and gain_forget.stride(1) == 64
        and gain_forget.stride(2) == 1
        and tuple(norm_weight.shape) == (message.shape[0], 2304)
        and norm_weight.stride(1) == 1
        and down.data_ptr() % 16 == 0
        and message.data_ptr() % 16 == 0
        and dest.data_ptr() % 16 == 0
        and dest.stride(0) % 4 == 0
        and gain_forget.data_ptr() % 16 == 0
        and down.stride(0) % 8 == 0
        and gain_forget.stride(0) % 8 == 0
        and _supported(message.device)
    )


def gate_chain(dest, message, down, gain_forget, norm_weight, norm_eps: float, pdl: bool, stop: int = 0, groups: int = 0):
    """`stop` > 0 is a timing probe only (returns after phase `stop`, output undefined). `groups` 0 = automatic
    (two row groups for 4, 6 or 8 rows), else 1 or 2 (must divide the rows)."""
    return module().gate_chain(
        dest, message, down, gain_forget, norm_weight, float(norm_eps), bool(pdl), int(stop), int(groups)
    )


def module_verbose():
    """Image build: compile with the ptxas report in the build log."""
    from torch.utils.cpp_extension import load

    _STATE["mod"] = load(name="e22_gate", sources=[SRC], build_directory=BUILD, extra_cuda_cflags=CFLAGS, verbose=True)
    return _STATE["mod"]
