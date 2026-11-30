# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/moe_sm120.py (Apache-2.0, Copyright the vLLM project).
"""E22 MoE triggers (E22_MOE_TRIGGER=1): the sm_120 expert GEMMs release their dependents after their K loop.

Neither expert GEMM (`_expert_gemm`, NVFP4 layers; `_mxfp8_gemm`, MXFP8 layers) calls `gdc_launch_dependents`, so
the kernel after each one starts only when the GEMM's last CTA exits. Both of those kernels are PDL-launched:
  * after gate/up: `_situ_quantize_kernel`. Before its wait it reads the routing outputs and the weight scales.
  * after down: `_combine_kernel`, which waits first and reads nothing before.
With E22_MOE_TRIGGER=1 each GEMM CTA calls `gdc_launch_dependents` once its K loop is done, so the dependent's
launch and its reads before the wait overlap the GEMM's epilogue and last wave.
Why this is safe:
  * Every dependent still waits for the whole GEMM before it reads the GEMM's output.
  * The trigger comes after the GEMM's own wait, or with a GEMM that is not PDL-launched (E22_XPDL=0) it comes
    after the routing kernel has finished. So the routing outputs that the quantize kernel reads early are
    complete. This keeps patch 12's argument for the down GEMM's preload: by the time the down GEMM can be
    resident, every gate/up CTA has passed its wait on the router.
The math is untouched, so outputs are bit-identical.
  python3 -I 18_moe_triggers.py      (inside the image, after patches 06 and 12)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/moe_sm120.py"
TRIGGER = "    if E22_TRIG:\n        tl.extra.cuda.gdc_launch_dependents()\n"
PATCHES = [
    (
        '_E22_XPDL = int(_E22_XPDL)  # 1: PDL + first down weight tile before the wait; 2: also bulk-prefetch the rest\n',
        '_E22_XPDL = int(_E22_XPDL)  # 1: PDL + first down weight tile before the wait; 2: also bulk-prefetch the rest\n'
        '_E22_MOE_TRIGGER = __import__("os").environ.get("E22_MOE_TRIGGER", "0")\n'
        'assert _E22_MOE_TRIGGER in ("0", "1"), f"E22_MOE_TRIGGER must be 0 or 1, got {_E22_MOE_TRIGGER!r}"\n'
        'E22_TRIG = tl.constexpr(_E22_MOE_TRIGGER == "1")  # Triton kernels may only read constexpr globals\n',
    ),
    # NVFP4: after the K loop, before the scales and the store
    (
        "    acc *= tl.load(ExpertScale + expert)\n    acc *= tl.load(RowScale + rows, valid, other=0)[:, None]\n",
        TRIGGER + "    acc *= tl.load(ExpertScale + expert)\n    acc *= tl.load(RowScale + rows, valid, other=0)[:, None]\n",
    ),
    # MXFP8: the same place
    (
        "    acc = acc * tl.load(ExpertScale + expert)\n",
        TRIGGER + "    acc = acc * tl.load(ExpertScale + expert)\n",
    ),
]
text = PATH.read_text()
for old, new in PATCHES:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once in {PATH}: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_MOE_TRIGGER)")
