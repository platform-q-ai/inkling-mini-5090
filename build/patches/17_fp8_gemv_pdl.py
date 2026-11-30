# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 FP8 GEMV PDL (E22_FP8_PDL=1): patch 05's PDL launch and L2 weight prefetch for patch 07's FP8 decode GEMV.

Patch 05 PDL-launches the bf16 low-M GEMV (`_gemv_kernel`): it prefetches its weight tile into L2, waits for its
predecessor, then lets its dependents start, and the small kernels before it release their dependents early so the
prefetch overlaps them. Patch 07's FP8 GEMV (`_e22_gemv_fp8_kernel`, every decode dense projection, the drafter's
layers and the LM head under E22_DENSE_FP8=1/2) returns before `_gemv_kernel` and is launched without PDL. So in the
shipped mode 2 none of that overlap happens, and the early releases before it are wasted.

This gives the FP8 kernel the same three steps. The prefetch stride is 128 elements (one 128-byte line of 1-byte
codes), and the size limit counts 1 byte per weight. The call site is the same `sm12x_bf16_gemv`, so the
predecessors and dependents are the ones patch 05's safety rule already covers: before its wait the kernel reads
only the static FP8 codes. The dot product is unchanged, so outputs are bit-identical. Active only with E22B_PDL=1.
  python3 -I 17_fp8_gemv_pdl.py      (inside the image, after patches 05, 07, 08 and 15)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/gemv.py"
PATCHES = [
    (
        "_PF_MAX_BYTES = 48 << 20\n",
        "_PF_MAX_BYTES = 48 << 20\n"
        "_E22_FP8_PDL = __import__(\"os\").environ.get(\"E22_FP8_PDL\", \"0\")\n"
        "assert _E22_FP8_PDL in (\"0\", \"1\"), f\"E22_FP8_PDL must be 0 or 1, got {_E22_FP8_PDL!r}\"\n"
        "_E22_FP8_PDL = _E22_FP8_PDL == \"1\" and _E22B_PDL\n",
    ),
    (
        "    BN: tl.constexpr,\n    BK: tl.constexpr,\n    MP: tl.constexpr,\n):\n"
        "    pid = tl.program_id(0)\n    cols = pid * BN + tl.arange(0, BN)\n    rows = tl.arange(0, MP)\n"
        "    acc = tl.zeros((MP, BN), tl.float32)\n",
        "    BN: tl.constexpr,\n    BK: tl.constexpr,\n    MP: tl.constexpr,\n"
        "    PF: tl.constexpr = 0,\n    USE_PDL: tl.constexpr = False,\n):\n"
        "    pid = tl.program_id(0)\n    cols = pid * BN + tl.arange(0, BN)\n"
        "    if PF > 0:\n"
        "        # E22_FP8_PDL: this program's FP8 weight tile -> L2 (one 128-byte line = 128 codes) while the\n"
        "        # predecessor still runs; the codes are static, so this is safe before the wait.\n"
        "        lines = tl.arange(0, PF) * 128\n"
        "        tl.inline_asm_elementwise(\n"
        "            \"{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }\",\n"
        "            \"=r,l,r\",\n"
        "            [\n"
        "                W + cols[:, None].to(tl.int64) * SW + lines[None, :],\n"
        "                ((cols[:, None] < N) & (lines[None, :] < K)).to(tl.int32),\n"
        "            ],\n"
        "            dtype=tl.int32,\n"
        "            is_pure=False,\n"
        "            pack=1,\n"
        "        )\n"
        "    if USE_PDL:\n"
        "        tl.extra.cuda.gdc_wait()\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n"
        "    rows = tl.arange(0, MP)\n"
        "    acc = tl.zeros((MP, BN), tl.float32)\n",
    ),
    (
        "                MP=16 if m <= 16 else 32,\n"
        "                num_warps=warps,\n"
        "                num_stages=stages,\n"
        "            )\n"
        "            return out.view(*lead, n)\n",
        "                MP=16 if m <= 16 else 32,\n"
        "                PF=(\n"
        "                    triton.next_power_of_2(triton.cdiv(k, 128))\n"
        "                    if _E22_FP8_PDL and q[0].stride(1) == 1 and n * k <= _PF_MAX_BYTES\n"
        "                    else 0\n"
        "                ),\n"
        "                USE_PDL=_E22_FP8_PDL,\n"
        "                num_warps=warps,\n"
        "                num_stages=stages,\n"
        "                launch_pdl=_E22_FP8_PDL,\n"
        "            )\n"
        "            return out.view(*lead, n)\n",
    ),
]
text = PATH.read_text()
assert text.count("def _e22_gemv_fp8_kernel(") == 1, "patch 07 first"
for old, new in PATCHES:
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once in {PATH}: {old[:60]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_FP8_PDL)")
