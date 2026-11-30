# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py (Apache-2.0, Copyright the vLLM project).
"""E22 FP8 decode GEMVs under PDL (E22_FP8_PDL=1, patch 17): bounded weight prefetch, late trigger kept.

Patch 17's PDL launch of the FP8 GEMVs measured neutral. Three reasons (Gemini Neon review round 6):
- it L2-prefetched each program's whole weight rows before the wait (up to ~29 MB per launch, thrashing L2 while
  the predecessor ran), where the bounded prefetches of E22_SPLITK_PF / E22_ATTN_PREFETCH won;
- under PDL the kernels released their dependents right after the wait, which disabled patch 33's late trigger
  (E22_FP8_LATE_TRIGGER: release them only for the last two K steps);
- the fused q/k/v GEMV (`_e22_gemv3_fp8_kernel`) had no prefetch at all.
With this patch: E22_FP8_PDL_LINES=N (N > 0) caps the prefetch at the first N 128-byte lines of each weight row
(N = 2: the first K tile at BK = 256), the fused q/k/v GEMV prefetches the same way, and with E22_FP8_LATE_TRIGGER
the trigger stays late under PDL too (always after the wait). Without E22_FP8_PDL nothing changes. Prefetches and
trigger placement change no values: bit-identical.
  python3 -I 44_fp8_pdl_lines.py      (inside the image)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/gemv.py"
PREFETCH3 = """    if PF > 0:  # E22_FP8_PDL_LINES: the first PF lines of this program's static weight rows -> L2
        lines = tl.arange(0, PF) * 128
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
            "=r,l,r",
            [
                Wb + cols[:, None].to(tl.int64) * SW + lines[None, :],
                ((cols[:, None] < N) & (lines[None, :] < K)).to(tl.int32),
            ],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
"""
EDITS = [
    (  # both kernels: under PDL with the late trigger, release dependents only in the last K steps
        "    if USE_PDL:\n        tl.extra.cuda.gdc_wait()\n        tl.extra.cuda.gdc_launch_dependents()\n"
        "    rows = tl.arange(0, MP)\n",
        "    if USE_PDL:\n        tl.extra.cuda.gdc_wait()\n"
        "        if not _E22_FP8_LATE:\n            tl.extra.cuda.gdc_launch_dependents()\n"
        "    rows = tl.arange(0, MP)\n",
        ("_e22_gemv_fp8_kernel", "_e22_gemv3_fp8_kernel"),
    ),
    (
        "        if _E22_FP8_LATE and not USE_PDL and k0 + 2 * BK >= K:\n",
        "        if _E22_FP8_LATE and k0 + 2 * BK >= K:  # after the wait when PDL-launched\n",
        ("_e22_gemv_fp8_kernel", "_e22_gemv3_fp8_kernel"),
    ),
    (
        "    USE_PDL: tl.constexpr = False,\n):\n    # Segment s = 0, 1, 2",
        "    USE_PDL: tl.constexpr = False,\n    PF: tl.constexpr = 0,\n):\n    # Segment s = 0, 1, 2",
        1,
    ),
    (
        "    cols = lp * BN + tl.arange(0, BN)\n",
        "    cols = lp * BN + tl.arange(0, BN)\n" + PREFETCH3,
        ("_e22_gemv3_fp8_kernel",),
    ),
    (
        "        MP=16 if m <= 16 else 32,\n        USE_PDL=_E22_FP8_PDL,\n        num_warps=warps,\n",
        "        MP=16 if m <= 16 else 32,\n        USE_PDL=_E22_FP8_PDL,\n"
        "        PF=min(_E22_PDL_LINES, triton.next_power_of_2(triton.cdiv(k, 128))) if _E22_FP8_PDL else 0,\n"
        "        num_warps=warps,\n",
        1,
    ),
    (
        "                    triton.next_power_of_2(triton.cdiv(k, 128))\n"
        "                    if _E22_FP8_PDL and q[0].stride(1) == 1 and n * k <= _PF_MAX_BYTES\n",
        "                    (min(_E22_PDL_LINES, triton.next_power_of_2(triton.cdiv(k, 128))) if _E22_PDL_LINES\n"
        "                     else triton.next_power_of_2(triton.cdiv(k, 128)))\n"
        "                    if _E22_FP8_PDL and q[0].stride(1) == 1 and n * k <= _PF_MAX_BYTES\n",
        1,
    ),
    (
        "_PF_MAX_BYTES = 48 << 20\n",
        "_PF_MAX_BYTES = 48 << 20\n"
        "# E22_FP8_PDL_LINES=N (patch 44): prefetch only the first N 128-byte lines per weight row (0: patch 17's rows).\n"
        "_E22_PDL_LINES = int(__import__(\"os\").environ.get(\"E22_FP8_PDL_LINES\", \"0\"))\n"
        "assert _E22_PDL_LINES in (0, 1, 2, 4, 8), f\"E22_FP8_PDL_LINES must be 0, 1, 2, 4 or 8, got {_E22_PDL_LINES}\"\n",
        1,
    ),
]


def body(text: str, kernel: str) -> tuple[int, int]:
    """[start, end) of `kernel`'s definition (up to the next top-level def / decorator)."""
    start = text.index(f"\ndef {kernel}(")
    ends = [i for i in (text.find("\n@triton.jit", start + 1), text.find("\ndef ", start + 1)) if i > 0]
    return start, min(ends)


text = PATH.read_text()
for old, new, n in EDITS:
    if isinstance(n, tuple):  # once inside each named kernel only
        for kernel in n:
            a, b = body(text, kernel)
            if text[a:b].count(old) != 1:
                raise SystemExit(f"{kernel}: anchor found {text[a:b].count(old)} times: {old[:70]!r}")
            text = text[:a] + text[a:b].replace(old, new) + text[b:]
        continue
    if text.count(old) != n:
        raise SystemExit(f"anchor found {text.count(old)} times, expected {n}: {old[:70]!r}")
    text = text.replace(old, new)
PATH.write_text(text)
print(f"patched {PATH} (E22_FP8_PDL_LINES)")
