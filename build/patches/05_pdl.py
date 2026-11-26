# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py, ops/attn_res.py, ops/sconv.py, attention.py, ops/attention_sm90.py (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 track B: programmatic-dependent-launch (PDL) weight prefetch for the SM120 low-M GEMV (inside the image).

  python3 -I patch_pdl.py      (copy flags.py -> ops/e22b_flags.py first)
No math changes: outputs must be bit-identical to the unpatched image (the gate checks that).

Why: on SM120 vLLM's dense projections run on ops/gemv.py's Triton kernel, which is launched without PDL: it starts
after its predecessor has finished and nothing overlaps its DRAM-bound weight read (the SM100 path uses FlashInfer's
PDL GEMM). The small latency-bound kernels around it (AttnRes mix, conv, gates, attention prologue/decode) leave
DRAM idle. With E22B_PDL the GEMV issues L2 prefetches for its weight tile, then waits for its predecessor, then
lets its dependents start. With E22B_PDL_CHAIN the small kernels in front of a GEMV let their dependents start before
their own wait, so the prefetch overlaps the whole chain back to the previous weight reader.

Safety rule for every "start dependents before my own wait" added here: the dependent's code before ITS wait may only
read data that is static within the step (weights, conv/KV cache rows of earlier steps, step metadata) or that was
complete before the first kernel of the chain started:
  _sconv_kernel            -> dependent _attn_res_row_kernel (waits first) / anything in plain `forward` use
  _attn_res_row_kernel     -> dependents: GEMV (weight prefetch), _fused_route_kernel (router weights, bias, bounds),
                              pair/partial/tail of the gate chain (wait first), another AttnRes (waits first)
  _rel_attention_kernel    -> now PDL-launched with wait first; dependent _rel_decode_combine_kernel reads gate/sink
                              before its wait: both are outputs of the q/gate projections, complete before the
                              prologue (the chain's head, which waits before it launches dependents) started
  _rel_decode_combine_kernel -> dependent: the output-projection GEMV (weight prefetch)
(ingine uses the same mechanism: weight loads issued before griddepcontrol.wait; idea only, no code copied.)
"""
from pathlib import Path

import vllm

D = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops"
assert (D / "e22b_flags.py").is_file(), "copy flags.py to ops/e22b_flags.py first"
FLAGS = "from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL as _E22B_PDL\n" \
        "from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL_CHAIN as _E22B_PDL_CHAIN_PY\n" \
        "from vllm.models.inkling2.nvidia.ops.e22b_flags import PDL_CHAIN_CX as _E22B_PDL_CHAIN\n"
EARLY = "    if _E22B_PDL_CHAIN:\n        tl.extra.cuda.gdc_launch_dependents()\n"
PATCHES = [
    # --- GEMV: prefetch, wait, launch dependents ---
    ("gemv.py", "_BN, _BK = 32, 256\n",
     "_BN, _BK = 32, 256\n" + FLAGS +
     "# Prefetch only matrices that fit L2 with room to spare (not the 0.9 GB head).\n"
     "_PF_MAX_BYTES = 48 << 20\n"),
    ("gemv.py",
     "    MP: tl.constexpr,\n):\n    pid = tl.program_id(0)\n    cols = pid * BN + tl.arange(0, BN)\n",
     "    MP: tl.constexpr,\n    PF: tl.constexpr = 0,\n    USE_PDL: tl.constexpr = False,\n):\n"
     "    pid = tl.program_id(0)\n    cols = pid * BN + tl.arange(0, BN)\n"
     "    if PF > 0:\n"
     "        # E22 track B: pull this program's weight tile into L2 (one 128-byte line per element) while the\n"
     "        # predecessor still runs; weights are static, so this is safe before the wait.\n"
     "        lines = tl.arange(0, PF) * 64\n"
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
     "        tl.extra.cuda.gdc_launch_dependents()\n"),
    ("gemv.py",
     "            MP=16,\n            num_warps=4,\n        )\n",
     "            MP=16,\n"
     "            PF=(\n"
     "                triton.next_power_of_2(triton.cdiv(k, 64))\n"
     "                if _E22B_PDL and weight.stride(1) == 1 and 2 * n * k <= _PF_MAX_BYTES\n"
     "                else 0\n"
     "            ),\n"
     "            USE_PDL=_E22B_PDL,\n"
     "            num_warps=4,\n"
     "            launch_pdl=_E22B_PDL,\n"
     "        )\n"),
    # --- small kernels: let dependents start before the own wait ---
    ("attn_res.py", "from vllm.triton_utils import tl, tldevice, triton\n",
     "from vllm.triton_utils import tl, tldevice, triton\n" + FLAGS),
    ("attn_res.py",
     "    BLOCK_A: tl.constexpr,\n    BLOCK_B: tl.constexpr,\n):\n    tl.extra.cuda.gdc_wait()\n",
     "    BLOCK_A: tl.constexpr,\n    BLOCK_B: tl.constexpr,\n):\n" + EARLY + "    tl.extra.cuda.gdc_wait()\n"),
    ("sconv.py", "from vllm.triton_utils import tl, triton\n",
     "from vllm.triton_utils import tl, triton\n" + FLAGS),
    ("sconv.py",
     "    first = tl.program_id(0) * BT\n    tile_reads_cache = True\n",
     EARLY + "    first = tl.program_id(0) * BT\n    tile_reads_cache = True\n"),
    ("attention.py", "_bw = gl.nvidia.blackwell\n", "_bw = gl.nvidia.blackwell\n" + FLAGS),
    ("attention.py",
     "    row = tl.program_id(0).to(tl.int64)\n    head = tl.program_id(1)\n"
     "    offs_d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)\n    if GATED:\n",
     EARLY + "    row = tl.program_id(0).to(tl.int64)\n    head = tl.program_id(1)\n"
     "    offs_d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)\n    if GATED:\n"),
    ("attention_sm90.py", "from vllm.triton_utils import tl, triton\n",
     "from vllm.triton_utils import tl, triton\n" + FLAGS),
    ("attention_sm90.py",
     "    TOKENS: tl.constexpr = BLOCK_M // G\n    E_PAD: tl.constexpr = E + 256\n",
     "    if _E22B_PDL_CHAIN:\n"
     "        # E22 track B: PDL-launched; the K/V rows of this step come from the prologue, so wait for it.\n"
     "        tl.extra.cuda.gdc_launch_dependents()\n"
     "        tl.extra.cuda.gdc_wait()\n"
     "    TOKENS: tl.constexpr = BLOCK_M // G\n    E_PAD: tl.constexpr = E + 256\n"),
    ("attention_sm90.py",
     "        num_warps=8 if block_m >= 128 else 4,\n        num_stages=2,\n    )\n",
     "        num_warps=8 if block_m >= 128 else 4,\n        num_stages=2,\n"
     "        launch_pdl=_E22B_PDL_CHAIN_PY,\n    )\n"),
]
for name, old, new in PATCHES:
    path = D / name
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once in {path}: {old[:60]!r}")
    path.write_text(text.replace(old, new))
    print(f"patched {name}: {old.strip().splitlines()[0][:50]!r}")
