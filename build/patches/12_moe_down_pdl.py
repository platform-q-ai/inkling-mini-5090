# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/moe_sm120.py (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 phase 4: PDL for the SM120 NVFP4 expert GEMMs (E22_XPDL=1); off by default.

`moe_sm120.py::_expert_gemm` is launched without PDL, so neither MoE GEMM overlaps its predecessor (profile: raw ==
exclusive). With E22_XPDL=1 both GEMMs are PDL launches:
  * gate/up (projection 0): waits at entry. Its expert tiles come from the router, its predecessor.
  * down (projection 1): reads its tile, loads its first weight K-tile (and scales) into registers, and issues a
    bulk L2 prefetch of the rest of its weight columns, all BEFORE `griddepcontrol.wait`. Only the activations
    (from the quantize kernel, its predecessor) are read after the wait.
    Why the tiles are ready: the down GEMM can only be resident once the quantize kernel has started; that one
    launches when the gate/up GEMM exits, and every gate/up CTA waits on the router before exiting. So the
    router's `Tiles` are complete.
E22_XPDL=2 also bulk-prefetches the rest of the down weight columns into L2 before the wait (measured: it slows
the concurrent quantize kernel by ~2.4 us, eating the gain). The accumulation is the same `dot_scaled` sequence (k = 0 first), so outputs are bit-identical.
Idea credit: Ingine's PDL prefetch of the first w2 tiles in its MoE down GEMM (moe.cu, Apache-2.0); code fresh.
  python3 -I patch_xpdl.py      (inside the image)
"""
from pathlib import Path

import vllm

D = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops"
path = D / "moe_sm120.py"
text = path.read_text()


def rep(old: str, new: str) -> None:
    global text
    assert text.count(old) == 1, old[:80]
    text = text.replace(old, new)


rep('''_E22_MOE_TILES = _E22_MOE_TILES == "1"
''', '''_E22_MOE_TILES = _E22_MOE_TILES == "1"
_E22_XPDL = __import__("os").environ.get("E22_XPDL", "0")
assert _E22_XPDL in ("0", "1", "2"), f"E22_XPDL must be 0, 1 or 2, got {_E22_XPDL!r}"
_E22_XPDL = int(_E22_XPDL)  # 1: PDL + first down weight tile before the wait; 2: also bulk-prefetch the rest
''')
rep('''    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + MAX_CTAS + tile)
    rows = tile * TILE + tl.program_id(1) * BM + tl.arange(0, BM)
    valid = rows < tl.minimum(row_end, (tile + 1) * TILE)
    cols = tl.program_id(2) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(tl.cdiv(K, BK)):
''', '''    BK: tl.constexpr,
    PDL_WAIT: tl.constexpr = False,
    PRELOAD: tl.constexpr = 0,
):
    # E22_XPDL: PDL_WAIT waits at entry (the tiles come from the predecessor); PRELOAD (down GEMM) reads the tiles
    # and its first weight K-tile before the wait (see patch_xpdl.py for why the tiles are complete by then).
    if PDL_WAIT:
        tl.extra.cuda.gdc_wait()
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + MAX_CTAS + tile)
    rows = tile * TILE + tl.program_id(1) * BM + tl.arange(0, BM)
    valid = rows < tl.minimum(row_end, (tile + 1) * TILE)
    cols = tl.program_id(2) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    k_first = 0
    if PRELOAD > 0:
        tl.static_assert(not PDL_WAIT)
        tl.static_assert((K // 2) % 16 == 0)
        # E22_XPDL=2: the rest of this program's weight columns -> L2 (contiguous K // 2 bytes per column)
        if PRELOAD == 2:
          tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; "
            "@p cp.async.bulk.prefetch.L2.global [$1], $3; mov.b32 $0, 0; }",
            "=r,l,r,r",
            [Weight + (expert * N + cols) * (K // 2), (cols < N).to(tl.int32), (K // 2) + 0 * cols],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
          )
        packed0 = tl.arange(0, BK // 2)
        groups0 = tl.arange(0, BK // 16)
        w0 = tl.load(
            Weight + (expert * N + cols[None, :]) * (K // 2) + packed0[:, None],
            (cols[None, :] < N) & (packed0[:, None] < K // 2),
            other=0,
        )
        w_scale0 = tl.load(
            WeightScale + (expert * N + cols[:, None]) * (K // 16) + groups0[None, :],
            (cols[:, None] < N) & (groups0[None, :] < K // 16),
            other=0.0,
        )
        tl.extra.cuda.gdc_wait()
        a0 = tl.load(
            Act + rows[:, None].to(tl.int64) * (K // 2) + packed0[None, :],
            valid[:, None] & (packed0[None, :] < K // 2),
            other=0,
        )
        a_scale0 = tl.load(
            ActScale + _scale_offsets(rows[:, None], groups0[None, :], K // 16, TILE),
            valid[:, None] & (groups0[None, :] < K // 16),
            other=0.0,
        )
        acc = tl.dot_scaled(a0, a_scale0, "e2m1", w0, w_scale0, "e2m1", acc)
        k_first = 1
    for k in range(k_first, tl.cdiv(K, BK)):
''')
rep('''    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    _expert_gemm[''', '''    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    assert projection in (0, 1), projection
    _expert_gemm[''')
rep('''        BK=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out''', '''        BK=block_k,
        PDL_WAIT=_E22_XPDL > 0 and projection == 0,
        PRELOAD=_E22_XPDL if projection == 1 else 0,
        num_warps=num_warps,
        num_stages=num_stages,
        launch_pdl=_E22_XPDL > 0,
    )
    return out''')
rep('''    """Multiply quantized expert rows, returning bf16 `[plan.rows, N]`."""
    del projection
''', '''    """Multiply quantized expert rows, returning bf16 `[plan.rows, N]`."""
''')
path.write_text(text)
print("patched", path)
