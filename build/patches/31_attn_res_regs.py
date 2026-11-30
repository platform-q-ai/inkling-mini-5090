# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/attn_res.py (Apache-2.0, Copyright the vLLM project).
"""E22 AttnRes row kernel: sources kept in registers, more loads before the PDL wait (E22_AR_REGS=1).

`_attn_res_row_kernel` (99 launches per decode step after patches 27-28) reads each source twice: once to score
it, once to mix it. Each program holds a row as 9 elements per thread (8 warps, D = 2304), so the Mini's sources
(at most 4 stack blocks + the last) fit in registers. With E22_AR_REGS=1 (needs E22_AR_PREWAIT=1):
  - the mix pass reuses the scored sources for n < 4 and the last source, instead of loading them again;
  - the static RMSNorm weight and, with an addend (the attention-side mixes), the `Last` partial are loaded
    before the PDL wait. `Last` is then the layer's partial block, written before its projections like the stack
    blocks (see patch 27). Only the predecessor's conv output is loaded after the wait.
Same values, same operations in the same order, so outputs are bit-identical. Suggested by Gemini Neon review
round 4.
  python3 -I 31_attn_res_regs.py      (inside the image, after 27_prewait.py)
"""
from pathlib import Path

import vllm

PATH = Path(vllm.__file__).parent / "models/inkling2/nvidia/ops/attn_res.py"
OLD = """    logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        if _E22_AR_PREWAIT and n == N_STACK:
            tl.extra.cuda.gdc_wait()  # the stored sources are scored; the last comes from the predecessor
        xa = _load_source(*src, da, mask_a, n, N_STACK, HAS_ADDEND)
        xb = _load_source(*src, db, mask_b, n, N_STACK, HAS_ADDEND)
        rstd = rsqrt(tl.fma(tl.sum(xa * xa) + tl.sum(xb * xb), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        dot = tl.sum(qa * xa) + tl.sum(qb * xb)
        logits = tl.where(n_idx == n, dot * rstd, logits)

    probs = tldevice.exp(logits - tl.max(logits))
    inv_sum = tl.div_rn(1.0, tl.sum(probs))
    if NORMALIZE:
        probs = probs * inv_rms

    acc_a = tl.zeros((BLOCK_A,), tl.float32)
    acc_b = tl.zeros((BLOCK_B,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        p = tl.sum(tl.where(n_idx == n, probs, 0.0))
        xa = _load_source(*src, da, mask_a, n, N_STACK, HAS_ADDEND)
        xb = _load_source(*src, db, mask_b, n, N_STACK, HAS_ADDEND)
        acc_a = tl.fma(p, xa, acc_a)
        acc_b = tl.fma(p, xb, acc_b)
    acc_a = acc_a * inv_sum
    acc_b = acc_b * inv_sum
    out = Out + tl.program_id(0).to(tl.int64) * T * D + row_off
    if APPLY_NORM:
        sum_sq = tl.sum(acc_a * acc_a) + tl.sum(acc_b * acc_b)
        out_rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
        wa = tl.load(NormW + q_off + da, mask_a, other=0).to(tl.float32)
        wb = tl.load(NormW + q_off + db, mask_b, other=0).to(tl.float32)
        acc_a = acc_a * out_rstd * wa
        acc_b = acc_b * out_rstd * wb
"""
NEW_REGS = """    wa = tl.zeros((BLOCK_A,), tl.float32)
    wb = tl.zeros((BLOCK_B,), tl.float32)
    if APPLY_NORM:  # static
        wa = tl.load(NormW + q_off + da, mask_a, other=0).to(tl.float32)
        wb = tl.load(NormW + q_off + db, mask_b, other=0).to(tl.float32)
    la = tl.zeros((BLOCK_A,), tl.float32)
    lb = tl.zeros((BLOCK_B,), tl.float32)
    if HAS_ADDEND:  # the partial block, written before the layer's projections
        la = tl.load(Last + row_off + da, mask_a, other=0).to(tl.float32)
        lb = tl.load(Last + row_off + db, mask_b, other=0).to(tl.float32)
    c0a = tl.zeros((BLOCK_A,), tl.float32)
    c0b = tl.zeros((BLOCK_B,), tl.float32)
    c1a = tl.zeros((BLOCK_A,), tl.float32)
    c1b = tl.zeros((BLOCK_B,), tl.float32)
    c2a = tl.zeros((BLOCK_A,), tl.float32)
    c2b = tl.zeros((BLOCK_B,), tl.float32)
    c3a = tl.zeros((BLOCK_A,), tl.float32)
    c3b = tl.zeros((BLOCK_B,), tl.float32)
    cla = tl.zeros((BLOCK_A,), tl.float32)
    clb = tl.zeros((BLOCK_B,), tl.float32)
    logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        if n == N_STACK:
            if _E22_AR_PREWAIT:
                tl.extra.cuda.gdc_wait()  # only the predecessor's conv output is left
            if HAS_ADDEND:
                xa = la + tl.load(Addend + row_off + da, mask_a, other=0).to(tl.float32)
                xb = lb + tl.load(Addend + row_off + db, mask_b, other=0).to(tl.float32)
            else:
                xa = tl.load(Last + row_off + da, mask_a, other=0).to(tl.float32)
                xb = tl.load(Last + row_off + db, mask_b, other=0).to(tl.float32)
        else:
            xa = _load_source(*src, da, mask_a, n, N_STACK, HAS_ADDEND)
            xb = _load_source(*src, db, mask_b, n, N_STACK, HAS_ADDEND)
        rstd = rsqrt(tl.fma(tl.sum(xa * xa) + tl.sum(xb * xb), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        dot = tl.sum(qa * xa) + tl.sum(qb * xb)
        logits = tl.where(n_idx == n, dot * rstd, logits)
        if n == N_STACK:
            cla = xa
            clb = xb
        elif n == 0:
            c0a = xa
            c0b = xb
        elif n == 1:
            c1a = xa
            c1b = xb
        elif n == 2:
            c2a = xa
            c2b = xb
        elif n == 3:
            c3a = xa
            c3b = xb

    probs = tldevice.exp(logits - tl.max(logits))
    inv_sum = tl.div_rn(1.0, tl.sum(probs))
    if NORMALIZE:
        probs = probs * inv_rms

    acc_a = tl.zeros((BLOCK_A,), tl.float32)
    acc_b = tl.zeros((BLOCK_B,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        p = tl.sum(tl.where(n_idx == n, probs, 0.0))
        if n == N_STACK:
            xa = cla
            xb = clb
        elif n == 0:
            xa = c0a
            xb = c0b
        elif n == 1:
            xa = c1a
            xb = c1b
        elif n == 2:
            xa = c2a
            xb = c2b
        elif n == 3:
            xa = c3a
            xb = c3b
        else:
            xa = _load_source(*src, da, mask_a, n, N_STACK, HAS_ADDEND)
            xb = _load_source(*src, db, mask_b, n, N_STACK, HAS_ADDEND)
        acc_a = tl.fma(p, xa, acc_a)
        acc_b = tl.fma(p, xb, acc_b)
    acc_a = acc_a * inv_sum
    acc_b = acc_b * inv_sum
    out = Out + tl.program_id(0).to(tl.int64) * T * D + row_off
    if APPLY_NORM:
        sum_sq = tl.sum(acc_a * acc_a) + tl.sum(acc_b * acc_b)
        out_rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
        acc_a = acc_a * out_rstd * wa
        acc_b = acc_b * out_rstd * wb
"""
BODY = "    if _E22_AR_REGS:\n{}    else:\n{}".format(
    "".join("    " + l + "\n" if l else "\n" for l in NEW_REGS.rstrip("\n").split("\n")),
    "".join("    " + l + "\n" if l else "\n" for l in OLD.rstrip("\n").split("\n")),
)
# Store and return follow at the original indentation; `out`, `acc_a`, `acc_b` are defined in both branches.
FLAG_ANCHOR = '_E22_AR_PREWAIT = tl.constexpr(_E22_AR_PREWAIT == "1")\n'
FLAG = (
    '_E22_AR_REGS = __import__("os").environ.get("E22_AR_REGS", "0")\n'
    'assert _E22_AR_REGS in ("0", "1"), f"E22_AR_REGS must be 0 or 1, got {_E22_AR_REGS!r}"\n'
    '_E22_AR_REGS = tl.constexpr(_E22_AR_REGS == "1")\n'
)
text = PATH.read_text()
for old in (OLD, FLAG_ANCHOR):
    if text.count(old) != 1:
        raise SystemExit(f"attn_res.py: anchor not found exactly once: {old[:60]!r}")
text = text.replace(OLD, BODY).replace(FLAG_ANCHOR, FLAG_ANCHOR + FLAG)
PATH.write_text(text)
print(f"patched {PATH} (E22_AR_REGS)")
