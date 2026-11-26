# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py, ops/linear.py, model.py, dspark.py, v1/worker/gpu/model_runner.py (Apache-2.0, Copyright the vLLM project).
# Idea from Ingine (satellitedown, Apache-2.0); no code copied.
"""E22 FP8 dense, FULL mode (E22_DENSE_FP8=2): the dense projections and the LM head hold FP8 weights ONLY.

Mode 1 (patch_fp8dense.py) keeps every bf16 dense weight beside its FP8 copy, because prefill (M > 32) still reads
bf16; that costs ~1.35 GB of KV cache. Mode 2 quantizes the allowlisted weights once, right after the model and the
drafter are loaded and before vLLM measures memory for the KV cache, and then frees the bf16 storage:

  * The allowlist is (owning module class, attribute): the target attention's `qkvr` / `wo_ud`, the drafter's
    `qkv_proj` / `kv_proj_ctx` / `o_proj` / `gate_up_proj` / `down_proj`, and the target `lm_head` (shared with the
    drafter). These are exactly the weights `ops/linear.py: linear` and the logits head read.
  * Each Parameter's data becomes a SENTINEL: a NaN-filled bf16 vector of `rows` elements viewed as the original
    shape with strides (1, 0). Row slices (attention's q/k/v sub-ranges) keep working and their storage offset is
    the first row, so a slice maps to the same rows of the FP8 codes. Any read that bypasses the FP8 routing sees
    NaN and fails loudly instead of silently using wrong weights.
  * Every dense read is routed to the codes: decode (M <= 32) through mode 1's weight-only FP8 GEMV (bf16
    activations, unchanged numerics); prefill (M > 32) through E22_FP8_PREFILL:
      - w8a8 (default): per-token dynamic FP8 activations (a Triton quant kernel) x the FP8 codes in a Triton
        GEMM on FP8 tensor cores (~2x the bf16 MMA rate), scaled by token scale x row scale. (vLLM's CUTLASS
        scaled_mm in this image has no sm_120 FP8 kernels: it falls to the sm80 path and raises.)
      - w8: a Triton GEMM that widens the codes to bf16 in registers (exact) on bf16 MMA, the same math as decode.
    The fp32-output LM head (prompt logprobs) and pre-sm_89 devices take w8.
  * The drafter's derived heads (fold, reduced vocab) are built from bf16 before quantization; refreshing them
    afterwards asserts.
Idea credit: Ingine's --dense-fp8 recipe (per-row E4M3 scales), Apache-2.0; code written fresh.
  python3 -I patch_fp8full.py      (inside the image, after patch_fp8dense.py; anchors must match exactly once)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent
NV = ROOT / "models/inkling2/nvidia"


def patch(path: Path, edits: list[tuple[str, str]], check: str) -> None:
    text = path.read_text()
    for old, new in edits:
        assert text.count(old) == 1, (path.name, old[:70])
        text = text.replace(old, new)
    assert check in text, (path.name, check)
    path.write_text(text)
    print(f"patched {path}")


# ---------------------------------------------------------------- ops/gemv.py
FULL = r'''


_E22_FP8_PREFILL = __import__("os").environ.get("E22_FP8_PREFILL", "w8a8")
assert _E22_FP8_PREFILL in ("w8a8", "w8"), f"E22_FP8_PREFILL must be w8a8 or w8, got {_E22_FP8_PREFILL!r}"
# sentinel storage data_ptr -> (codes uint8 [rows_pad, K], fp32 scales [rows_pad], sentinel, rows)
_E22_FULL: dict = {}
_E22_FULL_DONE = [False]
_E22_CUTLASS = []  # [bool] FP8 MMA available, once probed
_E22_FULL_ALLOW = {
    ("Inkling2Attention", "qkvr"),
    ("Inkling2Attention", "wo_ud"),
    ("Inkling2DraftSelfAttention", "qkv_proj"),
    ("Inkling2DraftSelfAttention", "kv_proj_ctx"),
    ("Inkling2DraftSelfAttention", "o_proj"),
    ("Inkling2DraftMLP", "gate_up_proj"),
    ("Inkling2DraftMLP", "down_proj"),
    ("Inkling2ForConditionalGeneration", "lm_head"),
}
_E22_FULL_REQUIRED = {("Inkling2Attention", "qkvr"), ("Inkling2Attention", "wo_ud"),
                      ("Inkling2ForConditionalGeneration", "lm_head")}


def e22_fp8_full_done() -> bool:
    return _E22_FULL_DONE[0]


def _e22_full_entry(weight: torch.Tensor):
    """(codes, scales, first row, rows) of a full-mode sentinel weight or a row slice of one; None otherwise."""
    if not _E22_FULL or weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.stride(1) != 0:
        return None
    hit = _E22_FULL.get(weight.untyped_storage().data_ptr())
    if hit is None:
        return None
    codes, scale, _, rows = hit
    off, n = weight.storage_offset(), weight.shape[0]
    assert weight.stride(0) == 1 and weight.shape[1] == codes.shape[1] and 0 <= off and off + n <= rows, (
        tuple(weight.shape), weight.stride(), off, rows)
    return codes, scale, off, n


def _e22_fp8_full_lookup(weight: torch.Tensor):
    """(codes, scales) rows of a full-mode weight (or slice), else None."""
    e = _e22_full_entry(weight)
    if e is None:
        return None
    codes, scale, off, n = e
    return codes[off : off + n], scale[off : off + n]


def _e22_quantize_rows(weight: torch.Tensor, pad: int):
    """E4M3 codes + fp32 per-row scales (scale = amax / 448), rows zero-padded to a multiple of `pad`."""
    rows, k = weight.shape
    rows_pad = triton.cdiv(rows, pad) * pad
    codes = torch.zeros((rows_pad, k), dtype=torch.uint8, device=weight.device)
    scale = torch.zeros(rows_pad, dtype=torch.float32, device=weight.device)
    for start in range(0, rows, 4096):  # bounded fp32 temporaries
        w = weight[start : start + 4096].float()
        s = (w.abs().amax(1) / 448.0).clamp_min(1e-30)
        scale[start : start + s.numel()] = s
        codes[start : start + s.numel()] = (w / s[:, None]).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn).view(
            torch.uint8)
        del w, s
    return codes, scale


@torch.no_grad()
def e22_fp8_finalize(*models) -> None:
    """Quantize the allowlisted dense weights of `models` and free their bf16 storage (E22_DENSE_FP8=2)."""
    import gc

    from vllm.logger import init_logger

    log = init_logger(__name__)
    assert _E22_FP8_FULL and not _E22_FULL_DONE[0]
    params, found = {}, set()
    for model in models:
        if model is None:
            continue
        for parent in model.modules():
            for attr, child in parent.named_children():
                # allowlisted by (class or base class, attribute): the loop model subclasses the base model
                keys = {(c.__name__, attr) for c in type(parent).__mro__} & _E22_FULL_ALLOW
                if not keys:
                    continue
                assert len(keys) == 1, keys
                key = keys.pop()
                p = child.weight
                assert isinstance(p, torch.nn.Parameter) and p.is_cuda and p.dtype == torch.bfloat16, key
                assert p.ndim == 2 and p.is_contiguous(), (key, tuple(p.shape), p.stride())
                assert type(child.quant_method).__name__ in ("UnquantizedLinearMethod", "UnquantizedEmbeddingMethod"), (
                    key, type(child.quant_method).__name__)
                assert not hasattr(child, "base_layer"), f"E22_DENSE_FP8=2 does not support LoRA ({key})"
                found.add(key)
                params[id(p)] = p
    missing = _E22_FULL_REQUIRED - found
    assert not missing, f"E22_DENSE_FP8=2: no {missing} in the model"
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    bf16_bytes = fp8_bytes = 0
    for p in params.values():
        rows = p.shape[0]
        codes, scale = _e22_quantize_rows(p.data, 16)
        sentinel = torch.full((rows,), float("nan"), dtype=torch.bfloat16, device=p.device).as_strided(
            tuple(p.shape), (1, 0))
        bf16_bytes += p.numel() * 2
        fp8_bytes += codes.numel() + 4 * scale.numel() + 2 * rows
        p.data = sentinel
        _E22_FULL[sentinel.untyped_storage().data_ptr()] = (codes, scale, sentinel, rows)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    freed = before - torch.cuda.memory_allocated()
    log.warning("E22_DENSE_FP8=2: %d weights (%s) now FP8 only: bf16 %.3f GB -> FP8 %.3f GB, freed %.3f GB; "
                "prefill %s", len(params), sorted(f"{a}.{b}" for a, b in found), bf16_bytes / 1e9, fp8_bytes / 1e9,
                freed / 1e9, _E22_FP8_PREFILL)
    # Invariant: the bf16 storage really went away (nothing else held a reference to it).
    assert freed >= 0.9 * (bf16_bytes - fp8_bytes), (freed, bf16_bytes, fp8_bytes)
    _E22_FULL_DONE[0] = True


@triton.jit
def _e22_mm_fp8w_kernel(
    X, W, S, B, Y, M, N, K, SX, SW, SY,
    HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GROUP * npn
    first_m = (pid // width) * GROUP
    gs = min(npm - first_m, GROUP)
    pm = first_m + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + rm[:, None].to(tl.int64) * SX + ks[None, :], (rm[:, None] < M) & (ks[None, :] < K), other=0)
        w = tl.load(W + rn[None, :].to(tl.int64) * SW + ks[:, None], (rn[None, :] < N) & (ks[:, None] < K), other=0)
        acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))
    acc *= tl.load(S + rn, rn < N, other=0)[None, :]
    if HAS_BIAS:
        acc += tl.load(B + rn, rn < N, other=0).to(tl.float32)[None, :]
    tl.store(Y + rm[:, None].to(tl.int64) * SY + rn[None, :], acc.to(Y.dtype.element_ty),
             (rm[:, None] < M) & (rn[None, :] < N))


def _e22_mm_w8(x2, codes, scale, bias, out):
    m, k = x2.shape
    n = out.shape[1]
    assert x2.stride(1) == 1 and out.stride(1) == 1 and codes.shape[1] == k and codes.stride(1) == 1
    bm, bn, bk = 128, 128, 64
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _e22_mm_fp8w_kernel[grid](x2, codes, scale, bias, out, m, n, k, x2.stride(0), codes.stride(0), out.stride(0),
                              HAS_BIAS=bias is not None, BM=bm, BN=bn, BK=bk, GROUP=8, num_warps=8, num_stages=3)
    return out


@triton.jit
def _e22_mm_fp8xx_kernel(
    X, XS, W, S, B, Y, M, N, K, SX, SW, SY,
    HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):
    # W8A8: E4M3 activations (per-token scales XS) x E4M3 weights (per-row scales S) on FP8 tensor cores.
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GROUP * npn
    first_m = (pid // width) * GROUP
    gs = min(npm - first_m, GROUP)
    pm = first_m + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + rm[:, None].to(tl.int64) * SX + ks[None, :], (rm[:, None] < M) & (ks[None, :] < K), other=0)
        w = tl.load(W + rn[None, :].to(tl.int64) * SW + ks[:, None], (rn[None, :] < N) & (ks[:, None] < K), other=0)
        acc = tl.dot(x.to(tl.float8e4nv, bitcast=True), w.to(tl.float8e4nv, bitcast=True), acc)
    acc *= tl.load(XS + rm, rm < M, other=0)[:, None] * tl.load(S + rn, rn < N, other=0)[None, :]
    if HAS_BIAS:
        acc += tl.load(B + rn, rn < N, other=0).to(tl.float32)[None, :]
    tl.store(Y + rm[:, None].to(tl.int64) * SY + rn[None, :], acc.to(Y.dtype.element_ty),
             (rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _e22_act_quant_kernel(X, Q, XS, K, SX, SQ, BLOCK: tl.constexpr):
    # Per-token dynamic E4M3: scale = amax(row) / 448 (vLLM's CUDA quant has no sm_120 image in this build).
    r = tl.program_id(0).to(tl.int64)
    ks = tl.arange(0, BLOCK)
    x = tl.load(X + r * SX + ks, ks < K, other=0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), 0) / 448.0, 1e-12)
    q = tl.clamp(x / s, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q + r * SQ + ks, q.to(tl.uint8, bitcast=True), ks < K)
    tl.store(XS + r, s)


def _e22_w8a8_ok() -> bool:
    # FP8 x FP8 MMA needs sm_89+. (This image's CUTLASS scaled_mm has no sm_120 FP8 kernels: it dispatches
    # to the sm80 path and raises, so the GEMM is Triton.)
    if not _E22_CUTLASS:
        _E22_CUTLASS.append(torch.cuda.get_device_capability() >= (8, 9))
    return _E22_CUTLASS[0]


def _e22_mm_w8a8(x2, codes, scale, bias, out):
    """out [m, n] = (per-token FP8 x) @ codes.T, scaled by x's token scales and the weight row scales."""
    m, k = x2.shape
    n = out.shape[1]
    assert codes.shape == (n, k) and codes.stride(1) == 1 and out.stride(1) == 1 and x2.stride(1) == 1, (
        codes.shape, out.shape)
    xq = torch.empty((m, k), dtype=torch.uint8, device=x2.device)
    xs = torch.empty(m, dtype=torch.float32, device=x2.device)
    _e22_act_quant_kernel[(m,)](x2, xq, xs, k, x2.stride(0), xq.stride(0), BLOCK=triton.next_power_of_2(k),
                                num_warps=8)
    bm, bn, bk = 128, 128, 64
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _e22_mm_fp8xx_kernel[grid](xq, xs, codes, scale, bias, out, m, n, k, xq.stride(0),
                               codes.stride(0), out.stride(0), HAS_BIAS=bias is not None, BM=bm, BN=bn, BK=bk,
                               GROUP=8, num_warps=8, num_stages=4)
    return out


def e22_fp8_linear(x, weight, bias=None, out_dtype=None, out=None):
    """`x @ weight.T` for a full-mode FP8 weight (or row slice): GEMV for M <= MAX_M, prefill GEMM above."""
    e = _e22_full_entry(weight)
    assert e is not None, "e22_fp8_linear needs an E22_DENSE_FP8=2 weight"
    codes, scale, off, n = e
    lead = x.shape[:-1]
    k = x.shape[-1]
    assert k == codes.shape[1] and x.dtype == torch.bfloat16, (tuple(x.shape), codes.shape, x.dtype)
    x2 = x.reshape(-1, k)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    dtype = out.dtype if out is not None else (out_dtype or x.dtype)
    if out is None and m <= MAX_M:
        return sm12x_bf16_gemv(x2, weight, bias, out_dtype=dtype).view(*lead, n)
    if m == 0:
        return torch.empty((*lead, n), dtype=dtype, device=x.device) if out is None else out
    y = out.view(m, n) if out is not None else torch.empty((m, n), dtype=dtype, device=x.device)
    if _E22_FP8_PREFILL == "w8a8" and dtype == torch.bfloat16 and _e22_w8a8_ok():
        _e22_mm_w8a8(x2.contiguous(), codes[off : off + n], scale[off : off + n], bias, y)
    else:
        _e22_mm_w8(x2, codes[off : off + n], scale[off : off + n], bias, y)
    return out if out is not None else y.view(*lead, n)
'''

gemv = NV / "ops/gemv.py"
patch(gemv, [
    ('''_E22_FP8 = __import__("os").environ.get("E22_DENSE_FP8", "0")
assert _E22_FP8 in ("0", "1"), f"E22_DENSE_FP8 must be 0 or 1, got {_E22_FP8!r}"
_E22_FP8 = _E22_FP8 == "1"
''', '''_E22_FP8 = __import__("os").environ.get("E22_DENSE_FP8", "0")
assert _E22_FP8 in ("0", "1", "2"), f"E22_DENSE_FP8 must be 0, 1 or 2, got {_E22_FP8!r}"
_E22_FP8_FULL = _E22_FP8 == "2"  # 2: FP8 weights only (patch_fp8full.py)
_E22_FP8 = _E22_FP8 in ("1", "2")
'''),
    ('''    """(uint8 E4M3 codes, fp32 row scales) for a bf16 weight, quantized on first use; None during capture."""
''', '''    """(uint8 E4M3 codes, fp32 row scales) for a bf16 weight, quantized on first use; None during capture."""
    if _E22_FP8_FULL:
        full = _e22_fp8_full_lookup(weight)
        if full is not None:
            return full
'''),
    ('''        and x.stride(-1) == weight.stride(-1) == 1
        and 0 < x.numel() // x.shape[-1] <= MAX_M
''', '''        and x.stride(-1) == 1
        and (weight.stride(-1) == 1 or _e22_full_entry(weight) is not None)
        and 0 < x.numel() // x.shape[-1] <= MAX_M
'''),
], "_E22_FP8_FULL = ")
text = gemv.read_text()
gemv.write_text(text.rstrip("\n") + FULL)

# ---------------------------------------------------------------- ops/linear.py: every dense read goes to the codes
patch(NV / "ops/linear.py", [
    ("from .gemv import sm12x_bf16_gemv, use_sm12x_bf16_gemv\n",
     "from .gemv import sm12x_bf16_gemv, use_sm12x_bf16_gemv\nfrom .gemv import _e22_full_entry, e22_fp8_linear\n"),
    ('''    batches over LOW_M_MAX_TOKENS only)."""
    if out is not None:
''', '''    batches over LOW_M_MAX_TOKENS only)."""
    if _e22_full_entry(weight) is not None:  # E22_DENSE_FP8=2: the bf16 storage is gone
        return e22_fp8_linear(x, weight, out=out)
    if out is not None:
'''),
], "e22_fp8_linear(x, weight, out=out)")

# ---------------------------------------------------------------- model.py: the logits head, every M
patch(NV / "model.py", [
    ('''    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
''', '''    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        from .ops.gemv import _e22_full_entry, e22_fp8_linear

        if _e22_full_entry(lm_head.weight) is not None:  # E22_DENSE_FP8=2
            return e22_fp8_linear(hidden_states, lm_head.weight, embedding_bias,
                                  out_dtype=self.head_dtype or hidden_states.dtype)
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
'''),
], "E22_DENSE_FP8=2")

# ---------------------------------------------------------------- dspark.py: derived heads need the bf16 head
patch(NV / "dspark.py", [
    ('''        are replaced (reload, RL weight transfer)."""
        assert self.lm_head is not None
''', '''        are replaced (reload, RL weight transfer)."""
        from .ops.gemv import e22_fp8_full_done

        assert not e22_fp8_full_done(), "E22_DENSE_FP8=2 freed the bf16 LM head; derived weights cannot be refreshed"
        assert self.lm_head is not None
'''),
], "e22_fp8_full_done()")

# ---------------------------------------------------------------- model runner: quantize before memory profiling
patch(ROOT / "v1/worker/gpu/model_runner.py", [
    ('''                    self.speculator.free_unused_weights(self.model)
        time_after_load = time.perf_counter()
''', '''                    self.speculator.free_unused_weights(self.model)
        if __import__("os").environ.get("E22_DENSE_FP8") == "2":  # E22: FP8-only dense weights, before KV sizing
            from vllm.models.inkling2.nvidia.ops.gemv import e22_fp8_finalize

            e22_fp8_finalize(self.model, getattr(self.speculator, "model", None))
        time_after_load = time.perf_counter()
'''),
], "e22_fp8_finalize(self.model")
