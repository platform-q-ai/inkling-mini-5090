# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM model_executor/models/qwen3_dflash2.py and v1/worker/gpu/spec_decode/dflash2/speculator.py
# (after patches 55 and 60).
"""E22 DFlash 2 grouped-conv finish fused with the residual add + RMSNorm after it (E22_DFLASH_CONV_NORM=1).

Each DFlash 2 layer ends its attention and its MLP with a grouped convolution (`finish`: per channel, up to `taps`
earlier rows of the block times base + per-group delta coefficients), and the next op is always a residual add +
RMSNorm: the post-attention norm, the next layer's input norm, or the final norm. With E22_DFLASH_CONV_NORM=1 each
pair is one Triton row kernel (10 per step instead of 20): the convolution exactly as `_dflash2_grouped_conv_kernel`
(fp32, rounded to bf16 as its output), then patch 55's add + RMSNorm (fp32 sum, bf16 residual out, normalized value
rounded to bf16 before the weight). Same operations in the same order: the drafts are unchanged. Each layer's MLP
finish is handed to the next layer's input norm (or the final norm): every forward of the model sets each
hand-off before the next layer reads it, and a hand-off whose row count does not match raises. Anything the
kernel does not cover (not bf16, strides, a norm without weight) runs the stock finish then the norm.
Greedy 1x4 short 1.6462 -> 1.6440 s/stream, same output hashes.
  python3 -I 62_dflash_conv_norm.py      (inside the image, after 55 and 60)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent
HELPERS = '''

@triton.jit
def _e22_round_bf16(x):
    # fp32 -> bf16 -> fp32 (nearest even) on the bits, so the compiler cannot fold the rounding away and contract
    # the residual add into the convolution's last multiply (the unfused path rounds in memory).
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e22_conv_res_rms_kernel(X, D, B, R, W, Y, RO, sx, sdr, sdt, sbt, sr, sy, sro, H, EPS,
                             BLOCK_SIZE: tl.constexpr, GROUP_SIZE: tl.constexpr, TAPS: tl.constexpr,
                             WRITE_RES: tl.constexpr, BLOCK: tl.constexpr):
    # E22_DFLASH_CONV_NORM (patch 62): _dflash2_grouped_conv_kernel's row, then _e22_rms_kernel with HAS_RES.
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < H
    g = c // GROUP_SIZE
    pos = row % BLOCK_SIZE
    drow = D + row * sdr
    acc = (tl.load(B + c, mask=m, other=0.0).to(tl.float32)
           + tl.load(drow + g, mask=m, other=0.0).to(tl.float32)) * tl.load(X + row * sx + c, mask=m,
                                                                           other=0.0).to(tl.float32)
    for t in tl.static_range(1, TAPS):
        tm = m & (pos >= t)
        cf = tl.load(B + t * sbt + c, mask=tm, other=0.0).to(tl.float32) + tl.load(
            drow + t * sdt + g, mask=tm, other=0.0).to(tl.float32)
        acc += cf * tl.load(X + (row - t) * sx + c, mask=tm, other=0.0).to(tl.float32)
    rows64 = row.to(tl.int64)
    h = _e22_round_bf16(acc) + tl.load(R + rows64 * sr + c, m, other=0.0).to(tl.float32)
    if WRITE_RES:
        tl.store(RO + rows64 * sro + c, h.to(tl.bfloat16), m)
    var = tl.sum(h * h, 0) / H
    y = (h * tl.math.rsqrt(var + EPS)).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + c, m, other=0.0).to(tl.float32)
    tl.store(Y + rows64 * sy + c, (y * w).to(tl.bfloat16), m)


def _e22_finish_norm(conv, x, coeff, residual, norm, write_res=True):
    """norm(conv.finish(x, coeff), residual) -> (normed, new residual), fused when the kernel covers it."""
    w = getattr(norm, "weight", None)
    base = conv.base_kernel[1]
    rows = x.shape[0] if x.dim() == 2 else -1
    if coeff.shape[0] != rows:  # a hand-off from another forward: never convolve with it
        raise RuntimeError(f"E22_DFLASH_CONV_NORM: pending coefficients for {coeff.shape[0]} rows, input {rows}")
    ok = (
        rows > 0 and x.is_cuda and x.dtype == torch.bfloat16 and x.stride(-1) == 1
        and residual is not None and residual.shape == x.shape and residual.dtype == x.dtype
        and residual.stride(-1) == 1 and isinstance(w, torch.Tensor) and w.numel() == x.shape[1]
        and w.is_contiguous() and w.device == x.device and residual.device == x.device and coeff.device == x.device
        and getattr(norm, "variance_size_override", None) is None
        and coeff.dim() == 3 and coeff.shape == (rows, conv.taps, conv.num_groups) and coeff.stride(-1) == 1
        and base.shape == (conv.taps, x.shape[1]) and base.stride(-1) == 1
        and base.dtype == torch.bfloat16 and coeff.dtype == torch.bfloat16
    )
    if not ok:
        return norm(conv.finish(x, coeff), residual)
    y = torch.empty_like(x)
    ro = torch.empty_like(x) if write_res else y
    _e22_conv_res_rms_kernel[(rows,)](
        x, coeff, base, residual, w, y, ro, x.stride(0), coeff.stride(0), coeff.stride(1), base.stride(0),
        residual.stride(0), y.stride(0), ro.stride(0), x.shape[1], float(norm.variance_epsilon),
        BLOCK_SIZE=conv.block_size, GROUP_SIZE=conv.group_size, TAPS=conv.taps, WRITE_RES=write_res,
        BLOCK=triton.next_power_of_2(x.shape[1]), num_warps=8,
    )
    return y, (ro if write_res else residual)


def _e22_conv_layer_forward(layer, nxt):
    """DFlash2Qwen3DecoderLayer.forward with both finishes fused into the norm after them; the MLP finish is
    handed to `nxt` (the next layer, or the final norm) as `_e22_pending`."""

    def forward(positions, hidden_states, residual):
        pend = layer.__dict__.pop("_e22_pending", None)
        if residual is None:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
        elif pend is not None:
            hidden_states, residual = _e22_finish_norm(pend[0], hidden_states, pend[1], residual,
                                                       layer.input_layernorm)
        else:
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)
        hidden_states, coefficients = layer.attention_conv.prepare(hidden_states)
        hidden_states = layer.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = _e22_finish_norm(layer.attention_conv, hidden_states, coefficients, residual,
                                                   layer.post_attention_layernorm)
        hidden_states, coefficients = layer.mlp_conv.prepare(hidden_states)
        hidden_states = layer.mlp(hidden_states)
        nxt.__dict__["_e22_pending"] = (layer.mlp_conv, coefficients)
        return hidden_states, residual

    return forward


def _e22_conv_final_norm(norm):
    base_forward = norm.forward

    def forward(x, residual=None):
        pend = norm.__dict__.pop("_e22_pending", None)
        if pend is None or residual is None:
            return base_forward(x, residual) if residual is not None else base_forward(x)
        return _e22_finish_norm(pend[0], x, pend[1], residual, norm, write_res=False)

    return forward


def e22_dflash_conv_norm(model: nn.Module) -> int:
    """E22_DFLASH_CONV_NORM (patch 62): install the fused layer forwards; returns the number of layers."""
    inner = model.model
    layers = list(inner.layers)
    if not layers or not all(type(layer).__name__ == "DFlash2Qwen3DecoderLayer" for layer in layers):
        return 0
    for i, layer in enumerate(layers):
        layer.forward = _e22_conv_layer_forward(layer, layers[i + 1] if i + 1 < len(layers) else inner.norm)
    inner.norm.forward = _e22_conv_final_norm(inner.norm)
    return len(layers)

'''
EDITS = {
    "model_executor/models/qwen3_dflash2.py": [
        ("\n_E22_DFLASH_LINEAR_BASE = None\n", HELPERS + "\n_E22_DFLASH_LINEAR_BASE = None\n"),
    ],
    "v1/worker/gpu/spec_decode/dflash2/speculator.py": [
        (
            "            model.model._e22_ctx_cache = True\n        return model\n",
            "            model.model._e22_ctx_cache = True\n"
            "        if _e22_os.environ.get(\"E22_DFLASH_CONV_NORM\", \"0\") == \"1\":  # E22 patch 62\n"
            "            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_conv_norm\n"
            "            from vllm.logger import init_logger\n"
            "            init_logger(__name__).warning(\"E22_DFLASH_CONV_NORM: %d layers fused\", e22_dflash_conv_norm(model))\n"
            "        return model\n",
        ),
    ],
}
for name, edits in EDITS.items():
    path = ROOT / name
    text = path.read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: anchor not found exactly once: {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"patched {path} (E22_DFLASH_CONV_NORM)")
