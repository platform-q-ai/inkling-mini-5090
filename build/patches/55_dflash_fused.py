# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM model_executor/models/qwen3_dflash2.py and v1/worker/gpu/spec_decode/dflash2/speculator.py
# (after patches 52 and 54).
"""E22 DFlash 2 drafter layers on fused Triton kernels (E22_DFLASH_FUSED=1).

On sm_120 this image has no compiled vLLM RMSNorm / RoPE / SiLU kernels, so the stock drafter runs each of them as
a chain of PyTorch elementwise and reduction kernels (~420 us of the draft phase at one stream). With
E22_DFLASH_FUSED=1, per drafter layer:
- the per-head Q/K RMSNorm + neox RoPE run in place on the fused qkv in one kernel (`qk_norm_rope_`, the DSpark
  drafter's; used when the rotary dim is the head dim, neox style and no value scale);
- each RMSNorm (and fused residual add + RMSNorm) is one Triton row kernel (fp32 sum of squares, normalized value
  rounded to bf16 before the weight, as vLLM's native op);
- SiLU-and-mul is the DSpark drafter's Triton kernel.
Only the drafts change (target verification is unchanged, so the output distribution is too).
  python3 -I 55_dflash_fused.py      (inside the image, after 52 and 54)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent
HELPERS = '''

@triton.jit
def _e22_rms_kernel(X, R, W, Y, RO, sx, sr, sy, sro, N, EPS, HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    # E22_DFLASH_FUSED (patch 55): [residual add +] RMSNorm of one row.
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    m = c < N
    x = tl.load(X + row * sx + c, m, other=0.0).to(tl.float32)
    if HAS_RES:
        x = x + tl.load(R + row * sr + c, m, other=0.0).to(tl.float32)
        tl.store(RO + row * sro + c, x.to(tl.bfloat16), m)
    var = tl.sum(x * x, 0) / N
    y = (x * tl.math.rsqrt(var + EPS)).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + c, m, other=0.0).to(tl.float32)
    tl.store(Y + row * sy + c, (y * w).to(tl.bfloat16), m)


def _e22_rms_forward(norm, base_forward):
    eps = float(norm.variance_epsilon)

    def forward(x, residual=None):
        w = getattr(norm, "weight", None)
        ok = (
            x.dim() == 2 and x.is_cuda and x.dtype == torch.bfloat16 and x.stride(-1) == 1
            and isinstance(w, torch.Tensor) and w.numel() == x.shape[1]
            and getattr(norm, "variance_size_override", None) is None
            and (residual is None or (residual.shape == x.shape and residual.stride(-1) == 1
                                      and residual.dtype == x.dtype))
        )
        if not ok:
            return base_forward(x, residual) if residual is not None else base_forward(x)
        rows, n = x.shape
        y = torch.empty_like(x)
        ro = torch.empty_like(x) if residual is not None else y
        if rows:
            _e22_rms_kernel[(rows,)](
                x, residual if residual is not None else x, w, y, ro,
                x.stride(0), residual.stride(0) if residual is not None else 0, y.stride(0), ro.stride(0),
                n, eps, HAS_RES=residual is not None, BLOCK=triton.next_power_of_2(n), num_warps=8,
            )
        return (y, ro) if residual is not None else y

    return forward


def _e22_attn_forward(attn):
    from vllm.models.inkling2.nvidia.ops.dspark import qk_norm_rope_

    rope = attn.rotary_emb
    eps = float(attn.q_norm.variance_epsilon)
    assert float(attn.k_norm.variance_epsilon) == eps

    def forward(positions, hidden_states):
        qkv, _ = attn.qkv_proj(hidden_states)
        cache = rope.cos_sin_cache
        if cache.device != qkv.device:
            return type(attn).forward(attn, positions, hidden_states)
        qk_norm_rope_(qkv, positions, attn.q_norm.weight, attn.k_norm.weight, cache,
                      attn.num_heads, attn.num_kv_heads, eps)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        output, _ = attn.o_proj(attn.attn(q, k, v))
        return output

    return forward


def _e22_mlp_forward(mlp):
    from vllm.models.inkling2.nvidia.ops.dspark import silu_and_mul

    def forward(x):
        gate_up, _ = mlp.gate_up_proj(x)
        if gate_up.dim() != 2 or gate_up.stride(-1) != 1:
            x = mlp.act_fn(gate_up)
        else:
            x = silu_and_mul(gate_up)
        x, _ = mlp.down_proj(x)
        return x

    return forward


def e22_dflash_fuse(model: nn.Module) -> tuple[int, int, int]:
    """Install the fused forwards on the drafter's norms, attentions and MLPs; returns their counts."""
    from vllm.model_executor.layers.layernorm import RMSNorm

    norms = attns = mlps = 0
    for module in model.modules():
        name = type(module).__name__
        if isinstance(module, RMSNorm):
            module.forward = _e22_rms_forward(module, module.forward)
            norms += 1
        elif name == "DFlashQwen3Attention":
            rope = module.rotary_emb
            if (
                getattr(rope, "is_neox_style", False)
                and getattr(rope, "rotary_dim", None) == module.head_dim == rope.head_size
                and type(rope).__name__ == "RotaryEmbedding"
                and module.v_scale is None
                and module.head_dim % 2 == 0
            ):
                module.forward = _e22_attn_forward(module)
                attns += 1
        elif name == "Qwen3MLP" and type(module.act_fn).__name__ == "SiluAndMul":
            module.forward = _e22_mlp_forward(module)
            mlps += 1
    return norms, attns, mlps

'''
EDITS = {
    "model_executor/models/qwen3_dflash2.py": [
        ("\n_E22_DFLASH_LINEAR_BASE = None\n", HELPERS + "\n_E22_DFLASH_LINEAR_BASE = None\n"),
    ],
    "v1/worker/gpu/spec_decode/dflash2/speculator.py": [
        (
            "            e22_dflash_heads(model)\n        return model\n",
            "            e22_dflash_heads(model)\n"
            "        if __import__(\"os\").environ.get(\"E22_DFLASH_FUSED\", \"0\") == \"1\":  # E22 patch 55\n"
            "            from vllm.model_executor.models.qwen3_dflash2 import e22_dflash_fuse\n"
            "            from vllm.logger import init_logger\n"
            "            init_logger(__name__).warning(\"E22_DFLASH_FUSED: %d norms, %d attentions, %d MLPs fused\",\n"
            "                                          *e22_dflash_fuse(model))\n"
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
    print(f"patched {path} (E22_DFLASH_FUSED)")
