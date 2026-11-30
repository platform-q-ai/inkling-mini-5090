# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/{ops/sconv.py, ops/conv_mix.py, sconv.py, loop.py, model.py}
# (Apache-2.0, Copyright the vLLM project).
"""E22 MoE combine fused into the post-MLP short conv (E22_COMBINE_CONV=1).

On one GPU every MoE sublayer ends with `_combine_kernel` (the fp32 sum of each token's top-k expert rows,
rounded once to bf16) and then the hidden-stream `_sconv_kernel`, which reads that bf16 row back. That's 48 of each
per decode step. With E22_COMBINE_CONV=1, decode-sized batches (<= 256 tokens, the CACHE_FIRST tile path) pass the
unreduced `(down, src2dst)` to the short conv. The conv sums the same rows in the same slot order in fp32 (rows -1
count 0) and rounds once to bf16 wherever it read `x`: the current row and the rows of earlier tokens in this
forward. The current row's own lag-0 tap reuses it. The values are the ones `_combine_kernel` stored, so the output
is bit-identical, with one launch and one [T, H] round trip fewer per MoE sublayer. Prefill, expert parallelism and
other GPUs keep the combine kernel. Suggested by Gemini Neon's Frankengine comparison (`moe::moe_down`).
  python3 -I 37_combine_conv.py      (inside the image, after 36_prologue_prewait.py)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
FLAG = (
    "_E22_COMBINE_CONV = __import__(\"os\").environ.get(\"E22_COMBINE_CONV\", \"0\")\n"
    "assert _E22_COMBINE_CONV in (\"0\", \"1\"), f\"E22_COMBINE_CONV must be 0 or 1, got {_E22_COMBINE_CONV!r}\"\n"
    "_E22_COMBINE_CONV = _E22_COMBINE_CONV == \"1\"\n"
)
ORIG_XT = (
    "        xt = (\n"
    "            tl.load(\n"
    "                x_ptr + tl.maximum(row, 0)[:, None] * stride_x + coff[None, :],\n"
    "                mask=c_mask[None, :] & intra[:, None],\n"
    "                other=0.0,\n"
    "            )\n"
    "            .to(dtype)\n"
    "            .to(tl.float32)\n"
    "        )\n"
)
EDITS = {
    "ops/sconv.py": [
        (
            "@triton.jit\ndef _tap_sum(\n",
            "@triton.jit\n"
            "def _e22_src_rows(src2dst_ptr, rows, row_mask, TOPK: tl.constexpr):\n"
            "    \"\"\"E22_COMBINE_CONV: each token's top-k `down` rows (-1: none, or masked).\"\"\"\n"
            "    slots = tl.arange(0, TOPK)[None, :]\n"
            "    r = tl.load(src2dst_ptr + rows.to(tl.int64)[:, None] * TOPK + slots, mask=row_mask[:, None], other=-1)\n"
            "    return r.to(tl.int64)\n\n\n"
            "@triton.jit\n"
            "def _e22_combine(down_ptr, stride_x, r, coff, mask, TOPK: tl.constexpr):\n"
            "    \"\"\"E22_COMBINE_CONV: `_combine_kernel`'s bf16 rows: the fp32 sum of the `down` rows `r`\n"
            "    (-1 counts 0) in slot order, rounded once.\"\"\"\n"
            "    acc = tl.zeros(mask.shape, tl.float32)\n"
            "    slots = tl.arange(0, TOPK)[None, :]\n"
            "    for slot in tl.static_range(TOPK):\n"
            "        rs = tl.sum(tl.where(slots == slot, r, 0), axis=1)\n"
            "        acc += tl.load(\n"
            "            down_ptr + rs[:, None] * stride_x + coff[None, :], mask=mask & (rs >= 0)[:, None], other=0\n"
            "        ).to(tl.float32)\n"
            "    return acc.to(tl.bfloat16)\n\n\n"
            "@triton.jit\ndef _tap_sum(\n",
        ),
        (
            "    preloaded_w=None,\n):\n",
            "    preloaded_w=None,\n    pre_rows=None,\n    TOPK: tl.constexpr = 0,\n):\n",
        ),
        (
            ORIG_XT,
            "        if TOPK == 0:\n"
            + "".join("    " + l + "\n" for l in ORIG_XT.splitlines())
            + "        elif k == W - 1:  # E22_COMBINE_CONV: lag 0, the current row, already combined\n"
            "            xt = tl.where(c_mask[None, :] & intra[:, None], cur.to(tl.float32), 0.0)\n"
            "        else:  # E22_COMBINE_CONV: the static conv's lag W - 1 - k row, indices loaded before the wait\n"
            "            xt = (\n"
            "                _e22_combine(x_ptr, stride_x, pre_rows[W - 1 - k], coff, c_mask[None, :] & intra[:, None], TOPK)\n"
            "                .to(dtype)\n"
            "                .to(tl.float32)\n"
            "            )\n",
        ),
        (
            "    CACHE_FIRST_DYN: tl.constexpr = False,\n):\n",
            "    CACHE_FIRST_DYN: tl.constexpr = False,\n    src2dst_ptr=None,\n    TOPK: tl.constexpr = 0,\n):\n",
        ),
        (
            "            pw3 = tl.load(weight_ptr + coff * stride_w0 + 3 * stride_w1, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]\n"
            "        tl.extra.cuda.gdc_wait()\n",
            "            pw3 = tl.load(weight_ptr + coff * stride_w0 + 3 * stride_w1, mask=c_mask, other=0).to(wdt).to(tl.float32)[None, :]\n"
            "        e22_rows = None\n"
            "        if TOPK > 0:  # E22_COMBINE_CONV: route wrote src2dst before the down GEMM started (as its tiles)\n"
            "            e22_rows = (\n"
            "                _e22_src_rows(src2dst_ptr, toff, t_mask, TOPK),\n"
            "                _e22_src_rows(src2dst_ptr, tl.maximum(toff - 1, 0), valid & (pos >= 1) & (toff - 1 >= qstart), TOPK),\n"
            "                _e22_src_rows(src2dst_ptr, tl.maximum(toff - 2, 0), valid & (pos >= 2) & (toff - 2 >= qstart), TOPK),\n"
            "                _e22_src_rows(src2dst_ptr, tl.maximum(toff - 3, 0), valid & (pos >= 3) & (toff - 3 >= qstart), TOPK),\n"
            "            )\n"
            "        tl.extra.cuda.gdc_wait()\n",
        ),
        (
            "    cur = tl.load(x_ptr + toff[:, None] * stride_x + coff[None, :], mask=tc_mask)\n"
            "    cur = cur.to(dtype)\n",
            "    if TOPK == 0:\n"
            "        cur = tl.load(x_ptr + toff[:, None] * stride_x + coff[None, :], mask=tc_mask)\n"
            "    else:  # E22_COMBINE_CONV (CACHE_FIRST tiles only)\n"
            "        tl.static_assert(CACHE_FIRST and not CACHE_FIRST_DYN and dyn_ptr is None)\n"
            "        cur = _e22_combine(x_ptr, stride_x, e22_rows[0], coff, tc_mask, TOPK)\n"
            "    cur = cur.to(dtype)\n",
        ),
        (
            "            acc = _tap_sum(*tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, preloaded, preloaded_w=(pw0, pw1, pw2, pw3))\n"
            "        else:\n"
            "            acc = _tap_sum(*tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, preloaded)\n",
            "            acc = _tap_sum(\n"
            "                *tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, preloaded, preloaded_w=(pw0, pw1, pw2, pw3),\n"
            "                pre_rows=e22_rows, TOPK=TOPK,\n"
            "            )\n"
            "        else:\n"
            "            acc = _tap_sum(\n"
            "                *tap_args, W, dyn_ptr, stride_dyn, HEAD_DIM, preloaded, pre_rows=e22_rows, TOPK=TOPK\n"
            "            )\n",
        ),
        (
            "    SKIP_IDLE_CACHE: tl.constexpr,\n):\n    if _E22B_PDL_CHAIN:\n",
            "    SKIP_IDLE_CACHE: tl.constexpr,\n    src2dst_ptr=None,\n    TOPK: tl.constexpr = 0,\n):\n"
            "    if _E22B_PDL_CHAIN:\n",
        ),
        (
            "        tile_reads_cache=tile_reads_cache,\n    ).to(out_ptr.dtype.element_ty)\n",
            "        tile_reads_cache=tile_reads_cache,\n        src2dst_ptr=src2dst_ptr,\n        TOPK=TOPK,\n"
            "    ).to(out_ptr.dtype.element_ty)\n",
        ),
        (
            "    out: torch.Tensor | None = None,\n) -> torch.Tensor:\n"
            "    \"\"\"Insert `x` (rounded to the cache dtype) into the conv-state cache and\n",
            "    out: torch.Tensor | None = None,\n    src2dst: torch.Tensor | None = None,\n    topk: int = 0,\n"
            ") -> torch.Tensor:\n"
            "    \"\"\"Insert `x` (rounded to the cache dtype) into the conv-state cache and\n",
        ),
        (
            "    num_tokens, channels = x.shape\n    if out is None:\n",
            "    num_tokens, channels = x.shape\n"
            "    if src2dst is not None:  # E22_COMBINE_CONV: x is the MoE down rows, combined in the kernel\n"
            "        num_tokens = src2dst.numel() // topk\n"
            "        assert topk > 0 and src2dst.numel() == num_tokens * topk and 0 < num_tokens <= 256\n"
            "        assert x.dtype == torch.bfloat16 and x.stride(0) == channels and src2dst.is_contiguous()\n"
            "    if out is None:\n",
        ),
        (
            "        SKIP_IDLE_CACHE=prefill,\n        num_warps=4,\n",
            "        SKIP_IDLE_CACHE=prefill,\n        src2dst_ptr=src2dst,\n        TOPK=0 if src2dst is None else topk,\n"
            "        num_warps=4,\n",
        ),
    ],
    "ops/conv_mix.py": [
        (
            "    prefix_align: int = 0,\n) -> torch.Tensor:\n    \"\"\"`short_conv` the reduced",
            "    prefix_align: int = 0,\n    src2dst: torch.Tensor | None = None,\n    topk: int = 0,\n"
            ") -> torch.Tensor:\n    \"\"\"`short_conv` the reduced",
        ),
        (
            "    assert x.shape[-2:] == (halo + num_tokens, d)\n",
            "    if src2dst is None:\n        assert x.shape[-2:] == (halo + num_tokens, d)\n"
            "    else:  # E22_COMBINE_CONV: the unreduced MoE rows\n"
            "        assert sp is None and x.dim() == 2 and x.shape[1] == d and src2dst.numel() == num_tokens * topk\n"
            "        assert current_platform.is_device_capability_family(120)\n",
        ),
        (
            "                conv_out,\n            )\n            return attn_res(\n",
            "                conv_out,\n                src2dst=src2dst,\n                topk=topk,\n            )\n"
            "            return attn_res(\n",
        ),
    ],
    "sconv.py": [
        (
            "            sp=sp,\n            halo=halo,\n            prefix_align=prefix_align,\n        )\n",
            "            sp=sp,\n            halo=halo,\n            prefix_align=prefix_align,\n            src2dst=src2dst,\n"
            "            topk=topk,\n        )\n\n"
            "    def e22_moe_conv_mix(self, mlp, x, *mix_args, pass_idx: int = 0, **kwargs) -> torch.Tensor:\n"
            "        \"\"\"`conv_mix(mlp(x), ...)`; with E22_COMBINE_CONV on one SM12x GPU and a decode-sized\n"
            "        batch the short conv sums the MoE top-k rows itself (no combine launch).\"\"\"\n"
            "        experts = mlp.experts\n"
            "        if (\n"
            "            _E22_COMBINE_CONV\n"
            "            and experts.sm120\n"
            "            and experts.ep_size == 1\n"
            "            and 0 < x.shape[0] <= 256\n"
            "            and current_platform.is_device_capability_family(120)\n"
            "        ):\n"
            "            down, src2dst = mlp(x, reduce=False, pass_idx=pass_idx)\n"
            "            return self.conv_mix(down, *mix_args, src2dst=src2dst, topk=experts.topk, **kwargs)\n"
            "        return self.conv_mix(mlp(x, pass_idx=pass_idx), *mix_args, **kwargs)\n",
        ),
        (
            "        owner: InklingConvState | None = None,\n    ) -> torch.Tensor:\n"
            "        \"\"\"Convolve the reduced `x` into `out`",
            "        owner: InklingConvState | None = None,\n        src2dst: torch.Tensor | None = None,\n"
            "        topk: int = 0,\n    ) -> torch.Tensor:\n"
            "        \"\"\"Convolve the reduced `x` into `out`",
        ),
    ],
    "loop.py": [
        (
            "            outputs = layer.mlp_sconv.conv_mix(\n"
            "                layer.mlp(mlp_in[0], pass_idx=pass_idx),\n"
            "                *mix_args,\n",
            "            outputs = layer.mlp_sconv.e22_moe_conv_mix(\n"
            "                layer.mlp,\n"
            "                mlp_in[0],\n"
            "                *mix_args,\n"
            "                pass_idx=pass_idx,\n",
        ),
    ],
    "model.py": [
        (
            "                moe_reduced = layer.mlp(mlp_in[0])\n"
            "                inputs = layer.mlp_sconv.conv_mix(\n"
            "                    moe_reduced, *mix_args, addend=attn_out, residual=residual\n"
            "                )\n",
            "                inputs = layer.mlp_sconv.e22_moe_conv_mix(\n"
            "                    layer.mlp, mlp_in[0], *mix_args, addend=attn_out, residual=residual\n"
            "                )\n",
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
    if name == "sconv.py":
        anchor = "from .ops.seq_parallel import SeqParallel\n"
        assert text.count(anchor) == 1 and "from vllm.platforms import current_platform" not in text
        text = text.replace(anchor, anchor + "from vllm.platforms import current_platform\n\n" + FLAG, 1)
    path.write_text(text)
    print(f"patched {path} (E22_COMBINE_CONV)")
