# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM models/inkling2/nvidia/ops/gemv.py and model.py (Apache-2.0, Copyright the vLLM project).
"""E22 LM head: the final-logit softcap in the FP8 head GEMV's epilogue (E22_HEAD_SOFTCAP=1).

vLLM's LogitsProcessor softcaps the target's logits with three full-vocab PyTorch kernels after the head GEMV:
`x / 30`, `tanh`, `* 30`. PyTorch divides by a scalar as a multiply by its fp32 reciprocal; each op computes in fp32
and rounds to the logits dtype. With E22_HEAD_SOFTCAP=1, when the head is the E22_DENSE_FP8=2 decode GEMV at one GPU,
the GEMV's epilogue applies the same operations with the same rounding points (the stored value, times
fp32(1/30), tanh, times 30; checked bitwise against PyTorch on sm_120 for fp32 and bf16 logits, 512M values) and
the three launches go away. The head then computes only the org_vocab_size real rows (a row slice of the
FP8 entry), so the logits are contiguous as the softcap ops return them; downstream kernels see the same layout. Other paths (prefill GEMM, other heads, get_top_tokens, TP > 1) keep PyTorch's ops.
Bit-identical. Suggested by Gemini Neon review round 6.
  python3 -I 41_head_softcap.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent / "models/inkling2/nvidia"
EDITS = {
    "ops/gemv.py": [
        (
            "    PF: tl.constexpr = 0,\n    USE_PDL: tl.constexpr = False,\n):\n"
            "    pid = tl.program_id(0)\n    cols = pid * BN + tl.arange(0, BN)\n"
            "    if PF > 0:\n        # E22_FP8_PDL: this program's FP8 weight tile",
            "    PF: tl.constexpr = 0,\n    USE_PDL: tl.constexpr = False,\n"
            "    SOFTCAP: tl.constexpr = 0.0,\n    SC_INV: tl.constexpr = 0.0,\n):\n"
            "    pid = tl.program_id(0)\n    cols = pid * BN + tl.arange(0, BN)\n"
            "    if PF > 0:\n        # E22_FP8_PDL: this program's FP8 weight tile",
        ),
        (
            "        acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))\n"
            "    acc *= tl.load(S + cols, cols < N, other=0)[None, :]\n"
            "    if HAS_BIAS:\n"
            "        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]\n"
            "    tl.store(\n",
            "        acc += tl.dot(x, w.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16))\n"
            "    acc *= tl.load(S + cols, cols < N, other=0)[None, :]\n"
            "    if HAS_BIAS:\n"
            "        acc += tl.load(B + cols, cols < N, other=0).to(tl.float32)[None, :]\n"
            "    if SOFTCAP > 0.0:  # E22_HEAD_SOFTCAP: PyTorch's (x / cap) -> tanh -> * cap on the stored dtype\n"
            "        sc = acc.to(Y.dtype.element_ty).to(tl.float32) * SC_INV\n"
            "        sc = _e22_libdevice.tanh(sc.to(Y.dtype.element_ty).to(tl.float32))\n"
            "        acc = sc.to(Y.dtype.element_ty).to(tl.float32) * SOFTCAP\n"
            "    tl.store(\n",
        ),
        (
            "    out_dtype: torch.dtype | None = None,\n    out: torch.Tensor | None = None,\n) -> torch.Tensor:\n"
            "    lead = x.shape[:-1]\n    x2 = x.reshape(-1, x.shape[-1])\n    m, k = x2.shape\n    assert m <= MAX_M\n",
            "    out_dtype: torch.dtype | None = None,\n    out: torch.Tensor | None = None,\n    softcap: float = 0.0,\n"
            ") -> torch.Tensor:\n"
            "    \"\"\"`softcap` > 0 (E22_HEAD_SOFTCAP) also returns `tanh(y / softcap) * softcap` as PyTorch computes it.\"\"\"\n"
            "    lead = x.shape[:-1]\n    x2 = x.reshape(-1, x.shape[-1])\n    m, k = x2.shape\n    assert m <= MAX_M\n",
        ),
        (
            "                USE_PDL=_E22_FP8_PDL,\n                num_warps=warps,\n                num_stages=stages,\n"
            "                launch_pdl=_E22_FP8_PDL,\n            )\n            return out.view(*lead, n)\n",
            "                USE_PDL=_E22_FP8_PDL,\n"
            "                SOFTCAP=float(softcap),\n"
            "                SC_INV=float(_e22_np.float32(1.0) / _e22_np.float32(softcap)) if softcap else 0.0,\n"
            "                num_warps=warps,\n                num_stages=stages,\n"
            "                launch_pdl=_E22_FP8_PDL,\n            )\n            return out.view(*lead, n)\n",
        ),
        (
            "            num_warps=4,\n            launch_pdl=_E22B_PDL,\n        )\n    return out.view(*lead, n)\n",
            "            num_warps=4,\n            launch_pdl=_E22B_PDL,\n        )\n"
            "    if softcap and m:  # not the FP8 GEMV: LogitsProcessor's ops\n"
            "        out.div_(softcap)\n        torch.tanh(out, out=out)\n        out.mul_(softcap)  # in place: same kernels and values, less memory\n"
            "    return out.view(*lead, n)\n",
        ),
        (
            "def e22_fp8_linear(x, weight, bias=None, out_dtype=None, out=None):\n",
            "def e22_fp8_linear(x, weight, bias=None, out_dtype=None, out=None, softcap=0.0):\n",
        ),
        (
            "    if out is None and m <= MAX_M:\n"
            "        return sm12x_bf16_gemv(x2, weight, bias, out_dtype=dtype).view(*lead, n)\n",
            "    if out is None and m <= MAX_M:\n"
            "        return sm12x_bf16_gemv(x2, weight, bias, out_dtype=dtype, softcap=softcap).view(*lead, n)\n"
            "    if softcap:  # E22_HEAD_SOFTCAP outside the GEMV: LogitsProcessor's ops\n"
            "        y = e22_fp8_linear(x, weight, bias, out_dtype, out)\n"
            "        y.div_(softcap)\n        torch.tanh(y, out=y)\n        y.mul_(softcap)  # in place: same kernels and values, less memory\n"
            "        return y\n",
        ),
        (
            "from vllm.triton_utils import tl, triton\n",
            "from vllm.triton_utils import tl, triton\n"
            "import numpy as _e22_np\n"
            "from triton.language.extra import libdevice as _e22_libdevice\n",
        ),
    ],
    "model.py": [
        (
            "        if _e22_full_entry(lm_head.weight) is not None:  # E22_DENSE_FP8=2\n"
            "            return e22_fp8_linear(hidden_states, lm_head.weight, embedding_bias,\n"
            "                                  out_dtype=self.head_dtype or hidden_states.dtype)\n",
            "        if _e22_full_entry(lm_head.weight) is not None:  # E22_DENSE_FP8=2\n"
            "            sc = getattr(self, \"_e22_softcap\", None)\n"
            "            # E22_HEAD_SOFTCAP: only the real vocab rows, so the logits come out contiguous as the\n"
            "            # softcap ops would return them (the padded rows are sliced off after the head anyway).\n"
            "            w = lm_head.weight[: self.org_vocab_size] if sc and embedding_bias is None else lm_head.weight\n"
            "            return e22_fp8_linear(hidden_states, w, embedding_bias,\n"
            "                                  out_dtype=self.head_dtype or hidden_states.dtype,\n"
            "                                  softcap=sc or 0.0)\n",
        ),
        (
            "class Inkling2LogitsProcessor(LogitsProcessor):\n"
            "    \"\"\"Use the low-M projection while preserving vocab gathering and softcaps.\"\"\"\n",
            "class Inkling2LogitsProcessor(LogitsProcessor):\n"
            "    \"\"\"Use the low-M projection while preserving vocab gathering and softcaps.\"\"\"\n\n"
            "    def forward(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):\n"
            "        from .ops.gemv import _e22_full_entry\n\n"
            "        if not (\n"
            "            __import__(\"os\").environ.get(\"E22_HEAD_SOFTCAP\", \"0\") == \"1\"\n"
            "            and self.soft_cap is not None\n"
            "            and not self.logits_as_input\n"
            "            and lm_head.tp_size == 1\n"
            "            and _e22_full_entry(lm_head.weight) is not None\n"
            "        ):\n"
            "            return super().forward(lm_head, hidden_states, embedding_bias, skip_gather)\n"
            "        # E22_HEAD_SOFTCAP: the head applies the softcap (as the ops below would; slicing commutes).\n"
            "        self._e22_softcap = self.soft_cap\n"
            "        try:\n"
            "            logits = self._get_logits(hidden_states, lm_head, embedding_bias, skip_gather)\n"
            "        finally:\n"
            "            self._e22_softcap = None\n"
            "        if logits is not None and self.scale != 1.0:\n"
            "            logits *= self.scale\n"
            "        return logits\n",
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
    print(f"patched {path} (E22_HEAD_SOFTCAP)")
