# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Modifies vLLM model_executor/models/{qwen3_dflash,qwen3_dflash2}.py, v1/attention/backends/flashinfer.py and
# v1/worker/gpu/spec_decode/{dflash2/speculator,eagle/eagle3_utils}.py (Apache-2.0, Copyright the vLLM project).
"""The DFlash 2 drafter for Inkling 2 Mini (Inkling-2-Mini-DFlash2) on this image, for drafter A/B tests.

sm_120: the DFlash context K/V precompute calls vLLM's compiled `rms_norm` (twice) and `rotary_embedding`, which have
no SM120 kernels here; on sm_120 they run as PyTorch ops (fp32 math, rounded once). The FlashInfer backend's KV cache
write uses the Triton reshape_and_cache_flash, as patch 00 does for flash-attn. The drafter's own layers also need
the compiled custom ops off (--compilation-config '{"custom_ops": ["none"]}').

Inkling 2 Mini: its DFlash 2 checkpoint names target layer *visits* as-is (id i = the input of visit i, the last id
the post-final-norm state), so no +1 shift; it embeds draft inputs as the target does (embed_norm of the token
embedding); and with selector_softcap_mode = "after_correction" the selector soft-caps unary + edge scores (the
candidate logits stay raw). DSpark (the default drafter) uses none of these paths.
  python3 -I 52_dflash_sm120.py      (inside the image)
"""
from pathlib import Path

import vllm

ROOT = Path(vllm.__file__).parent
HELPERS = '''

def _e22_sm120() -> bool:
    return current_platform.is_cuda() and current_platform.is_device_capability_family(120)


def _e22_rms_norm(out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    """ops.rms_norm in PyTorch: fp32 RMSNorm over the last dim; `weight` (D,) or one (D,) row per leading index."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    w = weight.float()
    if w.dim() == 2:
        w = w.view(w.shape[0], *([1] * (x.dim() - 2)), w.shape[1])
    out.copy_((xf * w).to(x.dtype))


def _e22_rotary_embedding(positions, x, head_size, cos_sin_cache, is_neox) -> None:
    """In-place ops.rotary_embedding(positions, x, None, ...) on x (tokens, heads * head_size) in PyTorch."""
    heads = x.view(x.shape[0], -1, head_size)
    cos_sin = cos_sin_cache.index_select(0, positions)
    rot_dim = cos_sin.shape[-1]
    cos, sin = cos_sin.float().chunk(2, dim=-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    rot = heads[..., :rot_dim].float()
    if is_neox:
        x1, x2 = rot.chunk(2, dim=-1)
    else:
        x1, x2 = rot[..., 0::2], rot[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    out = torch.cat((o1, o2), dim=-1) if is_neox else torch.stack((o1, o2), dim=-1).flatten(-2)
    heads[..., :rot_dim].copy_(out.to(x.dtype))
'''
EDITS = {
    "model_executor/models/qwen3_dflash.py": [
        ("from .qwen3 import Qwen3ForCausalLM, Qwen3MLP\n", "from .qwen3 import Qwen3ForCausalLM, Qwen3MLP\n" + HELPERS),
        (
            "        normed_context_states = torch.empty_like(context_states)\n        ops.rms_norm(\n",
            "        normed_context_states = torch.empty_like(context_states)\n"
            "        (_e22_rms_norm if _e22_sm120() else ops.rms_norm)(\n",
        ),
        (
            "        all_k_normed = torch.empty_like(all_k)\n        ops.rms_norm(\n",
            "        all_k_normed = torch.empty_like(all_k)\n"
            "        (_e22_rms_norm if _e22_sm120() else ops.rms_norm)(\n",
        ),
        (
            "        ops.rotary_embedding(\n            context_positions.repeat(num_layers),\n",
            "        if _e22_sm120():\n"
            "            _e22_rotary_embedding(context_positions.repeat(num_layers), all_k_flat, self._rope_head_size,\n"
            "                                  cos_sin_cache, self._rope_is_neox)\n"
            "            return\n"
            "        ops.rotary_embedding(\n            context_positions.repeat(num_layers),\n",
        ),
    ],
    "v1/attention/backends/flashinfer.py": [
        (
            "            torch.ops._C_cache_ops.reshape_and_cache_flash(\n                key,\n",
            "            from vllm.platforms import current_platform as _e22_cp\n"
            "            if _e22_cp.is_device_capability_family(120):  # E22: no SM120 CUDA cache op in this image\n"
            "                from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (\n"
            "                    triton_reshape_and_cache_flash as _e22_cache,\n"
            "                )\n"
            "            else:\n"
            "                _e22_cache = torch.ops._C_cache_ops.reshape_and_cache_flash\n"
            "            _e22_cache(\n                key,\n",
        ),
    ],
    "model_executor/models/qwen3_dflash2.py": [
        (
            "        self.top_k = top_k\n",
            "        self.top_k = top_k\n"
            "        # E22: selector_softcap_mode = \"after_correction\" soft-caps unary + edge scores (set by the model).\n"
            "        self.post_softcap: float | None = None\n",
        ),
        (
            "        return _score_edges(\n"
            "            self.predecessor_codebook,\n"
            "            self.successor_codebook,\n"
            "            candidate_ids,\n"
            "            unary_logits,\n"
            "            hidden,\n"
            "            anchor_token_ids,\n"
            "            self.top_k,\n"
            "        )\n",
            "        scores = _score_edges(\n"
            "            self.predecessor_codebook,\n"
            "            self.successor_codebook,\n"
            "            candidate_ids,\n"
            "            unary_logits,\n"
            "            hidden,\n"
            "            anchor_token_ids,\n"
            "            self.top_k,\n"
            "        )\n"
            "        if self.post_softcap is not None:\n"
            "            scores = torch.tanh(scores / self.post_softcap) * self.post_softcap\n"
            "        return scores\n",
        ),
        (
            "                prefix=maybe_prefix(prefix, \"candidate_selector\"),\n            )\n\n"
            "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n"
            "        return super().embed_input_ids(input_ids) * self.input_embedding_scale\n",
            "                prefix=maybe_prefix(prefix, \"candidate_selector\"),\n            )\n"
            "        softcap = float(draft_config.get(\"final_logit_softcapping\") or 0.0)\n"
            "        if _e22_softcap_after(draft_config) and softcap > 0:\n"
            "            self.candidate_selector.post_softcap = softcap\n"
            "        # E22: the target's embedding norm (Inkling 2 embeds norm(embed_tokens(ids))); set by attach_target.\n"
            "        self.target_embed_norm: nn.Module | None = None\n\n"
            "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n"
            "        embeds = super().embed_input_ids(input_ids)\n"
            "        if self.target_embed_norm is not None:\n"
            "            embeds = self.target_embed_norm(embeds)\n"
            "        return embeds * self.input_embedding_scale\n",
        ),
        (
            "        softcap = float(draft_config.get(\"final_logit_softcapping\") or 0.0)\n"
            "        # Candidates index the selector codebooks,",
            "        softcap = float(draft_config.get(\"final_logit_softcapping\") or 0.0)\n"
            "        if _e22_softcap_after(draft_config):  # E22: the selector caps unary + edges; unary stays raw\n"
            "            softcap = 0.0\n"
            "        # Candidates index the selector codebooks,",
        ),
        (
            "    def compute_candidates(\n",
            "    def attach_target(self, target_model: nn.Module) -> None:\n"
            "        \"\"\"E22: embed draft inputs as an Inkling 2 target embeds its own (embed_norm).\"\"\"\n"
            "        lm = target_model.get_language_model() if hasattr(target_model, \"get_language_model\") else target_model\n"
            "        inner = getattr(lm, \"model\", lm)\n"
            "        norm = getattr(inner, \"embed_norm\", None)\n"
            "        if type(lm).__name__.startswith(\"Inkling2\") and isinstance(norm, nn.Module):\n"
            "            self.model.target_embed_norm = norm\n\n"
            "    def compute_candidates(\n",
        ),
        (
            "class DFlash2Qwen3Model(DFlashQwen3Model):\n",
            "def _e22_softcap_after(draft_config: dict) -> bool:\n"
            "    mode = draft_config.get(\"selector_softcap_mode\", \"before_correction\")\n"
            "    if mode not in (\"before_correction\", \"after_correction\"):\n"
            "        raise ValueError(f\"Unknown DFlash2 selector_softcap_mode: {mode!r}\")\n"
            "    return mode == \"after_correction\"\n\n\n"
            "class DFlash2Qwen3Model(DFlashQwen3Model):\n",
        ),
    ],
    "v1/worker/gpu/spec_decode/dflash2/speculator.py": [
        (
            "class DFlash2Speculator(DFlashSpeculator):\n",
            "class DFlash2Speculator(DFlashSpeculator):\n"
            "    def load_draft_model(self, target_model, target_attn_layer_names):\n"
            "        model = super().load_draft_model(target_model, target_attn_layer_names)\n"
            "        if callable(getattr(model, \"attach_target\", None)):  # E22: Inkling 2 embedding norm\n"
            "            model.attach_target(target_model)\n"
            "        return model\n\n",
        ),
    ],
    "v1/worker/gpu/spec_decode/eagle/eagle3_utils.py": [
        (
            "            # Add 1 to convert DFlash's aux layer id semantics\n"
            "            layer_ids = [i + 1 for i in (dflash_config.get(\"target_layer_ids\") or [])]\n",
            "            layer_ids = list(dflash_config.get(\"target_layer_ids\") or [])\n"
            "            target = getattr(spec_config, \"target_model_config\", None)\n"
            "            target_type = getattr(getattr(target, \"hf_config\", None), \"model_type\", \"\")\n"
            "            if not (isinstance(target_type, str) and target_type.startswith(\"inkling2\")):\n"
            "                # Add 1 to convert DFlash's aux layer id semantics (Inkling 2 drafters name visits as-is)\n"
            "                layer_ids = [i + 1 for i in layer_ids]\n",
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
    print(f"patched {path}")
