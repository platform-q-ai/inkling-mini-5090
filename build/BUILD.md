# Building and configuring the image

```
build/build.sh [tag]                 # from a checkout; default tag inkling-2-mini-5090
build/serve.sh <model dir> [port]    # standard configuration, default port 8000
```

`build/Dockerfile` starts from the public vLLM image with Inkling 2 support, pinned by digest
(`vllm/vllm-openai@sha256:c2dc759f…`, tag `inkling-2-mini`). It then applies the scripts in `build/patches/` in
numeric order. Each script is an anchored edit of the installed vLLM package. The build fails unless every anchor
matches exactly once, so a different base image cannot be patched silently.

The image's defaults are the standard configuration. Every switch is an environment variable, read once at server
start. Override one with `docker run -e NAME=value`, or with `EXTRA_ENV="NAME=value ..." build/serve.sh`.

## Patches, in apply order

Paths are relative to the vLLM package. `inkling2/` means `models/inkling2/nvidia/`.

| # | file | changes | what it does | switch |
|---|---|---|---|---|
| 00 | `00_sm120_cache_ops.py` | `v1/attention/backends/fa_utils.py` | On sm_120, the DSpark draft layers' KV-cache writes use vLLM's Triton `reshape_and_cache_flash`. The image's CUDA cache op has no sm_120 kernel. | none (required) |
| 01 | `01_loop_splitk.py` + `files/loop_splitk.py` | `inkling2/loop.py`, new `inkling2/ops/loop_splitk.py` | The loop message controllers' `down` projection runs on a split-K low-M kernel instead of cuBLAS's 6-CTA bmm. Same product; the fp32 summation order is fixed. | none |
| 02 | `02_adaptive_verification.py` | `inkling2/attention.py`, `models/inkling2/speculator.py`, `models/inkling/nvidia/sconv_swa_attn.py`, `v1/worker/gpu/spec_decode/adaptive_verification.py` | Lets vLLM's adaptive verification (confidence-sized DSpark verify) run on Inkling 2: device-side varlen decode metadata, and an optional threshold budget. | `enable_adaptive_verification` in `--speculative-config`; `E22_AV_THRESHOLD`, `E22_AV_MIN` |
| 03 | `03_draft_vocab.py` + `data/draft-vocab-16384.txt` | `inkling2/dspark.py`, `models/inkling2/speculator.py` | The DSpark drafter proposes from a reduced vocabulary: the listed 16,384 target token ids, which cover 99.9% of held-out text. Rejection sampling keeps the target distribution exact. | `E22_DRAFT_VOCAB` |
| 04 | `04_gate_taps.py` + `files/e22b_flags.py`, `files/fused_gate.py` | `inkling2/loop.py`, `inkling2/sconv.py`, new `inkling2/ops/e22b_flags.py`, `inkling2/ops/fused_gate.py` | The dynamic conv-tap projection runs on the split-K kernel. Also an optional one-kernel loop-gate tail. | `E22B_SPLITK_TAPS`, `E22B_FUSE_GATE` |
| 05 | `05_pdl.py` | `inkling2/ops/gemv.py`, `inkling2/ops/attn_res.py`, `inkling2/ops/sconv.py`, `inkling2/attention.py`, `inkling2/ops/attention_sm90.py` | The low-M GEMV is launched with programmatic dependent launch (PDL): it prefetches its weight tile into L2, then waits. The small kernels between two GEMVs release their dependents early, so the next prefetch overlaps them. | `E22B_PDL`, `E22B_PDL_CHAIN` |
| 06 | `06_moe_tiles.py` | `inkling2/ops/moe_sm120.py` | Decode-size tiles for the sm_120 NVFP4 expert GEMMs. | `E22_MOE_TILES` |
| 07 | `07_fp8_dense.py` | `inkling2/ops/gemv.py` | FP8 (E4M3, per-row scale) weights for the decode GEMV (dense projections, LM head, drafter), bf16 activations. Mode 1 keeps the bf16 weights for prefill; patch 15 adds mode 2. | `E22_DENSE_FP8` |
| 08 | `08_gemv_max_m.py` | `inkling2/ops/gemv.py` | The low-M GEMV handles up to 32 rows (4 streams × 8 verify tokens) instead of 16. | `E22_GEMV_MAX_M` |
| 09 | `09_pdl_loop_norms.py` | `inkling2/loop.py`, `inkling2/ops/loop.py` | The loop-norm kernels before each projection join the PDL chain, so the GEMV weight prefetch hides behind them. | `E22_PDL2` |
| 10 | `10_multi_segment_gemv.py` | `inkling2/ops/gemv.py`, `inkling2/attention.py` | The looped q / k / v projections run in one launch (multi-segment GEMV). Inactive while `E22_DENSE_FP8` ≠ 0. | `E22_MSEG` |
| 11 | `files/e22gate/` (`patch_gate.py`, `e22_gate.py`, `e22_gate.cu`) | `inkling2/loop.py`, new `inkling2/ops/e22_gate.py` | The loop message-controller chain as one CUDA cluster kernel, compiled at build time into `/opt/e22gate`. Opt-in. | `E22_GATE` |
| 12 | `12_moe_down_pdl.py` | `inkling2/ops/moe_sm120.py` | The NVFP4 expert GEMMs are PDL-launched. The down GEMM loads its first weight tile before the wait. | `E22_XPDL` |
| 13 | `13_local_attention_splits.py` | `inkling2/ops/attention.py` | Local (sliding-window) decode attention uses one key block per split, for up to 64 KV-head works. | `E22_LSPLIT` |
| 14 | `14_split_combine_loads.py` | `inkling2/ops/attention.py` | The split-combine kernel issues its partial-output loads together with the LSE load. Bit-identical. | `E22_CMB` |
| 15 | `15_fp8_full.py` | `inkling2/ops/gemv.py`, `inkling2/ops/linear.py`, `inkling2/model.py`, `inkling2/dspark.py`, `v1/worker/gpu/model_runner.py` | Mode 2: the dense weights and LM head are quantized once after loading, and their bf16 storage is freed before vLLM sizes the KV cache. Decode uses patch 07's GEMV. Prefill (more than 32 rows) uses a Triton W8A8 GEMM: per-token FP8 activations × FP8 weights on FP8 tensor cores. The image's CUTLASS `scaled_mm` and CUDA FP8 quant have no sm_120 kernels. | `E22_DENSE_FP8`, `E22_FP8_PREFILL` |
| 16 | `16_effort_profiles.py` | `entrypoints/openai/chat_completion/serving.py` | A top-level `reasoning_effort` of `low` / `medium` / `high` sets the template effort (0.2 / 0.7 / 0.99) and the ThinkNudge budget for that profile. Explicit client settings win, and any other value is left as it was. | none (inert unless a request uses one of the three words) |

ThinkNudge (`think_nudge/`, the thinking-budget logits processor) is copied to `/opt/think-nudge` and is on
`PYTHONPATH`. `serve.sh` loads it with `--logits-processors think_nudge.adapters.vllm_processor:ThinkNudge`.

Kernel ideas from Ingine (satellitedown, Apache-2.0) are credited in each file that follows one. No Ingine code is
copied.

## Switches: defaults and stock behaviour

"Image default" is what the image ships. "Stock" is the value that turns the change off and restores vLLM's own
behaviour. Each one can be rolled back on its own.

| variable | image default | stock | effect of the default |
|---|---|---|---|
| `E22_DENSE_FP8` | `2` | `0` | `2`: FP8-only dense weights and head, FP8 prefill, and more KV cache. `1`: FP8 decode GEMV, but bf16 weights kept and bf16 prefill. This needs ~1.4 GB more memory, so lower `MAX_MODEL_LEN` to about 229376. `0`: bf16. |
| `E22_FP8_PREFILL` | `w8a8` | `w8` | Mode 2 prefill. `w8a8`: per-token FP8 activations, 1.6-2× bf16 GEMM speed. `w8`: FP8 weights widened to bf16, so only the weight rounding remains, but it is 15-30% slower than bf16. |
| `E22_GEMV_MAX_M` | `32` | `16` | Rows handled by the low-M GEMV. |
| `E22_AV_THRESHOLD` | `0.1` | unset | Verify budget: the leading drafts whose confidence ≥ threshold, at least `E22_AV_MIN`. Unset uses vLLM's own sizing. Remove `enable_adaptive_verification` from `--speculative-config` for fixed 7-token verification. |
| `E22_AV_MIN` | `1` | `1` | Minimum drafts verified per step under the threshold budget. |
| `E22_DRAFT_VOCAB` | `/opt/e22a/draft-vocab-16384.txt` | unset | Draft vocabulary file (one target token id per line). Unset means the full 201,024-token vocabulary. |
| `E22B_SPLITK_TAPS` | `1` | `0` | Split-K kernel for the dynamic conv taps. `0` is cuBLAS. |
| `E22B_FUSE_GATE` | `0` | `0` | Optional fused loop-gate tail. Off in the standard configuration. |
| `E22B_PDL` | `1` | `0` | PDL launch + L2 weight prefetch for the low-M GEMV. |
| `E22B_PDL_CHAIN` | `1` | `0` | Small kernels release their dependents early (needs `E22B_PDL=1`). |
| `E22_PDL2` | `1` | `0` | Loop-norm kernels in the PDL chain. |
| `E22_MOE_TILES` | `1` | `0` | Decode tiles for the NVFP4 expert GEMMs. |
| `E22_XPDL` | `1` | `0` | PDL for the expert GEMMs. |
| `E22_MSEG` | `1` | `0` | Multi-segment q / k / v GEMV (only active when `E22_DENSE_FP8=0`). |
| `E22_LSPLIT` | `1` | `0` | One key block per split in local decode attention. |
| `E22_CMB` | `1` | `0` | Combined split-combine loads (bit-identical either way). |
| `E22_GATE` | `0` | `0` | One-kernel loop gate chain. Opt-in. It is about 0.12 ms per step faster, and its fp32 summation order differs. |
| `THINK_NUDGE_*` | `AT=pause BASE=6 MAX=18 START=5000 PER1K=2 CAP=12000 DEBUG=0` | — | ThinkNudge soft thinking budget (see `think_nudge/`). Drop `--logits-processors` from the serve command to disable it. |
| `TRITON_CACHE_DIR` | `/root/.cache/triton` | — | Keep `/root/.cache` on a volume (`serve.sh` does). A server whose Triton cache is cold compiles kernels during its first long prompt. That first long prefill runs at about 60% speed. |

Patches 00, 01 and 16 have no switch:
- 00 is required on sm_120.
- 01 changes only the summation order of one small projection.
- 16 only acts on the three profile words.

To build without one of them, delete its line from the Dockerfile. Patches 03-16 do not depend on 01.

**Precision classes:**
- With every `E22*` switch at its stock value, the build gives vLLM's math. The only changes left are patch 01's summation order and the reduced draft vocabulary (if set), which keeps the target distribution exact.
- `E22_DENSE_FP8=0` with the other defaults is "exact class": same math, different fp32 summation order in places.
- `E22_DENSE_FP8=1` / `2` change the weights to FP8. `2` with `w8a8` also rounds prefill activations to FP8.

## Experiments not included

These were tried during development but were neutral or slower, and nothing in the image depends on them. They are
left out:
- side-stream L2 prefetch of the decode GEMV weights;
- register-staged GEMV weight tiles;
- bulk L2 prefetch of the router weights;
- a dense 1..32 adaptive-verification graph grid;
- the 8k and 32k draft vocabularies.
