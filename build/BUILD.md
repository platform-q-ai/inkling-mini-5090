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
| 17 | `17_fp8_gemv_pdl.py` | `inkling2/ops/gemv.py` | Patch 05's PDL launch and L2 weight prefetch for the FP8 decode GEMV. Bit-identical; measured neutral, so off. | `E22_FP8_PDL` |
| 18 | `18_moe_triggers.py` | `inkling2/ops/moe_sm120.py` | The expert GEMMs release their dependents after their K loop. Bit-identical; measured neutral, so off. | `E22_MOE_TRIGGER` |
| 19 | `19_prologue_split.py` | `inkling2/ops/sconv.py` | The token count from which the attention prologue takes its prefill layout becomes a switch. 256 measured neutral on 60k/150k prefill. | `E22_PROLOGUE_SPLIT` |
| 20 | `20_fp8_multi_segment_gemv.py` | `inkling2/ops/gemv.py` | Patch 10's one-launch looped q / k / v projection for the FP8 weights (`E22_DENSE_FP8` ≠ 0). Bit-identical. | `E22_FP8_MSEG` |
| 21 | `21_fp8_gemv_tiles.py` | `inkling2/ops/gemv.py` | FP8 GEMV tiles chosen by row count too: BN 16 for N ≤ 3072, BN 64 / BK 128 above 16 rows. Bit-identical. | `E22_FP8_TILES` |
| 22 | `22_route_tiles.py` | `inkling2/ops/moe.py`, `inkling2/ops/linear.py` | Narrower router GEMM tiles (24 programs instead of 12). Bit-identical; measured neutral, so off. | `E22_ROUTE_TILES` |
| 23 | `23_mxfp8_tile_attn_qlen.py` | `inkling2/ops/moe_sm120.py`, `inkling2/attention.py` | MXFP8 expert GEMM decode tile (BN, warps). Decode attention's query length clamped to the batch's tokens, so shortened verification takes a smaller BLOCK_M. Both bit-identical. | `E22_MXFP8_TILE`, `E22_ATTN_QLEN_CLAMP` |
| 24 | `24_route_maxk.py` | `inkling2/ops/moe.py` | Router top-8 by 8 max passes instead of the bitonic `tl.topk`. Bit-identical; measured 0.45% slower, so off. | `E22_ROUTE_MAXK` |
| 25 | `25_draft_fp8.py` | `inkling2/dspark.py` | Drafter only: the Markov fold through the decode GEMV instead of cuBLAS gemv. Optionally the reduced draft head in FP8. | `E22_DRAFT_FOLD`, `E22_DRAFT_FP8` |
| 26 | `26_sconv_tile.py` | `inkling2/ops/sconv.py` | Short-conv tiles: 1 token × 128 channels per program at ≤ 8 tokens (was 1 × 1024). The conv is per channel, so bit-identical. −1.0% at 1 stream. | `E22_SCONV_TILE`, `E22_SCONV_TILE_MID` |
| 27 | `27_prewait.py` | `inkling2/ops/attn_res.py`, `inkling2/ops/attention_sm90.py` | The AttnRes row kernel scores its stored sources before the PDL wait; only the last source comes from its predecessor. Bit-identical, −1.8% at 1 stream. Relies on the FP8 GEMVs not being PDL-launched or waiting before they release (`E22_FP8_PDL` keeps that order). Also an optional attention padding exit before the wait (neutral). | `E22_AR_PREWAIT`, `E22_ATTN_EARLY_EXIT` |
| 28 | `28_message_batch.py` | `inkling2/loop.py`, `inkling2/ops/attn_res.py` | Loop messages for all 12 core layers in one AttnRes launch per pass instead of 12 (row kernel, ≤ 64 tokens). Bit-identical; −0.35% at 1 stream. | `E22_MSG_BATCH` |
| 29 | `29_seq_metadata_once.py` | `inkling/nvidia/sconv_swa_attn.py` | The 48 conv-state metadata builders share one pair of seq_idx / query_start buffers; the first launches `_seq_metadata_kernel` each step and the rest reuse it (48 launches → 1). Bit-identical, −0.6% at 1 stream. `=2` is a debug mode that recomputes every skipped launch and asserts equality. | `E22_SEQ_MD_ONCE` |
| 30 | `30_pass_end_conv.py` | `inkling2/loop.py` | At the end of loop passes 0 and 1, run only the MLP short conv and skip the AttnRes mix the pass restart discards (2 launches per step). Bit-identical; neutral alone, on since patch 50 removed the copies after it. | `E22_PASS_END_CONV` |
| 31 | `31_attn_res_regs.py` | `inkling2/ops/attn_res.py` | AttnRes row kernel keeps its sources in registers between the score and mix passes, and loads the norm weight and the attention-side partial before the PDL wait. Bit-identical, −0.1% at 1 stream. Needs 27. | `E22_AR_REGS` |
| 32 | `32_pair_prewait.py` | `inkling2/ops/loop.py`, `inkling2/loop.py` | Loop controller `_pair_rms_norm` loads the (batched, patch 28) message before the PDL wait; stores stay after it. Bit-identical, −0.19% at 1 stream. Needs 28. | `E22_PAIR_PREWAIT` |
| 33 | `33_fp8_late_trigger.py` | `inkling2/ops/gemv.py` | Non-PDL FP8 GEMVs call `gdc_launch_dependents` in their last two K steps, so PDL successors (short conv, attention prologue) launch during the GEMV's tail. The GEMV still starts only after its predecessors complete. Every PDL-launched successor waits before its first store. Bit-identical, −0.66% at 1 stream; per-step GPU span 11.21 → 10.52 ms at 4 streams (profiled). | `E22_FP8_LATE_TRIGGER` |
| 34 | `34_attn_kv_prefetch.py` | `inkling2/ops/attention_sm90.py` | Decode attention prefetches its first two key blocks' K/V from earlier steps (keys < past) to L2 before the PDL wait, from step metadata and the block table. Every program waits before any exit. Bit-identical, −0.42% at 1 stream. | `E22_ATTN_PREFETCH` |
| 35 | `35_sconv_prew.py` | `inkling2/ops/sconv.py` | Decode short conv loads its 4 static tap weights before the PDL wait. Bit-identical, neutral (±0.05%), so off. | `E22_SCONV_PREW` |
| 36 | `36_prologue_prewait.py` | `inkling2/ops/sconv.py` | Attention prologue K/V programs load their four cached conv taps (earlier steps' rows, from step metadata and the block table) before the PDL wait, then wait and trigger the attention kernel. q/r programs keep the wait at entry. Bit-identical, about −0.15% at 1 stream (near the noise floor). | `E22_PRO_PREWAIT` |
| 37 | `37_combine_conv.py` | `inkling2/ops/{sconv,conv_mix}.py`, `inkling2/{sconv,loop,model}.py` | One GPU, decode batches: the post-MLP short conv sums the MoE top-k rows itself instead of a `_combine_kernel` launch (src2dst indices loaded before the PDL wait). Bit-identical but slower (+0.5%): each tap re-gathers its 8 rows, and the combine launch was already overlapped. Kept off. | `E22_COMBINE_CONV` |
| 38 | `38_mxfp8_preload.py` | `inkling2/ops/moe_sm120.py` | MXFP8 (coda) down GEMM reads its tile table and first weight K-tile before the PDL wait, as the NVFP4 one does under `E22_XPDL`. Bit-identical, neutral. Kept off. | `E22_MXFP8_PRELOAD` |
| 39 | `39_kv_taps_pair.py` | `inkling2/ops/loop_splitk.py`, `inkling2/{sconv,attention}.py` | Full-attention K and V dynamic conv taps in one split-K launch pair (S = 2, stream 1 addressed by its element distance): 16 launches fewer per decode step. Bit-identical, −0.25% at 1 stream. | `E22_KV_TAPS_PAIR` |
| 40 | `40_dspark_dump.py` | `inkling2/speculator.py` | Drafter-training tooling, opt-in: with `E22_DSPARK_DUMP=<dir>` (and `--enforce-eager`) the speculator writes every stored target-feature context row and every draft step to `<dir>` (see `drafter/`). Unset: no change. | `E22_DSPARK_DUMP` |
| 41 | `41_head_softcap.py` | `inkling2/ops/gemv.py`, `inkling2/model.py` | The final-logit softcap (`tanh(x / 30) * 30`) in the FP8 LM head GEMV's epilogue, with PyTorch's rounding points (times fp32(1/30), tanh, times 30), instead of three full-vocab PyTorch launches; the head computes only the real vocab rows so the logits stay contiguous. Decode at one GPU; other paths keep PyTorch's ops. Bit-identical, −0.17% at 1 stream. | `E22_HEAD_SOFTCAP` |
| 42 | `42_gain_forget.py` | `inkling2/ops/loop.py`, `inkling2/loop.py` | Loop message controllers: the gain/forget projection (K = 64) as a PDL Triton kernel with the tanh, in place of a cuBLAS bmm that broke the PDL chain 48 times per step; the blend then loads dest, message and its norm weight before the wait. Bitwise equal to the bmm at the served shapes (S = T = 1 keeps the bmm). Bit-identical, −2.0% at 1 stream. | `E22_GF_TRITON` |
| 43 | `43_splitk_reduce_pdl.py` | `inkling2/ops/loop_splitk.py` | Split-K down projection: the reduce kernel is PDL-launched (waits at entry, then releases its successors) and the partial kernel releases it right after its own wait; the chunk loop is unrolled with the same fixed fp32 order. Bit-identical, −0.19% at 1 stream. | `E22_SPLITK_RPDL` |
| 44 | `44_fp8_pdl_lines.py` | `inkling2/ops/gemv.py` | With `E22_FP8_PDL=1` (patch 17): `E22_FP8_PDL_LINES=N` caps the pre-wait weight prefetch at the first N 128-byte lines per row, the fused q/k/v GEMV prefetches too, and the late trigger (patch 33) stays late under PDL. Bit-identical; neutral within noise at N = 1, 2, 4. Kept off. | `E22_FP8_PDL_LINES` |
| 45 | `45_reduce_trigger_gf_wave.py` | `inkling2/ops/{loop_splitk,loop}.py` | `E22_REDUCE_EARLY`: the PDL split-K reduce releases its successors (gain/forget, attention prologue: static or earlier-step data before their waits) at entry instead of after its wait. Bit-identical, −0.8% at 1 stream (4 streams within noise). `E22_GF_WAVE`: gain/forget with 128 columns per program at 3 streams (one wave); bitwise equal, neutral, off. | `E22_REDUCE_EARLY`, `E22_GF_WAVE` |
| 46 | `46_av_locs.py` | `v1/worker/gpu/spec_decode/adaptive_verification.py` | Adaptive verification: the verify batch's logit and query offsets (two prefix sums and a fill) in one int32 Triton kernel instead of nine PyTorch launches and a host copy (one request: the non-draft count is a kernel argument). Bit-identical, −0.17% at 1 stream. | `E22_AV_LOCS` |
| 47 | `47_anchor_mix.py` | `inkling2/{speculator,nvidia/ops/dspark}.py` | DSpark context anchor: row index, tap-mix RMSNorm and store into `f_rnn` in one kernel (was seven launches). Same arithmetic as `_mix_rmsnorm_kernel`: bit-identical, −0.25% at 1 stream. | `E22_ANCHOR_MIX` |
| 48 | `48_draft_chain.py` | `inkling2/nvidia/{dspark,ops/dspark}.py` | Draft layers: Q/K norm + RoPE and SiLU-and-mul PDL-launched (wait at entry), attention output `new_empty` when every row is written (checked with a NaN-poisoned gate). Bit-identical, −0.06%. | `E22_DRAFT_CHAIN` |
| 49 | `49_draft_qkv_cache.py` | `inkling2/nvidia/{dspark,ops/dspark}.py` | Draft layers: Q/K norm + RoPE and the bf16 KV cache write in one PDL kernel that releases attention after its wait (was norm/RoPE + `reshape_and_cache_flash`). Bit-identical (`torch.equal` on qkv and cache), −0.08% on top of 48. | `E22_DRAFT_QKV_CACHE` |
| 50 | `50_pass_nocopy.py` | `inkling2/nvidia/loop.py` | Loop pass restarts without the five device copies (prelude partial clone and restore, messages bank clone): the core starts on a block boundary, so the prelude's partial is never rewritten, and the batched messages read the bank at once. The first core layer's blends load the messages after their PDL wait (the restore copy had been their barrier). Bit-identical; with `E22_PASS_END_CONV=1` (now on) −0.15% at 1 stream. | `E22_PASS_NOCOPY` |
| 51 | `51_aux_sink.py` | `inkling2/{nvidia/loop,speculator}.py` | DSpark target features copied straight into the speculator's feature buffer (no clones, no concatenation after the forward). Bit-identical, neutral, off. | `E22_AUX_SINK` |
| 52 | `52_dflash_sm120.py` | `model_executor/models/qwen3_dflash{,2}.py`, `v1/attention/backends/flashinfer.py`, `v1/worker/gpu/spec_decode/{dflash2/speculator,eagle/eagle3_utils}.py` | The DFlash 2 drafter (`incoai/Inkling-2-Mini-DFlash2`) for drafter A/B tests: PyTorch fallbacks for the context K/V ops with no SM120 kernels, Triton KV cache write in FlashInfer, and Inkling fixes (target visit ids as-is, the target's embedding norm, selector soft-cap after correction). DSpark serving is unchanged. Needs `--kernel-config` native IR ops, `custom_ops` without `silu_and_mul`, and a bf16 draft KV cache (`kv_cache_dtype: auto` in the speculative config); with patch 54 it runs under the default `E22_DENSE_FP8=2`. | — |
| 53 | `53_markov_inplace.py` | `inkling2/nvidia/{dspark,ops/dspark}.py` | DSpark Markov steps: the `rnn_proj` addmm writes into the step's dead context row (no copy before cuBLAS), and the gate kernel releases the fold GEMV at entry. Bit-identical, −0.11%. | `E22_MARKOV_IP` |
| 54 | `54_dflash_fp8.py` | `model_executor/models/qwen3_dflash2.py`, `v1/worker/gpu/spec_decode/dflash2/speculator.py` | DFlash 2 drafter linears quantized to per-row E4M3 at load (FP8 only under `E22_DENSE_FP8=2`, 0.78 GB bf16 freed) on the FP8 GEMV/GEMM, and its candidate head on the target head's FP8 copy (wired whenever the head is FP8 only). Drafts only. | `E22_DFLASH_FP8` |
| 55 | `55_dflash_fused.py` | `model_executor/models/qwen3_dflash2.py`, `v1/worker/gpu/spec_decode/dflash2/speculator.py` | DFlash 2 layers: Triton RMSNorm / add+RMSNorm, the DSpark Q/K norm + RoPE and SiLU-and-mul kernels instead of ~350 PyTorch launches per step. Drafts only. | `E22_DFLASH_FUSED` |
| 56 | `56_dflash_attn.py` | `model_executor/models/qwen3_dflash2.py` | DFlash 2 attention: fused norm + RoPE + KV cache write and the DSpark split-KV block attention instead of FA2 (no KV splits). Drafts only. | `E22_DFLASH_ATTN` |
| 57 | `57_dflash_hot_vocab.py` | `model_executor/models/qwen3_dflash2.py`, `v1/worker/gpu/spec_decode/dflash2/speculator.py` | DFlash 2 candidates from a hot vocabulary (ranked token file): faster head, but a 32K list from 124k tokens misses 8-12% of prose/JSON tokens and costs acceptance (off). | `E22_DFLASH_HOT`, `E22_DFLASH_HOT_K` |
| 58 | `58_dflash_ctx_kv.py` | `model_executor/models/qwen3_{dflash,dflash2}.py`, `v1/worker/gpu/spec_decode/dflash2/speculator.py` | DFlash 2 context K/V precompute: the fused 5-layer K/V weight FP8 only (bf16 freed) and the context norm on the Triton RMSNorm. Drafts only. | `E22_DFLASH_CTX` |
| 59 | `59_dflash_head4.py` | `model_executor/models/qwen3_dflash2.py`, `v1/worker/gpu/spec_decode/dflash2/speculator.py` | DFlash 2 candidate head on a drafter-only W4A16 copy of the head (4-bit codes, bf16 scale per 128 weights, tile-major; 0.24 GB): 280 -> ~170 us, all 201k tokens still candidates. Greedy 1x4 1.695 -> 1.655 s/stream. Drafts only. | `E22_DFLASH_HEAD4`, `E22_DFLASH_HEAD4_G` |
| 60 | `60_dflash_ctx_cache.py` | `model_executor/models/qwen3_dflash.py`, `v1/worker/gpu/spec_decode/dflash2/speculator.py` | DFlash 2 context K/V: K-norm + RoPE + cache write in one kernel per layer (patch 49's kernel with no query heads), replacing the permute copy, PyTorch norm and RoPE and five cache writes. Greedy 1x4 short 1.656 -> 1.647 s/stream. Drafts only. | `E22_DFLASH_CTX_CACHE` |
| 61 | `61_av_thresholds.py` | `v1/worker/gpu/spec_decode/adaptive_verification.py` | Adaptive-verification threshold by batch size (`E22_AV_THRESHOLDS`, entry i for i + 1 requests). serve.sh sets 0.1,0.1,0.15,0.2 for DFlash 2: bench_a T=1 at 4 streams code / prose +4-5%, 1-2 streams unchanged. Output distribution unchanged. | `E22_AV_THRESHOLDS` |
| 62 | `62_dflash_conv_norm.py` | `model_executor/models/qwen3_dflash2.py`, `v1/worker/gpu/spec_decode/dflash2/speculator.py` | DFlash 2 grouped-conv finish fused with the residual add + RMSNorm after it (10 kernels per step instead of 20), same arithmetic. Greedy 1x4 1.6462 -> 1.6440 s/stream, same hashes. Drafts unchanged. | `E22_DFLASH_CONV_NORM` |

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
| `E22_SPLITK_MAX_T` | `16` | `16` | Rows taken by patch 01's split-K kernel. `32` also takes 17..32 rows (4 streams); that changes their rounding (the greedy gate differs), so it is not the default. |
| `E22_FP8_PDL` | `0` | `0` | PDL + prefetch for the FP8 GEMV (needs `E22B_PDL=1`). Neutral. |
| `E22_MOE_TRIGGER` | `0` | `0` | Expert GEMMs release dependents after the K loop. Neutral. |
| `E22_PROLOGUE_SPLIT` | unset (2048) | unset | Attention prologue prefill-layout threshold (tokens, > 32). |
| `E22_FP8_MSEG` | `1` | `0` | One-launch looped q / k / v FP8 GEMV. |
| `E22_FP8_TILES` | `2` | `1` | Row-count-aware FP8 GEMV tiles. |
| `E22_ROUTE_TILES` | `0` | `0` | Narrower router GEMM tiles. Neutral. |
| `E22_MXFP8_TILE` | `32,2` | unset | MXFP8 expert GEMM decode tile as `BN,warps` (unset: 128, 4). |
| `E22_ATTN_QLEN_CLAMP` | `1` | `0` | Decode attention query length clamped to the batch's tokens. |
| `E22_ROUTE_MAXK` | `0` | `0` | Router top-k by max passes. Slower. |
| `E22_DRAFT_FOLD` | `1` | `0` | Markov fold via the decode GEMV (drafter only). Temperature-1 acceptance identical to stock on the benchmark seeds. |
| `E22_DRAFT_FP8` | `0` | `0` | FP8 reduced draft head (drafter only). About 0.3% faster, but its temperature-1 acceptance varied from run to run on the same seeds, so it is off. |
| `E22_SCONV_TILE` | `1,128` | unset (1,1024) | Short-conv tile at ≤ 8 tokens (`block_t,block_c`). |
| `E22_SCONV_TILE_MID` | unset (2,512) | unset | Short-conv tile at 9..256 tokens. No measurable change at 4 streams. |
| `E22_AR_PREWAIT` | `1` | `0` | AttnRes row kernel scores stored sources before the PDL wait. |
| `E22_ATTN_EARLY_EXIT` | `0` | `0` | Decode attention padding programs exit before the PDL wait. Neutral. |
| `E22_MSG_BATCH` | `1` | `0` | One AttnRes launch for a pass's loop messages. Bit-identical, −0.35% at 1 stream. |
| `E22_SEQ_MD_ONCE` | `1` | `0` | Conv sequence metadata once per step (`2`: debug check, syncs). |
| `E22_PASS_END_CONV` | `1` | `0` | Pass-end visits skip the discarded AttnRes mix (sm_120). |
| `E22_AR_REGS` | `1` | `0` | AttnRes sources in registers, more loads before the wait. |
| `E22_PAIR_PREWAIT` | `1` | `0` | Controller message loaded before the PDL wait. |
| `E22_SPLITK_PDL` | `1` | `0` | `files/loop_splitk.py`: split-K `down` partial kernel PDL-launched, first weight tile before the wait. Bit-identical, −0.14%. |
| `E22_SPLITK_FUSE` | `0` | `0` | Split-K reduce in the last partial CTA (atomic counter) instead of a second launch. Bit-identical but +0.7% slower. |
| `E22_FP8_LATE_TRIGGER` | `1` | `0` | FP8 GEMVs release PDL dependents in their last two K steps. |
| `E22_ATTN_PREFETCH` | `1` | `0` | Decode attention K/V L2 prefetch before the PDL wait. |
| `E22_SCONV_PREW` | `0` | `0` | Short-conv static weights before the PDL wait. Neutral. |
| `E22_SPLITK_PF` | `1` | `0` | `files/loop_splitk.py`: L2-prefetch the rest of the partial kernel's weight chunk before the wait (needs `E22_SPLITK_PDL`). −0.3%. |
| `E22_SPLITK_RTRIG` | `1` | `0` | `files/loop_splitk.py`: the non-PDL reduce kernel releases its PDL successors at entry (like patch 33). −0.7%; with `E22_SPLITK_PF` −1.06%. |
| `E22_PRO_PREWAIT` | `1` | `0` | Prologue K/V cached conv taps before the PDL wait. |
| `E22_COMBINE_CONV` | `0` | `0` | MoE combine inside the post-MLP short conv (slower; see patch 37). |
| `E22_MXFP8_PRELOAD` | `0` | `0` | MXFP8 down GEMM first weight tile before the PDL wait (neutral). |
| `E22_KV_TAPS_PAIR` | `1` | `0` | K/V dynamic conv taps in one split-K launch pair. |
| `E22_HEAD_SOFTCAP` | `1` | `0` | LM head softcap in the FP8 GEMV epilogue. |
| `E22_GF_TRITON` | `1` | `0` | Message gain/forget as a PDL Triton kernel (see patch 42). |
| `E22_SPLITK_RPDL` | `1` | `0` | Split-K down reduce kernel PDL-launched (needs `E22_SPLITK_PDL`). |
| `E22_FP8_PDL_LINES` | `0` | `0` | Bounded FP8 GEMV prefetch under `E22_FP8_PDL=1` (neutral). |
| `E22_REDUCE_EARLY` | `1` | `0` | Split-K reduce releases its PDL successors at entry. |
| `E22_GF_WAVE` | `0` | `0` | One-wave gain/forget tiles at 3 streams (neutral). |
| `E22_AV_LOCS` | `1` | `0` | Verify-batch offsets in one kernel. |
| `E22_ANCHOR_MIX` | `1` | `0` | Draft context anchor in one kernel. |
| `E22_DRAFT_CHAIN` | `1` | `0` | Draft layer kernels PDL-launched; no zero fill of attention output. |
| `E22_DRAFT_QKV_CACHE` | `1` | `0` | Draft norm/RoPE + KV cache write fused (needs `E22_DRAFT_CHAIN=1`). |
| `E22_PASS_NOCOPY` | `1` | `0` | Loop pass restarts without copies (needs `E22_MSG_BATCH=1` for the bank). |
| `E22_AUX_SINK` | `0` | `0` | Target features written in place into the speculator buffer (neutral). |
| `E22_MARKOV_IP` | `1` | `0` | In-place Markov `rnn_proj` + early gate release. |
| `E22_DFLASH_FP8` | `1` | `0` | DFlash 2 drafter on FP8 (patch 54). |
| `E22_DFLASH_FUSED` | `1` | `0` | DFlash 2 fused Triton layers (patch 55). |
| `E22_DFLASH_ATTN` | `1` | `0` | DFlash 2 split-KV block attention (patch 56, with 55). |
| `E22_DFLASH_CTX` | `1` | `0` | DFlash 2 context K/V on FP8 + Triton norm (patch 58). |
| `E22_DFLASH_HEAD4` | `1` | `0` | DFlash 2 4-bit candidate head (patch 59); `E22_DFLASH_HEAD4_G` group size (128). |
| `E22_DFLASH_CTX_CACHE` | `1` | `0` | DFlash 2 fused context K/V cache write (patch 60). |
| `E22_AV_THRESHOLDS` | unset (serve.sh: `0.1,0.1,0.15,0.2` for DFlash 2) | unset | Verification threshold by batch size (patch 61); overrides `E22_AV_THRESHOLD`. |
| `E22_DFLASH_CONV_NORM` | `1` | `0` | DFlash 2 conv finish + residual + RMSNorm in one kernel (patch 62). |
| `E22_DFLASH_HOT` | unset | unset | Ranked token file for the DFlash 2 hot-vocabulary head (patch 57); `E22_DFLASH_HOT_K` rows (32768). |
| `THINK_NUDGE_*` | `AT=pause BASE=6 MAX=18 START=5000 PER1K=2 CAP=12000 DEBUG=0` | — | ThinkNudge soft thinking budget (see `think_nudge/`). Drop `--logits-processors` from the serve command to disable it. |
| `TRITON_CACHE_DIR` | `/root/.cache/triton` | — | Keep `/root/.cache` on a volume (`serve.sh` does). A server whose Triton cache is cold compiles kernels during its first long prompt. That first long prefill runs at about 60% speed. |

Patches 00, 01 and 16 have no switch:
- 00 is required on sm_120.
- 01 changes only the summation order of one small projection.
- 16 only acts on the three profile words.

To build without one of them, delete its line from the Dockerfile. Patches 03-62 do not depend on 01.
Patch 17 needs 05, 07 and 15; 20 needs 10, 15 and 17; 21 needs 20.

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
- one fused kernel for the sm_120 short conv + AttnRes mix (`conv_mix`), one program per token. It was
  bit-identical but about 3% slower than the two launches it replaces. A (queries, tokens)-grid version with an
  atomic hand-off for the in-place residual diverged under real PDL overlap.
