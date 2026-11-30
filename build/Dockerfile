# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
#
# Inkling 2 Mini on one RTX 5090 (sm_120): vLLM's Inkling 2 image + the patches in build/patches, in apply order.
# Build context: the repository root (build.sh does this):
#   docker build -f build/Dockerfile -t inkling-2-mini-5090 .
# Every patch is an anchored source edit of the installed vLLM package and fails the build unless each anchor occurs
# exactly once, so a changed base image cannot be patched silently. See build/BUILD.md.

# The public vLLM image with Inkling 2 support, pinned by digest.
ARG BASE_IMAGE=vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e
FROM ${BASE_IMAGE}

COPY build/patches/ /tmp/patches/
COPY build/files/ /tmp/files/
COPY build/data/draft-vocab-16384.txt /opt/e22a/draft-vocab-16384.txt

# 00-10: sm_120 cache ops, split-K loop controller, adaptive verification, reduced draft vocab, conv taps + PDL,
# MoE decode tiles, FP8 dense (weight-only decode GEMV), GEMV up to 32 rows, loop-norm PDL, multi-segment GEMV.
RUN set -e; V=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))"); D=$V/models/inkling2/nvidia/ops \
 && python3 -I /tmp/patches/00_sm120_cache_ops.py \
 && cp /tmp/files/loop_splitk.py $D/loop_splitk.py && python3 -I /tmp/patches/01_loop_splitk.py \
 && python3 -I /tmp/patches/02_adaptive_verification.py \
 && python3 -I /tmp/patches/03_draft_vocab.py \
 && cp /tmp/files/e22b_flags.py $D/e22b_flags.py && cp /tmp/files/fused_gate.py $D/fused_gate.py \
 && python3 -I /tmp/patches/04_gate_taps.py && python3 -I /tmp/patches/05_pdl.py \
 && python3 -I /tmp/patches/06_moe_tiles.py && python3 -I /tmp/patches/07_fp8_dense.py \
 && python3 -I /tmp/patches/08_gemv_max_m.py \
 && python3 -I /tmp/patches/09_pdl_loop_norms.py && python3 -I /tmp/patches/10_multi_segment_gemv.py

# 11: the loop message-gate chain as one CUDA cluster kernel (E22_GATE, off by default), compiled here for sm_120.
ENV TORCH_CUDA_ARCH_LIST=12.0
RUN set -e; mkdir -p /opt/e22gate && cp /tmp/files/e22gate/* /opt/e22gate/ \
 && cd /opt/e22gate && python3 -I patch_gate.py \
 && python3 -c "import sys; sys.path.insert(0, '/opt/e22gate'); import e22_gate; e22_gate.module_verbose(); print('e22_gate built')"

# 12-62: MoE down-GEMM PDL, local-attention splits, split-combine loads, FP8-only dense weights + W8A8 prefill,
# reasoning-effort profiles, FP8 GEMV PDL, MoE GEMM triggers, prologue split threshold,
# FP8 multi-segment q/k/v GEMV, FP8 GEMV tiles by row count, router GEMM tiles, MXFP8 decode tile / attention query-length switches, router top-k by max passes, drafter FP8 head / Markov fold GEMV, short-conv decode tile, work before the PDL wait, loop messages once per pass, conv sequence metadata once per step, no discarded pass-end mix, AttnRes sources in registers, controller message before the wait, FP8 GEMV late PDL trigger, attention K/V L2 prefetch, short-conv weights before the wait, prologue cached taps before the wait, MoE combine inside the short conv, MXFP8 down GEMM first weight tile before the wait, K/V dynamic taps in one split-K launch pair; 40 is opt-in drafter-training dump tooling; 41 LM head softcap in the GEMV epilogue, 42 message gain/forget as a PDL Triton kernel, 43 split-K reduce PDL-launched, 44 bounded FP8 GEMV prefetch under PDL, 45 early reduce trigger + one-wave gain/forget, 46 verify offsets in one kernel, 47 draft context anchor in one kernel, 48 draft layer PDL chain, 49 draft norm/RoPE + KV cache write fused, 50 loop pass restarts without copies, 51 target features written in place, 52 DFlash2 drafter for Inkling on sm_120 (A/B tests), 53 in-place Markov rnn_proj, 54-56 the DFlash 2 drafter on FP8 GEMVs, fused Triton layers and split-KV block attention, 57 its hot-vocabulary candidate head (off), 58 its context K/V on FP8, 59 its 4-bit candidate head, 60 its fused context K/V cache write, 61 the verification threshold by batch size, 62 DFlash 2's conv
# finish fused into the norm after it.
RUN set -e; V=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))"); N=$V/models/inkling2/nvidia \
 && python3 -I /tmp/patches/12_moe_down_pdl.py && python3 -I /tmp/patches/13_local_attention_splits.py \
 && python3 -I /tmp/patches/14_split_combine_loads.py && python3 -I /tmp/patches/15_fp8_full.py \
 && python3 -I /tmp/patches/16_effort_profiles.py \
 && python3 -I /tmp/patches/17_fp8_gemv_pdl.py && python3 -I /tmp/patches/18_moe_triggers.py \
 && python3 -I /tmp/patches/19_prologue_split.py && python3 -I /tmp/patches/20_fp8_multi_segment_gemv.py && python3 -I /tmp/patches/21_fp8_gemv_tiles.py \
 && python3 -I /tmp/patches/22_route_tiles.py && python3 -I /tmp/patches/23_mxfp8_tile_attn_qlen.py \
 && python3 -I /tmp/patches/24_route_maxk.py && python3 -I /tmp/patches/25_draft_fp8.py && python3 -I /tmp/patches/26_sconv_tile.py && python3 -I /tmp/patches/27_prewait.py \
 && python3 -I /tmp/patches/28_message_batch.py && python3 -I /tmp/patches/29_seq_metadata_once.py \
 && python3 -I /tmp/patches/30_pass_end_conv.py && python3 -I /tmp/patches/31_attn_res_regs.py \
 && python3 -I /tmp/patches/32_pair_prewait.py && python3 -I /tmp/patches/33_fp8_late_trigger.py \
 && python3 -I /tmp/patches/34_attn_kv_prefetch.py && python3 -I /tmp/patches/35_sconv_prew.py \
 && python3 -I /tmp/patches/36_prologue_prewait.py \
 && python3 -I /tmp/patches/37_combine_conv.py \
 && python3 -I /tmp/patches/38_mxfp8_preload.py \
 && python3 -I /tmp/patches/39_kv_taps_pair.py \
 && python3 -I /tmp/patches/40_dspark_dump.py \
 && python3 -I /tmp/patches/41_head_softcap.py \
 && python3 -I /tmp/patches/42_gain_forget.py \
 && python3 -I /tmp/patches/43_splitk_reduce_pdl.py \
 && python3 -I /tmp/patches/44_fp8_pdl_lines.py \
 && python3 -I /tmp/patches/45_reduce_trigger_gf_wave.py \
 && python3 -I /tmp/patches/46_av_locs.py \
 && python3 -I /tmp/patches/47_anchor_mix.py \
 && python3 -I /tmp/patches/48_draft_chain.py \
 && python3 -I /tmp/patches/49_draft_qkv_cache.py \
 && python3 -I /tmp/patches/50_pass_nocopy.py \
 && python3 -I /tmp/patches/51_aux_sink.py \
 && python3 -I /tmp/patches/52_dflash_sm120.py \
 && python3 -I /tmp/patches/53_markov_inplace.py \
 && python3 -I /tmp/patches/54_dflash_fp8.py \
 && python3 -I /tmp/patches/55_dflash_fused.py \
 && python3 -I /tmp/patches/56_dflash_attn.py \
 && python3 -I /tmp/patches/57_dflash_hot_vocab.py \
 && python3 -I /tmp/patches/58_dflash_ctx_kv.py \
 && python3 -I /tmp/patches/59_dflash_head4.py \
 && python3 -I /tmp/patches/60_dflash_ctx_cache.py \
 && python3 -I /tmp/patches/61_av_thresholds.py \
 && python3 -I /tmp/patches/62_dflash_conv_norm.py \
 && python3 -m py_compile $N/loop.py $N/sconv.py $N/attention.py $N/model.py $N/dspark.py $V/models/inkling2/speculator.py \
    $N/ops/gemv.py $N/ops/linear.py $N/ops/loop.py $N/ops/loop_splitk.py $N/ops/attention.py $N/ops/attn_res.py \
    $N/ops/sconv.py $N/ops/moe_sm120.py $N/ops/fused_gate.py $N/ops/e22b_flags.py $N/ops/e22_gate.py \
    $V/v1/worker/gpu/model_runner.py $V/entrypoints/openai/chat_completion/serving.py \
 && rm -r /tmp/patches /tmp/files

# ThinkNudge (the thinking-budget logits processor, ../think_nudge), importable as think_nudge.
COPY think_nudge/ /opt/think-nudge/think_nudge/
ENV PYTHONPATH=/opt/think-nudge

# Shipped defaults = the standard configuration (each overridable with docker run -e; BUILD.md lists the stock value).
ENV E22_AV_THRESHOLD=0.1 E22_AV_MIN=1 E22_DRAFT_VOCAB=/opt/e22a/draft-vocab-16384.txt \
    E22B_FUSE_GATE=0 E22B_SPLITK_TAPS=1 E22B_PDL=1 E22B_PDL_CHAIN=1 \
    E22_MOE_TILES=1 E22_MSEG=1 E22_PDL2=1 E22_XPDL=1 E22_LSPLIT=1 E22_CMB=1 \
    E22_DENSE_FP8=2 E22_GEMV_MAX_M=32 E22_FP8_MSEG=1 E22_FP8_TILES=2 E22_ATTN_QLEN_CLAMP=1 E22_MXFP8_TILE=32,2 E22_DRAFT_FOLD=1 E22_SCONV_TILE=1,128 E22_AR_PREWAIT=1 E22_MSG_BATCH=1 E22_SEQ_MD_ONCE=1 E22_AR_REGS=1 E22_PAIR_PREWAIT=1 E22_SPLITK_PDL=1 E22_FP8_LATE_TRIGGER=1 E22_ATTN_PREFETCH=1 E22_SPLITK_PF=1 E22_SPLITK_RTRIG=1 E22_PRO_PREWAIT=1 E22_KV_TAPS_PAIR=1 E22_HEAD_SOFTCAP=1 E22_GF_TRITON=1 E22_SPLITK_RPDL=1 E22_REDUCE_EARLY=1 E22_AV_LOCS=1 E22_ANCHOR_MIX=1 E22_DRAFT_CHAIN=1 E22_DRAFT_QKV_CACHE=1 E22_PASS_NOCOPY=1 E22_PASS_END_CONV=1 E22_MARKOV_IP=1 \
    E22_DFLASH_FP8=1 E22_DFLASH_FUSED=1 E22_DFLASH_ATTN=1 E22_DFLASH_CTX=1 E22_DFLASH_HEAD4=1 E22_DFLASH_CTX_CACHE=1 E22_DFLASH_CONV_NORM=1 \
    THINK_NUDGE_AT=pause THINK_NUDGE_BASE=6 THINK_NUDGE_MAX=18 THINK_NUDGE_START=5000 THINK_NUDGE_PER1K=2 \
    THINK_NUDGE_CAP=12000 THINK_NUDGE_DEBUG=0 \
    TRITON_CACHE_DIR=/root/.cache/triton VLLM_NO_USAGE_STATS=1
