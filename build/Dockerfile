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

# 12-16: MoE down-GEMM PDL, local-attention splits, split-combine loads, FP8-only dense weights + W8A8 prefill,
# reasoning-effort profiles.
RUN set -e; V=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))"); N=$V/models/inkling2/nvidia \
 && python3 -I /tmp/patches/12_moe_down_pdl.py && python3 -I /tmp/patches/13_local_attention_splits.py \
 && python3 -I /tmp/patches/14_split_combine_loads.py && python3 -I /tmp/patches/15_fp8_full.py \
 && python3 -I /tmp/patches/16_effort_profiles.py \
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
    E22_DENSE_FP8=2 E22_GEMV_MAX_M=32 \
    THINK_NUDGE_AT=pause THINK_NUDGE_BASE=6 THINK_NUDGE_MAX=18 THINK_NUDGE_START=5000 THINK_NUDGE_PER1K=2 \
    THINK_NUDGE_CAP=12000 THINK_NUDGE_DEBUG=0 \
    TRITON_CACHE_DIR=/root/.cache/triton VLLM_NO_USAGE_STATS=1
