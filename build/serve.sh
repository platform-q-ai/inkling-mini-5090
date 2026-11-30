#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Platform Q AI
# Serve Inkling 2 Mini with the standard configuration on one RTX 5090.
#   build/serve.sh <model dir> [port]
# The model dir is a local copy of thinkingmachines/Inkling-2-Mini (it holds the DSpark drafter as mtp.safetensors).
# Optional environment:
#   IMAGE          image tag              (default inkling-2-mini-5090)
#   NAME           container name         (default inkling-2-mini)
#   MAX_MODEL_LEN  longest request, tokens (default 344064; the KV pool is ~380k tokens at this setting)
#   CACHE_VOLUME   docker volume for compile caches (Triton, torch.compile); keep it so restarts start warm
#                  (default inkling-2-mini-cache)
#   EXTRA_ENV      extra "-e K=V" switches, space separated, e.g. "E22_DENSE_FP8=0" (see build/BUILD.md)
#   DRAFTER        dflash2 (default) or dspark
#   DFLASH2        local copy of incoai/Inkling-2-Mini-DFlash2 for DRAFTER=dflash2
#                  (default: Inkling-2-Mini-DFlash2 next to the model dir)
set -euo pipefail
MODEL=${1:?usage: serve.sh <model dir> [port]}
PORT=${2:-8000}
IMAGE=${IMAGE:-inkling-2-mini-5090}
NAME=${NAME:-inkling-2-mini}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-344064}
CACHE_VOLUME=${CACHE_VOLUME:-inkling-2-mini-cache}
DRAFTER=${DRAFTER:-dflash2}
case "$PORT" in *[!0-9]*|"") echo "port must be a number"; exit 2;; esac
case "$MAX_MODEL_LEN" in *[!0-9]*|"") echo "MAX_MODEL_LEN must be a number"; exit 2;; esac
[ -f "$MODEL/config.json" ] && [ -f "$MODEL/mtp.safetensors" ] || { echo "$MODEL: no config.json / mtp.safetensors"; exit 2; }
MODEL=$(cd "$MODEL" && pwd)
DFLASH2=${DFLASH2:-$(dirname "$MODEL")/Inkling-2-Mini-DFlash2}
SPEC='{"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic", "enable_adaptive_verification": true}'
DRAFT=(); OPS=(); ENVS=()
case "$DRAFTER" in dflash2|dspark) ;; *) echo "DRAFTER must be dflash2 or dspark"; exit 2;; esac
if [ "$DRAFTER" = dflash2 ]; then
  [ -f "$DFLASH2/config.json" ] || { echo "$DFLASH2: no config.json (download incoai/Inkling-2-Mini-DFlash2, set DFLASH2, or DRAFTER=dspark)"; exit 2; }
  DRAFT=(-v "$(cd "$DFLASH2" && pwd):/draft:ro")
  ENVS=(-e E22_AV_THRESHOLDS=0.1,0.1,0.15,0.2)  # verification threshold by batch size (patch 61); EXTRA_ENV can override
  SPEC='{"method": "dflash", "model": "/draft", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic", "enable_adaptive_verification": true, "kv_cache_dtype": "auto"}'
  # sm_120: no compiled vLLM norm / RoPE / SiLU kernels in this image for the drafter's fallback paths
  OPS=(--compilation-config '{"custom_ops": ["all", "-silu_and_mul"]}'
       --kernel-config '{"ir_op_priority": {"rms_norm": ["native"], "fused_add_rms_norm": ["native"], "rotary_embedding": ["native"], "rotary_embedding_query_only": ["native"]}}')
fi
for kv in ${EXTRA_ENV:-}; do
  case "$kv" in E22*=*|THINK_NUDGE_*=*|VLLM_*=*|HF_*=*) ENVS+=(-e "$kv");; *) echo "EXTRA_ENV: not a known switch: $kv"; exit 2;; esac
done
docker run -d --name "$NAME" --gpus all --ipc=host -p "$PORT:8000" \
  -v "$MODEL:/model:ro" "${DRAFT[@]}" -v "$CACHE_VOLUME:/root/.cache" -e HF_HUB_OFFLINE=1 "${ENVS[@]}" "$IMAGE" \
  --model /model --served-model-name inkling-2-mini --host 0.0.0.0 --port 8000 \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 4 --max-num-batched-tokens 1024 \
  --kv-cache-dtype fp8 --enable-prefix-caching \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  --default-chat-template-kwargs '{"reasoning_effort":0.2}' \
  --speculative-config "$SPEC" "${OPS[@]}" \
  --logits-processors think_nudge.adapters.vllm_processor:ThinkNudge >/dev/null
echo "started $NAME; waiting for http://127.0.0.1:$PORT/v1/models (first start compiles kernels, a few minutes)"
for _ in $(seq 180); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
    docker logs "$NAME" 2>&1 | grep -E "GPU KV cache size" | tail -1; echo "serving on port $PORT"; exit 0
  fi
  [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = true ] || { docker logs "$NAME" 2>&1 | tail -20; echo "container exited"; exit 1; }
  sleep 10
done
echo "not ready after 30 min; see docker logs $NAME"; exit 1
