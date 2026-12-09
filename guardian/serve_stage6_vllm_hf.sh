#!/usr/bin/env bash
# Stage 6 HF Jobs vLLM FP8 Server (rtx-pro-6000 96GB Blackwell @ $2.75/hr or h200 @ $5.00/hr).
# Supports:
#   - ADAPTER_SUBPATH=VANILLA  -> raw unmodified Qwen/Qwen3.8-27B (Halo ft-hf vanilla baseline)
#   - ADAPTER_SUBPATH=NONE     -> merged Qwen/Qwen3.8-27B + harness-hub/Qwen3.8-27B-super-adapter
#   - ADAPTER_SUBPATH=<path>   -> exact FP32->BF16 merged (base_super + HF bucket LoRA adapter)
set -euo pipefail

ADAPTER_SUBPATH="${ADAPTER_SUBPATH:-checkpoints/stage6-hard-cwe/s6-r4-purerft-soup}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-guardian-s6-r4-purerft-soup}"
STAGE_SUBPATH="${STAGE_SUBPATH:-checkpoints/stage6-hard-cwe/stage_s6_r4_purerft}"
STAGE="/outputs/${STAGE_SUBPATH}"
BASE="/tmp/work/models/qwen3.8-27b-super-merged"
MERGED="/tmp/work/models/qwen3.8-27b-active-merged"

export HF_HOME=/tmp/work/hf
export HF_XET_HIGH_PERFORMANCE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export CUDA_HOME=/usr/local/cuda
export PATH="/usr/local/cuda/bin:${PATH}"
export VLLM_USE_FLASHINFER_SAMPLER=0

mkdir -p /tmp/work/hf /tmp/work/models /tmp/work/overlay
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h / /tmp

echo "=== [0] Extract code overlay (merge_lora_fp32.py + qwen3.8 chat template) ==="
tar -xzf "$STAGE/overlay.tar.gz" -C /tmp/work/overlay

if [ "$ADAPTER_SUBPATH" = "VANILLA" ]; then
  echo "=== [1] Serving raw unmodified Qwen/Qwen3.8-27B (VANILLA baseline, NO adapter) ==="
  SERVE_PATH="Qwen/Qwen3.8-27B"
else
  echo "=== [1] Exact FP32->BF16 merge of base_super ==="
  python3 /tmp/work/overlay/guardian/merge_lora_fp32.py \
    --base Qwen/Qwen3.8-27B \
    --adapter harness-hub/Qwen3.8-27B-super-adapter \
    --out "$BASE" --device cuda --skip-if-exists
  rm -rf /tmp/work/hf/hub/models--Qwen--Qwen3.8-27B || true

  if [ -z "$ADAPTER_SUBPATH" ] || [ "$ADAPTER_SUBPATH" = "NONE" ]; then
    echo "=== [2] Serving base_super directly ==="
    SERVE_PATH="$BASE"
  else
    ADAP_SRC="/outputs/${ADAPTER_SUBPATH}"
    echo "=== [2] Exact FP32->BF16 merge of ${ADAP_SRC} onto base_super ==="
    ls -lh "$ADAP_SRC"
    python3 /tmp/work/overlay/guardian/merge_lora_fp32.py \
      --base "$BASE" \
      --adapter "$ADAP_SRC" \
      --out "$MERGED" --device cuda --local-only
    rm -rf "$BASE"
    SERVE_PATH="$MERGED"
  fi
fi

echo "=== [3] Launching vLLM FP8 on port 8000 (${SERVED_MODEL_NAME} from ${SERVE_PATH}) ==="
exec vllm serve "$SERVE_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 0.0.0.0 \
  --port 8000 \
  --quantization fp8 \
  --language-model-only \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --chat-template /tmp/work/overlay/jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja
