#!/usr/bin/env bash
# Stage 6 Colab H100/G4 vLLM FP8 Serving Launcher (reuses cached base_super merge across steps).
# Usage:
#   HF_TOKEN=... ADAPTER_SUBPATH=NONE SERVED_MODEL_NAME=base-super bash stage6_colab_serve.sh
#   HF_TOKEN=... ADAPTER_SUBPATH=checkpoints/stage6-hard-cwe/s6-r1-soup SERVED_MODEL_NAME=guardian-s6-r1 bash stage6_colab_serve.sh
set -euo pipefail

ADAPTER_SUBPATH="${ADAPTER_SUBPATH:-NONE}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-base-super}"
STAGE_URI="${STAGE_URI:-hf://buckets/northwoodsystems/halo-runs/checkpoints/stage6-hard-cwe/stage_s6}"
BUCKET_ROOT="${BUCKET_ROOT:-hf://buckets/northwoodsystems/halo-runs}"
WORK="/content/work"
VENV="/content/venvs/vllm"
OVERLAY="$WORK/overlay"
BASE="$WORK/models/qwen3.8-27b-super-merged"
MERGED="$WORK/models/active-merged"
ADAP="$WORK/adapter"

export HF_HOME="$WORK/hf"
export HF_XET_HIGH_PERFORMANCE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export CUDA_HOME=/usr/local/cuda
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="/usr/local/cuda/bin:$HOME/.local/bin:$VENV/bin:$PATH"

mkdir -p "$WORK/hf" "$WORK/models" "$OVERLAY" "$ADAP"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /

echo "=== [0] Stop any existing vLLM process ==="
pkill -9 -f "vllm serve" || true
pkill -9 -f "VLLM::EngineCore" || true
sleep 2

echo "=== [1] Ensure uv + isolated Python 3.12 vLLM venv ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [ ! -x "$VENV/bin/vllm" ]; then
  uv venv --python 3.12 "$VENV"
  uv pip install --python "$VENV/bin/python" --upgrade \
    "vllm==0.32.0" "peft>=0.22.0" "huggingface-hub>=1.0.0" "hf-transfer" "safetensors"
fi
# Ensure hf CLI is available
command -v hf >/dev/null 2>&1 || ln -sf "$VENV/bin/hf" "$HOME/.local/bin/hf"

echo "=== [2] Pull latest code overlay from HF bucket ==="
hf buckets cp "$STAGE_URI/overlay.tar.gz" "$WORK/overlay.tar.gz"
tar -xzf "$WORK/overlay.tar.gz" -C "$OVERLAY"

echo "=== [3] Merge base_super ONCE (reused across all eval/train steps) ==="
if [ ! -f "$BASE/merge_receipt.json" ]; then
  "$VENV/bin/python" "$OVERLAY/guardian/merge_lora_fp32.py" \
    --base Qwen/Qwen3.8-27B \
    --adapter harness-hub/Qwen3.8-27B-super-adapter \
    --out "$BASE" --device cuda --skip-if-exists
  # Reclaim ~54 GB raw base download cache while keeping tokenizer/super-merged intact
  rm -rf "$HF_HOME/hub/models--Qwen--Qwen3.8-27B" || true
  df -h /
fi

if [ -z "$ADAPTER_SUBPATH" ] || [ "$ADAPTER_SUBPATH" = "NONE" ]; then
  echo "=== [4] Serving base_super directly (${SERVED_MODEL_NAME}) ==="
  SERVE_PATH="$BASE"
else
  echo "=== [4] Sync & FP32->BF16 merge adapter ${ADAPTER_SUBPATH} ==="
  rm -rf "$ADAP" "$MERGED"
  mkdir -p "$ADAP"
  hf buckets sync "${BUCKET_ROOT}/${ADAPTER_SUBPATH}" "$ADAP"
  ls -lh "$ADAP"
  "$VENV/bin/python" "$OVERLAY/guardian/merge_lora_fp32.py" \
    --base "$BASE" \
    --adapter "$ADAP" \
    --out "$MERGED" --device cuda --local-only
  SERVE_PATH="$MERGED"
fi

echo "=== [5] Launching vLLM FP8 on 127.0.0.1:8000 (${SERVED_MODEL_NAME}) ==="
exec "$VENV/bin/vllm" serve "$SERVE_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 127.0.0.1 \
  --port 8000 \
  --quantization fp8 \
  --language-model-only \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --chat-template "$OVERLAY/jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"
