#!/usr/bin/env bash
# Stage 4C Big Risk Round 2: Serve FP32->BF16 merged (base_super + adapter) in Blackwell/Hopper FP8 on HF Jobs 1x H200.
# Run with: hf jobs run --detach --flavor h200 --timeout 5h --expose-public 8000 --secrets HF_TOKEN -e VLLM_API_KEY=... -e ADAPTER_SUBPATH=...
set -euo pipefail

ADAPTER_SUBPATH="${ADAPTER_SUBPATH:-checkpoints/stage4c-antigravity/big-risk-r1-soup}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-guardian-stage4c-r1}"
VLLM_API_KEY="${VLLM_API_KEY:?VLLM_API_KEY must be set}"
STAGE="/outputs/checkpoints/stage4c-antigravity/stage_r1"
BASE="/tmp/work/models/qwen3.8-27b-super-merged"
MERGED="/tmp/work/models/qwen3.8-27b-stage4c-merged"
ADAP="/tmp/work/adapter"

export HF_HOME=/tmp/work/hf
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p /tmp/work/hf /tmp/work/models "$ADAP" /tmp/work/overlay
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== [0] Extract code overlay (merge_lora_fp32.py + qwen3.8 chat template) ==="
tar -xzf "$STAGE/overlay.tar.gz" -C /tmp/work/overlay

echo "=== [1] Exact FP32->BF16 merge of base_super ==="
python3 /tmp/work/overlay/guardian/merge_lora_fp32.py \
  --base Qwen/Qwen3.8-27B \
  --adapter harness-hub/Qwen3.8-27B-super-adapter \
  --out "$BASE" --device cuda --skip-if-exists

echo "=== [2] Sync & FP32->BF16 merge of ${ADAPTER_SUBPATH} ==="
hf buckets sync "hf://buckets/northwoodsystems/halo-runs/${ADAPTER_SUBPATH}" "$ADAP"
ls -lh "$ADAP"
python3 /tmp/work/overlay/guardian/merge_lora_fp32.py \
  --base "$BASE" \
  --adapter "$ADAP" \
  --out "$MERGED" --device cuda --local-only

# Free base_super disk space before vLLM boot
rm -rf "$BASE"

echo "=== [3] Launching vLLM FP8 on port 8000 (${SERVED_MODEL_NAME}) ==="
exec vllm serve "$MERGED" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 0.0.0.0 \
  --port 8000 \
  --api-key "$VLLM_API_KEY" \
  --quantization fp8 \
  --language-model-only \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --chat-template /tmp/work/overlay/jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja
