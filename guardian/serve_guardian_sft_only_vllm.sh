#!/usr/bin/env bash
set -euo pipefail

# Merge Qwen/Qwen3.8-27B + harness-hub/Qwen3.8-27B-super-adapter + Stage 3A SFT ONLY (NO DPO!)
# in exact FP32->BF16 on local 3TB H200 NVMe (~2.5 min), then serve standalone FP8 via vLLM 0.32.0 on :8000.

export HF_HOME=/tmp/work/hf
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p /tmp/work/hf /tmp/work/m1_super /tmp/work/guardian-27b-sft-only /tmp/work/adapters

echo "=== [0/3] GPU & Python check ==="
nvidia-smi
VLLM_BIN="$(command -v vllm)"
VLLM_PY="$(head -n 1 "$VLLM_BIN" | sed 's/^#!//' | awk '{print $1}')"
if [ ! -x "$VLLM_PY" ]; then
  VLLM_PY="$(command -v python3 || command -v python)"
fi
echo "VLLM_BIN=$VLLM_BIN VLLM_PY=$VLLM_PY"
"$VLLM_PY" -c "import torch, safetensors, huggingface_hub; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "=== [1/3] Merge Qwen/Qwen3.8-27B + harness-hub/Qwen3.8-27B-super-adapter ==="
"$VLLM_PY" /guardian/merge_lora_fp32.py \
  --base Qwen/Qwen3.8-27B \
  --adapter harness-hub/Qwen3.8-27B-super-adapter \
  --out /tmp/work/m1_super

echo "=== [2/3] Merge Stage 3A SFT LoRA ONLY (checkpoint-99, alpha_dpo=0.0) ==="
cp -r /outputs/adapters/sft-lora/checkpoint-99 /tmp/work/adapters/sft-ckpt-99
"$VLLM_PY" /guardian/merge_lora_fp32.py \
  --base /tmp/work/m1_super \
  --adapter /tmp/work/adapters/sft-ckpt-99 \
  --out /tmp/work/guardian-27b-sft-only
rm -rf /tmp/work/m1_super

# Use exact Qwen3.8 chat_template.jinja from training
cp /tmp/work/adapters/sft-ckpt-99/chat_template.jinja /tmp/work/guardian-27b-sft-only/chat_template.jinja

echo "=== [3/3] Launch vLLM 0.32.0 FP8 Server on :8000 ==="
exec vllm serve /tmp/work/guardian-27b-sft-only \
  --served-model-name guardian-sft-only-qwen3.8-27b \
  --host 0.0.0.0 \
  --port 8000 \
  --quantization fp8 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3
