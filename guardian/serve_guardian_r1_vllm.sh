#!/usr/bin/env bash
set -euo pipefail

# Merge Qwen/Qwen3.8-27B + super-adapter + Stage 3A SFT + Stage 3B DPO in exact FP32->BF16
# on local 3TB H200 NVMe (~3 min), then serve standalone FP8 via vLLM 0.32.0 on port 8000.

export HF_HOME=/tmp/work/hf
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p /tmp/work/hf /tmp/work/m1_super /tmp/work/m2_sft /tmp/work/guardian-27b-r1 /tmp/work/adapters

echo "=== [0/4] GPU & Python check ==="
nvidia-smi
VLLM_BIN="$(command -v vllm)"
VLLM_PY="$(head -n 1 "$VLLM_BIN" | sed 's/^#!//' | awk '{print $1}')"
if [ ! -x "$VLLM_PY" ]; then
  VLLM_PY="$(command -v python3 || command -v python)"
fi
echo "VLLM_BIN=$VLLM_BIN VLLM_PY=$VLLM_PY"
"$VLLM_PY" -c "import torch, safetensors, huggingface_hub; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "=== [1/4] Merge Qwen/Qwen3.8-27B + harness-hub/Qwen3.8-27B-super-adapter ==="
"$VLLM_PY" /guardian/merge_lora_fp32.py \
  --base Qwen/Qwen3.8-27B \
  --adapter harness-hub/Qwen3.8-27B-super-adapter \
  --out /tmp/work/m1_super

echo "=== [2/4] Merge Stage 3A SFT LoRA (checkpoint-99) ==="
cp -r /outputs/adapters/sft-lora/checkpoint-99 /tmp/work/adapters/sft-ckpt-99
"$VLLM_PY" /guardian/merge_lora_fp32.py \
  --base /tmp/work/m1_super \
  --adapter /tmp/work/adapters/sft-ckpt-99 \
  --out /tmp/work/m2_sft
rm -rf /tmp/work/m1_super

echo "=== [3/4] Merge Stage 3B DPO LoRA (checkpoint-46) -> Guardian-27B-R1 ==="
cp -r /outputs/adapters/dpo-lora/checkpoint-46 /tmp/work/adapters/dpo-ckpt-46
"$VLLM_PY" /guardian/merge_lora_fp32.py \
  --base /tmp/work/m2_sft \
  --adapter /tmp/work/adapters/dpo-ckpt-46 \
  --out /tmp/work/guardian-27b-r1
rm -rf /tmp/work/m2_sft

# Ensure serving uses the exact Qwen3.8 chat_template.jinja from training
cp /tmp/work/adapters/dpo-ckpt-46/chat_template.jinja /tmp/work/guardian-27b-r1/chat_template.jinja

echo "=== [4/4] Launch vLLM 0.32.0 FP8 Server on :8000 ==="
exec vllm serve /tmp/work/guardian-27b-r1 \
  --served-model-name guardian-1.0-qwen3.8-27b \
  --host 0.0.0.0 \
  --port 8000 \
  --quantization fp8 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3
