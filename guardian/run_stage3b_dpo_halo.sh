#!/usr/bin/env bash
set -euo pipefail

# Halo Stage 3B Hard-Negative Patch DPO + Exact Merge + Hub Upload on 1x HF H200.
# Consumes our completed Stage 3A SFT adapter from /outputs/adapters/sft-lora/checkpoint-99.

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/tmp/work/hf
export HF_DATASETS_CACHE=/tmp/work/hf_datasets
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
unset FLA_DISABLE_BACKEND_DISPATCH || true

mkdir -p /tmp/work/hf /tmp/work/models /tmp/work/checkpoints /outputs/adapters /outputs/logs

echo "=== [0/5] Environment, Competition Halo Overlay & GPU check ==="
nvidia-smi
cd /workspace
if [ -f /guardian/halo_competition_overlay.tar.gz ]; then
  tar -xzf /guardian/halo_competition_overlay.tar.gz -C /workspace
fi
python3 -c "import torch, transformers, trl, peft; from halo.kernels.gated_delta_backward import uses_torch_gated_backward; print('torch', torch.__version__, 'transformers', transformers.__version__, 'trl', trl.__version__, 'torch_gated_bwd=', uses_torch_gated_backward())"

echo "=== [1/5] Exact FP32->BF16 merge: Qwen/Qwen3.8-27B + super-adapter ==="
python3 /guardian/merge_lora_fp32.py \
  --base Qwen/Qwen3.8-27B \
  --adapter harness-hub/Qwen3.8-27B-super-adapter \
  --out /tmp/work/models/qwen3.8-27b-super-merged

echo "=== [2/5] Exact FP32->BF16 merge: super-merged + Stage 3A SFT LoRA ==="
mkdir -p /tmp/work/sft-lora
cp -r /outputs/adapters/sft-lora/* /tmp/work/sft-lora/
python3 /guardian/merge_lora_fp32.py \
  --base /tmp/work/models/qwen3.8-27b-super-merged \
  --adapter /tmp/work/sft-lora \
  --out /tmp/work/models/guardian-27b-sft-merged

echo "=== [3/5] Halo Stage 3B Hard-Negative Patch DPO (Pure BF16 LoRA, 1x H200) ==="
halo launch dpo /guardian/configs/dpo_guardian_qwen3.8_27b_lora.yaml 2>&1 | tee /outputs/logs/stage3b_dpo.log

echo "=== [3b/5] Backup DPO LoRA adapter to bucket & private HF repo ==="
mkdir -p /outputs/adapters/dpo-lora
cp -r /tmp/work/checkpoints/guardian-27b-dpo-lora/* /outputs/adapters/dpo-lora/
hf upload northwoodsystems/guardian-27b-halo /tmp/work/checkpoints/guardian-27b-dpo-lora adapters/dpo-lora --repo-type model || true

echo "=== [4/5] Exact FP32->BF16 merge: sft-merged + DPO LoRA -> Guardian-27B-R1 ==="
python3 /guardian/merge_lora_fp32.py \
  --base /tmp/work/models/guardian-27b-sft-merged \
  --adapter /tmp/work/checkpoints/guardian-27b-dpo-lora \
  --out /tmp/work/models/guardian-27b-r1-merged

echo "=== [5/5] Upload standalone merged Guardian-27B-R1 to northwoodsystems/guardian-27b-halo ==="
hf upload northwoodsystems/guardian-27b-halo /tmp/work/models/guardian-27b-r1-merged . --repo-type model
echo "=== STAGE 3B HALO DPO + GUARDIAN-27B-R1 UPLOAD COMPLETE ==="
