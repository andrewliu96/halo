#!/usr/bin/env bash
set -euo pipefail

# End-to-end Halo Stage 3 (SFT -> Merge -> Hard-Negative DPO -> Merge) on 1x HF H200.
# Mounts:
#   /guardian -> read-only local guardian/ folder (scripts + configs)
#   /outputs  -> private HF bucket northwoodsystems/halo-runs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/tmp/work/hf
export HF_DATASETS_CACHE=/tmp/work/hf_datasets
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
unset FLA_DISABLE_BACKEND_DISPATCH || true

mkdir -p /tmp/work/hf /tmp/work/models /tmp/work/checkpoints /outputs/adapters /outputs/logs

echo "=== [0/6] Environment, Competition Halo Overlay & GPU check ==="
nvidia-smi
cd /workspace
if [ -f /guardian/halo_competition_overlay.tar.gz ]; then
  echo "[setup] Applying Halo competition-branch overlay (includes Hopper FLA gated-delta backward fix 67a433bb)..."
  tar -xzf /guardian/halo_competition_overlay.tar.gz -C /workspace
fi
python3 -c "import torch, transformers, trl, peft; from halo.kernels.gated_delta_backward import uses_torch_gated_backward; print('torch', torch.__version__, 'transformers', transformers.__version__, 'trl', trl.__version__, 'peft', peft.__version__, 'torch_gated_bwd=', uses_torch_gated_backward())"

# Ensure flash-linear-attention is present for fast Triton GatedDeltaNet on Qwen3.8-27B
if ! python3 -c "import fla" 2>/dev/null; then
  echo "[setup] Installing flash-linear-attention for Qwen3.8 GatedDeltaNet kernels..."
  uv pip install --system --no-deps flash-linear-attention || pip install --no-deps flash-linear-attention || true
fi
python3 -c "import fla; print('fla', getattr(fla, '__version__', 'installed'))" 2>/dev/null || echo "[warn] fla not available, using fallback"

echo "=== [1/6] Exact FP32->BF16 merge: Qwen/Qwen3.8-27B + super-adapter ==="
python3 /guardian/merge_lora_fp32.py \
  --base Qwen/Qwen3.8-27B \
  --adapter harness-hub/Qwen3.8-27B-super-adapter \
  --out /tmp/work/models/qwen3.8-27b-super-merged \
  --skip-if-exists

echo "=== [2/6] Halo Stage 3A SFT (Pure BF16 LoRA, 1x H200) ==="
halo launch sft /guardian/configs/sft_guardian_qwen3.8_27b_lora.yaml 2>&1 | tee /outputs/logs/stage3a_sft.log

echo "=== [2b/6] Backup SFT LoRA adapter to bucket & private HF repo ==="
mkdir -p /outputs/adapters/sft-lora
cp -r /tmp/work/checkpoints/guardian-27b-sft-lora/* /outputs/adapters/sft-lora/
hf upload northwoodsystems/guardian-27b-halo /tmp/work/checkpoints/guardian-27b-sft-lora adapters/sft-lora --repo-type model || true

echo "=== [3/6] Exact FP32->BF16 merge: super-merged + SFT LoRA ==="
python3 /guardian/merge_lora_fp32.py \
  --base /tmp/work/models/qwen3.8-27b-super-merged \
  --adapter /tmp/work/checkpoints/guardian-27b-sft-lora \
  --out /tmp/work/models/guardian-27b-sft-merged

echo "=== [4/6] Halo Stage 3B Hard-Negative Patch DPO (Pure BF16 LoRA, 1x H200) ==="
halo launch dpo /guardian/configs/dpo_guardian_qwen3.8_27b_lora.yaml 2>&1 | tee /outputs/logs/stage3b_dpo.log

echo "=== [4b/6] Backup DPO LoRA adapter to bucket & private HF repo ==="
mkdir -p /outputs/adapters/dpo-lora
cp -r /tmp/work/checkpoints/guardian-27b-dpo-lora/* /outputs/adapters/dpo-lora/
hf upload northwoodsystems/guardian-27b-halo /tmp/work/checkpoints/guardian-27b-dpo-lora adapters/dpo-lora --repo-type model || true

echo "=== [5/6] Exact FP32->BF16 merge: sft-merged + DPO LoRA -> Guardian-27B-R1 ==="
python3 /guardian/merge_lora_fp32.py \
  --base /tmp/work/models/guardian-27b-sft-merged \
  --adapter /tmp/work/checkpoints/guardian-27b-dpo-lora \
  --out /tmp/work/models/guardian-27b-r1-merged

echo "=== [6/6] Persist merged Guardian-27B-R1 to HF bucket & Hub ==="
hf upload northwoodsystems/guardian-27b-halo /tmp/work/models/guardian-27b-r1-merged . --repo-type model
echo "=== STAGE 3 HALO SFT+DPO COMPLETE ==="
