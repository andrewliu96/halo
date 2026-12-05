#!/usr/bin/env bash
# Stage 4B+ Hybrid (antigravity): Joint Contrastive GRPO + Served-Context RFT on HF Jobs 1x H200.
#
# Mounts:
#   /outputs -> private bucket northwoodsystems/halo-runs (rw)
# Inputs (staged under checkpoints/stage4b-antigravity/stage_hybrid/):
#   overlay.tar.gz               guardian/ + jinja-templates/ from stage4b-antigravity branch
#   hybrid_grpo_episodes.jsonl   26 balanced G=4 mixed (pass, fail) groups (104 eps)
#   hybrid_rft_episodes.jsonl    96 unique non-mixed verified passing tasks across all 8 languages
#   hybrid_val_episodes.jsonl    8 held-out real-CVE passing tasks (disjoint from GRPO & RFT)
#   opencode_parity20.jsonl      20 real opencode@1.18.35 prompts for Gate 2 parity check
# Outputs (uploaded explicitly via `hf buckets sync/cp`, never relying on mount flush at exit):
#   hf://buckets/northwoodsystems/halo-runs/checkpoints/stage4b-antigravity/hybrid-mid/
#   hf://buckets/northwoodsystems/halo-runs/checkpoints/stage4b-antigravity/hybrid-final/
#   hf://buckets/northwoodsystems/halo-runs/checkpoints/stage4b-antigravity/hybrid_train_summary.json
#   hf://buckets/northwoodsystems/halo-runs/checkpoints/stage4b-antigravity/hybrid_train_log.jsonl
set -euo pipefail

STAGE=/outputs/checkpoints/stage4b-antigravity/stage_hybrid
PREV_FINAL=/outputs/checkpoints/stage4b-antigravity/final
BUCKET_URI=hf://buckets/northwoodsystems/halo-runs/checkpoints/stage4b-antigravity
BASE=/tmp/work/models/qwen3.8-27b-super-merged
TIME_BUDGET_MIN="${TIME_BUDGET_MIN:-78}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HALO_FLA_L2NORM_FIXED_NB=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace
# CRITICAL: Keep HF_HOME strictly on local /tmp (never on /outputs bucket!)
export HF_HOME=/tmp/work/hf
unset FLA_DISABLE_BACKEND_DISPATCH || true

mkdir -p /tmp/work/hf /tmp/work/models /tmp/work/stage /tmp/work/prev_final
echo "=== [0] GPU + code overlay ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cp "$STAGE/overlay.tar.gz" /tmp/work/stage/
tar -xzf /tmp/work/stage/overlay.tar.gz -C /workspace
cp "$STAGE/hybrid_grpo_episodes.jsonl" "$STAGE/hybrid_rft_episodes.jsonl" "$STAGE/hybrid_val_episodes.jsonl" /tmp/work/stage/
if [ -f "$STAGE/opencode_parity20.jsonl" ]; then
  cp "$STAGE/opencode_parity20.jsonl" /tmp/work/stage/
fi
if [ -f "$PREV_FINAL/adapter_model.safetensors" ]; then
  cp -r "$PREV_FINAL/"* /tmp/work/prev_final/ || true
fi

cd /workspace
python3 -c "import torch, transformers, peft, halo; from halo.kernels.fla_launch import apply_fla_launch_options; apply_fla_launch_options(); print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"

echo "=== [0b] Storage preflight: verify 700 MB bucket upload BEFORE spending GPU time ==="
head -c "$(( ${PREFLIGHT_MB:-700} * 1024 * 1024 ))" /dev/urandom > /tmp/work/_preflight_ag.bin
if ! hf buckets cp /tmp/work/_preflight_ag.bin "$BUCKET_URI/_preflight_ag.bin"; then
  echo "=== PREFLIGHT FAILED: bucket rejected upload; aborting before GPU train ==="
  exit 5
fi
hf buckets remove "${BUCKET_URI#hf://buckets/}/_preflight_ag.bin" --yes || true
rm -f /tmp/work/_preflight_ag.bin

echo "=== [1] Exact FP32->BF16 merge of base_super in background (overlapped with CPU row build) ==="
python3 /workspace/guardian/merge_lora_fp32.py \
  --base Qwen/Qwen3.8-27B \
  --adapter harness-hub/Qwen3.8-27B-super-adapter \
  --out "$BASE" --device cuda --skip-if-exists > /tmp/work/merge.log 2>&1 &
MERGE_PID=$!

echo "=== [2] CPU served-context row build + [3] Stage 4B+ Hybrid GRPO+RFT Training ==="
set +e
python3 /workspace/guardian/stage4b_antigravity_hybrid_trainer.py \
  --data-dir /tmp/work/stage \
  --base "$BASE" \
  --tokenizer Qwen/Qwen3.8-27B \
  --wait-for "$BASE/merge_receipt.json" \
  --work /tmp/work/hybrid \
  --bucket-uri "$BUCKET_URI" \
  --parity-jsonl /tmp/work/stage/opencode_parity20.jsonl \
  --prev-final-dir /tmp/work/prev_final \
  --max-row-tokens 62000 \
  --grpo-opencode-share 0.25 \
  --rft-opencode-share 0.3334 \
  --rows-per-step 6 \
  --lr 1.0e-5 \
  --lambda-rft 0.50 \
  --kl-beta 0.04 \
  --time-budget-min "$TIME_BUDGET_MIN" \
  ${EXTRA_ARGS:-}
RC=$?
set -e

wait "$MERGE_PID" || true
tail -n 5 /tmp/work/merge.log || true
hf buckets cp /tmp/work/merge.log "$BUCKET_URI/hybrid_merge.log" || true
echo "=== Bucket contents after explicit upload ==="
hf buckets list "${BUCKET_URI#hf://buckets/}" -R || true
echo "=== STAGE 4B+ HYBRID (antigravity) EXIT rc=$RC ==="
exit $RC
