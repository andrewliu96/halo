#!/usr/bin/env bash
# Stage 4C Big Risk (antigravity): Native-OpenCode + Guardian Hybrid GRPO+RFT + Weight-Space Souping on HF Jobs 1x H200.
set -euo pipefail

CHECKPOINT_GROUP="${CHECKPOINT_GROUP:-stage4c-antigravity}"
RUN_NAME="${RUN_NAME:-big-risk-r1}"
FILE_PREFIX="${FILE_PREFIX:-r1}"
STAGE_SUBDIR="${STAGE_SUBDIR:-stage_r1}"
PREV_CHAMP_REL="${PREV_CHAMP_REL:-checkpoints/stage4b-antigravity/hybrid-final}"
LR="${LR:-2.5e-5}"
KL_BETA="${KL_BETA:-0.02}"
LAMBDA_RFT="${LAMBDA_RFT:-0.50}"
TIME_BUDGET_MIN="${TIME_BUDGET_MIN:-190}"
RESUME_BUCKET_REL="${RESUME_BUCKET_REL:-}"
BEH_R1_BUCKET_REL="${BEH_R1_BUCKET_REL:-}"
BEH_R2_BUCKET_REL="${BEH_R2_BUCKET_REL:-}"

STAGE="/outputs/checkpoints/${CHECKPOINT_GROUP}/${STAGE_SUBDIR}"
PREV_CHAMP="/outputs/${PREV_CHAMP_REL}"
BUCKET_URI="hf://buckets/northwoodsystems/halo-runs/checkpoints/${CHECKPOINT_GROUP}"
BASE="/tmp/work/models/qwen3.8-27b-super-merged"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HALO_FLA_L2NORM_FIXED_NB=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace
export HF_HOME=/tmp/work/hf
unset FLA_DISABLE_BACKEND_DISPATCH || true

mkdir -p /tmp/work/hf /tmp/work/models /tmp/work/stage /tmp/work/prev_champ /tmp/work/resume_adap /tmp/work/beh_r1 /tmp/work/beh_r2
echo "=== [0] GPU + code overlay (${RUN_NAME}) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cp "$STAGE/overlay.tar.gz" /tmp/work/stage/
tar -xzf /tmp/work/stage/overlay.tar.gz -C /workspace
cp "$STAGE/${FILE_PREFIX}_grpo_episodes.jsonl" "$STAGE/${FILE_PREFIX}_rft_episodes.jsonl" "$STAGE/${FILE_PREFIX}_val_episodes.jsonl" /tmp/work/stage/
if [ -f "$STAGE/${FILE_PREFIX}_val_contrast_episodes.jsonl" ]; then
  cp "$STAGE/${FILE_PREFIX}_val_contrast_episodes.jsonl" /tmp/work/stage/
fi
if [ -f "$STAGE/opencode_parity20.jsonl" ]; then
  cp "$STAGE/opencode_parity20.jsonl" /tmp/work/stage/
fi
if [ -f "$PREV_CHAMP/adapter_model.safetensors" ]; then
  cp -r "$PREV_CHAMP/"* /tmp/work/prev_champ/ || true
fi
RESUME_ARG=""
if [ -n "$RESUME_BUCKET_REL" ]; then
  cp -r "/outputs/${RESUME_BUCKET_REL}/"* /tmp/work/resume_adap/
  ls -lh /tmp/work/resume_adap/
  RESUME_ARG="--resume-adapter /tmp/work/resume_adap"
fi
BEH_ARGS=""
BEH_PAIRS=()
if [ -n "$BEH_R1_BUCKET_REL" ] && [ -f "/outputs/${BEH_R1_BUCKET_REL}/adapter_model.safetensors" ]; then
  cp -r "/outputs/${BEH_R1_BUCKET_REL}/"* /tmp/work/beh_r1/
  BEH_PAIRS+=("big_risk_r1=/tmp/work/beh_r1")
fi
if [ -n "$BEH_R2_BUCKET_REL" ] && [ -f "/outputs/${BEH_R2_BUCKET_REL}/adapter_model.safetensors" ]; then
  cp -r "/outputs/${BEH_R2_BUCKET_REL}/"* /tmp/work/beh_r2/
  BEH_PAIRS+=("big_risk_r2=/tmp/work/beh_r2")
  BEH_ARGS="$BEH_ARGS --br2-soup-dir /tmp/work/beh_r2"
fi
if [ "${#BEH_PAIRS[@]}" -gt 0 ]; then
  BEH_CSV=$(IFS=,; echo "${BEH_PAIRS[*]}")
  BEH_ARGS="--behavior-adapters $BEH_CSV $BEH_ARGS"
fi

cd /workspace
python3 -c "import torch, transformers, peft, halo; from halo.kernels.fla_launch import apply_fla_launch_options; apply_fla_launch_options(); print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"

echo "=== [0b] Storage preflight: verify 700 MB bucket upload BEFORE GPU training ==="
head -c "$(( ${PREFLIGHT_MB:-700} * 1024 * 1024 ))" /dev/urandom > /tmp/work/_preflight_4c.bin
if ! hf buckets cp /tmp/work/_preflight_4c.bin "$BUCKET_URI/_preflight_4c.bin"; then
  echo "=== PREFLIGHT FAILED: bucket rejected upload ==="
  exit 5
fi
hf buckets remove "${BUCKET_URI#hf://buckets/}/_preflight_4c.bin" --yes || true
rm -f /tmp/work/_preflight_4c.bin

echo "=== [1] Exact FP32->BF16 merge of base_super in background ==="
python3 /workspace/guardian/merge_lora_fp32.py \
  --base Qwen/Qwen3.8-27B \
  --adapter harness-hub/Qwen3.8-27B-super-adapter \
  --out "$BASE" --device cuda --skip-if-exists > /tmp/work/merge.log 2>&1 &
MERGE_PID=$!

echo "=== [2] CPU served-context row build + [3] Stage 4C Training + Souping Sweep ==="
set +e
python3 /workspace/guardian/stage4c_antigravity_trainer.py \
  --data-dir /tmp/work/stage \
  --file-prefix "$FILE_PREFIX" \
  --run-name "$RUN_NAME" \
  --base "$BASE" \
  --tokenizer Qwen/Qwen3.8-27B \
  --wait-for "$BASE/merge_receipt.json" \
  --work /tmp/work/stage4c \
  --bucket-uri "$BUCKET_URI" \
  --parity-jsonl /tmp/work/stage/opencode_parity20.jsonl \
  --prev-champion-dir /tmp/work/prev_champ \
  --max-row-tokens 62000 \
  --rows-per-step 6 \
  --lr "$LR" \
  --lambda-rft "$LAMBDA_RFT" \
  --kl-beta "$KL_BETA" \
  --time-budget-min "$TIME_BUDGET_MIN" \
  $RESUME_ARG \
  $BEH_ARGS \
  ${EXTRA_ARGS:-}
RC=$?
set -e

wait "$MERGE_PID" || true
tail -n 5 /tmp/work/merge.log || true
hf buckets cp /tmp/work/merge.log "$BUCKET_URI/${RUN_NAME}_merge.log" || true
echo "=== Bucket contents after explicit upload ==="
hf buckets list "${BUCKET_URI#hf://buckets/}" -R || true
echo "=== STAGE 4C (${RUN_NAME}) EXIT rc=$RC ==="
exit $RC
