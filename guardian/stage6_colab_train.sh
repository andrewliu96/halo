#!/usr/bin/env bash
# Stage 6 Colab H100 (80GB) / G4 (96GB) Training Launcher (4-bit NF4 QLoRA + SDPA + Weight-Space Souping).
# Reuses cached /content/work/models/qwen3.8-27b-super-merged and pushes all checkpoints to HF bucket.
set -euo pipefail

CHECKPOINT_GROUP="${CHECKPOINT_GROUP:-stage6-hard-cwe}"
RUN_NAME="${RUN_NAME:-s6-r1}"
FILE_PREFIX="${FILE_PREFIX:-s6}"
STAGE_SUBDIR="${STAGE_SUBDIR:-stage_s6}"
LR="${LR:-2.5e-5}"
KL_BETA="${KL_BETA:-0.015}"
LAMBDA_RFT="${LAMBDA_RFT:-0.70}"
LORA_R="${LORA_R:-64}"
LORA_ALPHA="${LORA_ALPHA:-128}"
MAX_ROW_TOKENS="${MAX_ROW_TOKENS:-56000}"
TIME_BUDGET_MIN="${TIME_BUDGET_MIN:-240}"
RESUME_BUCKET_REL="${RESUME_BUCKET_REL:-}"
SOUP_ALPHAS="${SOUP_ALPHAS:-0.50,0.65,0.80,0.90,1.00}"

WORK="/content/work"
VENV="/content/venvs/halo"
OVERLAY="$WORK/overlay"
STAGE_LOCAL="$WORK/stage_${FILE_PREFIX}"
BASE="$WORK/models/qwen3.8-27b-super-merged"
BUCKET_URI="hf://buckets/northwoodsystems/halo-runs/checkpoints/${CHECKPOINT_GROUP}"
STAGE_URI="${BUCKET_URI}/${STAGE_SUBDIR}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HALO_FLA_L2NORM_FIXED_NB=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$OVERLAY"
export HF_HOME="$WORK/hf"
export HF_XET_HIGH_PERFORMANCE=1
export CUDA_HOME=/usr/local/cuda
export PATH="/usr/local/cuda/bin:$HOME/.local/bin:$VENV/bin:$PATH"
unset FLA_DISABLE_BACKEND_DISPATCH || true

mkdir -p "$WORK/hf" "$WORK/models" "$OVERLAY" "$STAGE_LOCAL" "$WORK/train_${RUN_NAME}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== [0] Stop any running vLLM server & free active-merged disk ==="
pkill -f "vllm serve" || true
rm -rf "$WORK/models/active-merged" || true
sleep 2
df -h /

echo "=== [1] Ensure uv + isolated Python 3.12 Halo training venv ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.12 "$VENV"
  uv pip install --python "$VENV/bin/python" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    "torch>=2.11.0,<2.12.0" \
    "transformers>=5.24.1,<5.25.0" \
    "peft>=0.22.0,<0.23.0" \
    "accelerate>=1.11.0,<1.12.0" \
    "bitsandbytes>=0.49.2,<0.50.0" \
    "flash-linear-attention==0.6.0" "fla-core==0.6.0" \
    "huggingface-hub>=1.0.0,<2.0.0" \
    "datasets>=5.0.1,<6.0.0" \
    "safetensors" "scipy" "pydantic" "typer" "einops" "pyyaml" "tqdm" "numpy" "packaging" "ninja" "setuptools" "wheel" \
    "rich" "omegaconf" "pillow" "regex" "sentencepiece" "tiktoken" "protobuf" "hf-transfer" "backoff" "click" "boto3" \
    "trl==1.14.2" "liger-kernel==0.8.4" "ruamel-yaml==0.19.1" "tabulate==0.9.0" "wandb==0.25.1" "openai==1.109.1"
  # Optional fast causal-conv1d CUDA extension (DeltaNet falls back cleanly to PyTorch conv1d if unavailable)
  uv pip install --python "$VENV/bin/python" --no-build-isolation --no-deps "causal-conv1d==1.6.2.post1" || true
fi
command -v hf >/dev/null 2>&1 || ln -sf "$VENV/bin/hf" "$HOME/.local/bin/hf"

echo "=== [2] Sync Stage 6 data + code overlay from HF bucket ==="
hf buckets sync "$STAGE_URI" "$STAGE_LOCAL"
tar -xzf "$STAGE_LOCAL/overlay.tar.gz" -C "$OVERLAY"

echo "=== [3] Ensure base_super merge exists ==="
if [ ! -f "$BASE/merge_receipt.json" ]; then
  "$VENV/bin/python" "$OVERLAY/guardian/merge_lora_fp32.py" \
    --base Qwen/Qwen3.8-27B \
    --adapter harness-hub/Qwen3.8-27B-super-adapter \
    --out "$BASE" --device cuda --skip-if-exists
  rm -rf "$HF_HOME/hub/models--Qwen--Qwen3.8-27B" || true
fi

RESUME_ARG=""
if [ -n "$RESUME_BUCKET_REL" ]; then
  rm -rf "$WORK/resume_adap" && mkdir -p "$WORK/resume_adap"
  hf buckets sync "hf://buckets/northwoodsystems/halo-runs/${RESUME_BUCKET_REL}" "$WORK/resume_adap"
  RESUME_ARG="--resume-adapter $WORK/resume_adap"
fi

echo "=== [4] Verify Halo + FLA + BnB stack ==="
cd "$OVERLAY"
"$VENV/bin/python" -c "import torch, transformers, peft, bitsandbytes, fla, halo; from halo.kernels.fla_launch import apply_fla_launch_options; apply_fla_launch_options(); print('OK', torch.__version__, transformers.__version__, peft.__version__, bitsandbytes.__version__)"

echo "=== [5] Launch Stage 6 Training (${RUN_NAME}, QLoRA 4-bit NF4 + SDPA, r=${LORA_R}, max_row=${MAX_ROW_TOKENS}) ==="
"$VENV/bin/python" "$OVERLAY/guardian/stage4c_antigravity_trainer.py" \
  --data-dir "$STAGE_LOCAL" \
  --file-prefix "$FILE_PREFIX" \
  --run-name "$RUN_NAME" \
  --base "$BASE" \
  --tokenizer "$BASE" \
  --work "$WORK/train_${RUN_NAME}" \
  --bucket-uri "$BUCKET_URI" \
  --parity-jsonl "$STAGE_LOCAL/opencode_parity20.jsonl" \
  --max-row-tokens "$MAX_ROW_TOKENS" \
  --rows-per-step 6 \
  --episode-token-norm \
  --lora-r "$LORA_R" \
  --lora-alpha "$LORA_ALPHA" \
  --attn-impl sdpa \
  --load-in-4bit \
  --lr "$LR" \
  --lambda-rft "$LAMBDA_RFT" \
  --kl-beta "$KL_BETA" \
  --soup-alphas "$SOUP_ALPHAS" \
  --time-budget-min "$TIME_BUDGET_MIN" \
  $RESUME_ARG \
  ${EXTRA_ARGS:-}
