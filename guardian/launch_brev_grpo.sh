#!/usr/bin/env bash
set -euo pipefail

# Turnkey Multi-GPU Halo Stage 4 Async Environmental GRPO Launcher for NVIDIA Brev
# Supports:
#   - 2x H200 (141GB): GPU 0 = BF16 vLLM rollout server (TP=1), GPU 1 = Halo LoRA GRPO learner (DP=1)
#   - 4x H100 (80GB):  GPUs 0,1 = BF16 vLLM rollout server (TP=2), GPUs 2,3 = Halo LoRA GRPO learner (DP=2)
#   - 4x H200 (141GB): GPU 0 = BF16 vLLM rollout server (TP=1), GPUs 1,2,3 = Halo LoRA GRPO learner (DP=3)
#
# Required env vars:
#   HF_TOKEN             - Hugging Face token (read private datasets + upload checkpoints to bucket)
#   WHITECIRCLE_API_KEY  - White Circle API key for live `view: full` 8-policy trajectory checklists
#   MODAL_TOKEN_ID / MODAL_TOKEN_SECRET (when sandbox_backend=modal; or pass --docker-local for host Docker)
#
# Usage:
#   bash guardian/launch_brev_grpo.sh [config.yaml]

CONFIG="${1:-guardian/configs/grpo_env_guardian_qwen3.8_27b_modal.yaml}"
WORKSPACE="${HALO_WORKSPACE:-/workspace}"
WORK_DIR="${GUARDIAN_WORK_DIR:-/tmp/work}"
MERGED_BASE="${WORK_DIR}/models/qwen3.8-27b-super-merged"
VLLM_PORT="${VLLM_PORT:-8000}"
HF_BUCKET_DEST="${HF_BUCKET_DEST:-hf://buckets/northwoodsystems/halo-runs/checkpoints/r2-grpo}"

export HF_HOME="${WORK_DIR}/hf"
export PYTHONPATH="${WORKSPACE}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export DIST_NCCL_TIMEOUT_MINUTES="${DIST_NCCL_TIMEOUT_MINUTES:-90}"
export HALO_WHITECIRCLE_CHUNK_EVENTS="${HALO_WHITECIRCLE_CHUNK_EVENTS:-4}"
export HALO_WHITECIRCLE_CHUNK_DELAY_S="${HALO_WHITECIRCLE_CHUNK_DELAY_S:-1.1}"
export PYTHONUNBUFFERED=1

mkdir -p "${HF_HOME}" "${WORK_DIR}/models" "${WORK_DIR}/logs" "${WORK_DIR}/checkpoints"

echo "=== [1/5] Pre-flight GPU & Secrets Check ==="
: "${HF_TOKEN:?HF_TOKEN must be set}"
: "${WHITECIRCLE_API_KEY:?WHITECIRCLE_API_KEY must be set}"
: "${OPENROUTER_HALO_API_KEY:?OPENROUTER_HALO_API_KEY must be set for OpenRouter Opus 5.5 Judge}"
export OPENROUTER_API_KEY="${OPENROUTER_API_KEY:-${OPENROUTER_HALO_API_KEY}}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

NUM_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
echo "Detected ${NUM_GPUS} GPU(s) with ${GPU_MEM_MB} MiB VRAM each."

if [ "${NUM_GPUS}" -lt 2 ]; then
  echo "ERROR: Async Environmental GRPO requires >= 2 GPUs (vLLM rollout server + Halo trainer)." >&2
  exit 1
fi

# Auto-select optimal vLLM vs trainer GPU split unless overridden by VLLM_GPUS / TRAIN_GPUS
if [ -z "${VLLM_GPUS:-}" ] || [ -z "${TRAIN_GPUS:-}" ]; then
  if [ "${GPU_MEM_MB}" -ge 120000 ]; then
    # H200/B200 (141GB+): 1 GPU easily holds 55GB BF16 Qwen3.8-27B + 75GB KV cache!
    VLLM_GPUS="0"
    VLLM_TP=1
    TRAIN_GPUS=$(seq -s, 1 $((NUM_GPUS - 1)))
    TRAIN_NPROC=$((NUM_GPUS - 1))
  elif [ "${NUM_GPUS}" -ge 4 ]; then
    # 4x H100 (80GB): TP=2 for BF16 vLLM (28GB wt/GPU + 45GB KV/GPU), DP=2 for trainer
    VLLM_GPUS="0,1"
    VLLM_TP=2
    TRAIN_GPUS=$(seq -s, 2 $((NUM_GPUS - 1)))
    TRAIN_NPROC=$((NUM_GPUS - 2))
  else
    # 2x H100 (80GB): tight fit — TP=1 BF16 (55GB wt + ~18GB KV), DP=1 trainer
    VLLM_GPUS="0"
    VLLM_TP=1
    TRAIN_GPUS="1"
    TRAIN_NPROC=1
  fi
else
  VLLM_TP=$(echo "${VLLM_GPUS}" | awk -F',' '{print NF}')
  TRAIN_NPROC=$(echo "${TRAIN_GPUS}" | awk -F',' '{print NF}')
fi
echo "GPU split: vLLM(TP=${VLLM_TP})=[${VLLM_GPUS}] | Halo Trainer(DP=${TRAIN_NPROC})=[${TRAIN_GPUS}]"

echo "=== [2/5] Verify Qwen3.8 Hopper GatedDeltaNet Fix & Dependencies ==="
python3 - <<'PY'
import guardian.cve_env  # noqa: F401
from halo.environments.registry import get_registered_environments
assert "guardian_cve" in get_registered_environments(), "guardian_cve failed to register"
import whitecircle
print("OK: guardian_cve registered; whitecircle SDK importable.")
PY

echo "=== [3/5] Merge Qwen/Qwen3.8-27B + super-adapter (Exact FP32->BF16 on Local NVMe) ==="
if [ ! -f "${MERGED_BASE}/config.json" ]; then
  python3 "${WORKSPACE}/guardian/merge_lora_fp32.py" \
    --base Qwen/Qwen3.8-27B \
    --adapter harness-hub/Qwen3.8-27B-super-adapter \
    --out "${MERGED_BASE}"
else
  echo "Reusing existing merged base at ${MERGED_BASE}"
fi

echo "=== [4/5] Start BF16 vLLM Rollout Server on GPU(s) [${VLLM_GPUS}] :${VLLM_PORT} ==="
VLLM_LOG="${WORK_DIR}/logs/vllm_rollout.log"
CUDA_VISIBLE_DEVICES="${VLLM_GPUS}" vllm serve "${MERGED_BASE}" \
  --host 0.0.0.0 \
  --port "${VLLM_PORT}" \
  --tensor-parallel-size "${VLLM_TP}" \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --chat-template "${WORKSPACE}/jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja" \
  --weight-transfer-config '{"backend":"nccl"}' \
  --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs \
  > "${VLLM_LOG}" 2>&1 &
VLLM_PID=$!

cleanup() {
  echo "[cleanup] Stopping vLLM server (pid=${VLLM_PID}) and syncing final checkpoints..."
  kill "${VLLM_PID}" 2>/dev/null || true
  if [ -d "${WORK_DIR}/checkpoints/guardian-27b-r2-grpo" ] && command -v hf >/dev/null 2>&1; then
    hf buckets sync "${WORK_DIR}/checkpoints/guardian-27b-r2-grpo" "${HF_BUCKET_DEST}" || true
  fi
}
trap cleanup EXIT

for i in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM rollout server HEALTHY after $((i * 3))s!"
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM server died on startup! Tail of ${VLLM_LOG}:" >&2
    tail -n 40 "${VLLM_LOG}" >&2
    exit 1
  fi
  sleep 3
done

# Background checkpoint sync loop every 10 minutes so no Brev progress is ever lost
(
  while sleep 600; do
    if [ -d "${WORK_DIR}/checkpoints/guardian-27b-r2-grpo" ] && command -v hf >/dev/null 2>&1; then
      hf buckets sync "${WORK_DIR}/checkpoints/guardian-27b-r2-grpo" "${HF_BUCKET_DEST}" >/dev/null 2>&1 || true
    fi
  done
) &
SYNC_PID=$!

echo "=== [5/5] Launch Halo Stage 4 Async Environmental GRPO on GPU(s) [${TRAIN_GPUS}] ==="
cd "${WORKSPACE}"
CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" torchrun \
  --nproc_per_node="${TRAIN_NPROC}" \
  --master_port=29510 \
  guardian/train_cve_grpo.py \
  "${CONFIG}" \
  2>&1 | tee "${WORK_DIR}/logs/grpo_train.log"
TRAIN_RC=${PIPESTATUS[0]}

kill "${SYNC_PID}" 2>/dev/null || true
exit "${TRAIN_RC}"
