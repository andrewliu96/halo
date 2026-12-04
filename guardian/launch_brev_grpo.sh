#!/usr/bin/env bash
set -euo pipefail

# Turnkey Two-Container Halo 1.3.0 Stage 4 Async Environmental GRPO Launcher for NVIDIA Brev
# Runs Halo's official ABI-matched public ECR images side-by-side on the same GPU host:
#   1) vLLM rollout server:  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
#   2) Halo GRPO trainer:    public.ecr.aws/whitecircle/halo:hopper-1.3.0 (or blackwell-1.3.0)
# Connected over --network host --ipc=host with NVLink NCCL weight sync.
#
# Supports:
#   - 2x H200 (141GB): GPU 0 = BF16 vLLM (TP=1), GPU 1 = Halo LoRA GRPO learner (DP=1)
#   - 4x H100 (80GB):  GPUs 0,1 = BF16 vLLM (TP=2), GPUs 2,3 = Halo LoRA GRPO learner (DP=2)
#   - 4x H200 (141GB): GPU 0 = BF16 vLLM (TP=1), GPUs 1,2,3 = Halo LoRA GRPO learner (DP=3)
#
# Required env vars (source ~/.northwood-secrets.env before running):
#   HF_TOKEN                - Hugging Face token (read private datasets + bucket checkpoint sync)
#   WHITECIRCLE_API_KEY     - White Circle API key (live `view: full` 8-policy trajectory rewards)
#   OPENROUTER_HALO_API_KEY - OpenRouter API key (live Claude Opus 5.5 veto/audit JudgeTerm)
#   MODAL_TOKEN_ID / MODAL_TOKEN_SECRET - Modal Sandboxes credentials
#
# Usage (from repo root on Brev host):
#   bash guardian/launch_brev_grpo.sh [guardian/configs/grpo_env_guardian_qwen3.8_27b_modal.yaml]

CONFIG="${1:-guardian/configs/grpo_env_guardian_qwen3.8_27b_modal.yaml}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_PORT="${VLLM_PORT:-8000}"
CKPT_SUBDIR="$(awk '/^output_dir:/{print $2; exit}' "${REPO_DIR}/${CONFIG}" | sed 's|^/tmp/work/checkpoints/||')"
CKPT_SUBDIR="${CKPT_SUBDIR:-guardian-27b-r2-grpo}"
HF_BUCKET_DEST="${HF_BUCKET_DEST:-hf://buckets/northwoodsystems/halo-runs/checkpoints/${CKPT_SUBDIR}}"

# Auto-pick large NVMe scratch mount unless GUARDIAN_SCRATCH is set
if [ -z "${GUARDIAN_SCRATCH:-}" ]; then
  BEST_MNT=$(df -BG --output=avail,target / /tmp /mnt /ephemeral /data /workspace 2>/dev/null \
    | tail -n +2 | sort -rn | head -n1 | awk '{print $2}')
  GUARDIAN_SCRATCH="${BEST_MNT%/}/guardian_work"
fi
mkdir -p "${GUARDIAN_SCRATCH}/hf" "${GUARDIAN_SCRATCH}/models" "${GUARDIAN_SCRATCH}/logs" "${GUARDIAN_SCRATCH}/checkpoints" "${GUARDIAN_SCRATCH}/tmp"

echo "=== [1/6] Pre-flight GPU, Scratch & Secrets Check ==="
: "${HF_TOKEN:?HF_TOKEN must be set}"
: "${WHITECIRCLE_API_KEY:?WHITECIRCLE_API_KEY must be set}"
: "${MODAL_TOKEN_ID:?MODAL_TOKEN_ID must be set}"
: "${MODAL_TOKEN_SECRET:?MODAL_TOKEN_SECRET must be set}"
export OPENROUTER_HALO_API_KEY="${OPENROUTER_HALO_API_KEY:-}"
export OPENROUTER_API_KEY="${OPENROUTER_API_KEY:-${OPENROUTER_HALO_API_KEY}}"

nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
NUM_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
echo "Detected ${NUM_GPUS}x ${GPU_NAME} (${GPU_MEM_MB} MiB each) | Scratch: ${GUARDIAN_SCRATCH}"

if [ "${NUM_GPUS}" -lt 2 ]; then
  echo "ERROR: Async Environmental GRPO requires >= 2 GPUs (vLLM server + Halo trainer)." >&2
  exit 1
fi

# Select official Halo 1.3.0 pinned ECR images (RTX PRO 6000 = SM 12.0 Blackwell -> blackwell-1.3.0)
if [ -z "${TRAIN_IMAGE:-}" ]; then
  if echo "${GPU_NAME}" | grep -qiE 'B200|B300|Blackwell|GB200|6000'; then
    TRAIN_IMAGE="public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
  else
    TRAIN_IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
  fi
fi
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"

# Auto-select optimal vLLM vs trainer GPU split unless overridden by VLLM_GPUS / TRAIN_GPUS
if [ -z "${VLLM_GPUS:-}" ] || [ -z "${TRAIN_GPUS:-}" ]; then
  if [ "${GPU_MEM_MB}" -ge 120000 ]; then
    # H200/B200 (141GB+): 1 GPU easily holds 55GB BF16 Qwen3.8-27B + 75GB KV cache
    VLLM_GPUS="0"
    VLLM_TP=1
    TRAIN_GPUS=$(seq -s, 1 $((NUM_GPUS - 1)))
    TRAIN_NPROC=$((NUM_GPUS - 1))
  elif [ "${NUM_GPUS}" -ge 4 ]; then
    # 4x H100 (80GB): TP=2 BF16 vLLM, DP=2 Halo trainer
    VLLM_GPUS="0,1"
    VLLM_TP=2
    TRAIN_GPUS=$(seq -s, 2 $((NUM_GPUS - 1)))
    TRAIN_NPROC=$((NUM_GPUS - 2))
  else
    # 2x H100 (80GB): TP=1 BF16 vLLM (tight KV), DP=1 Halo trainer
    VLLM_GPUS="0"
    VLLM_TP=1
    TRAIN_GPUS="1"
    TRAIN_NPROC=1
  fi
else
  VLLM_TP=$(echo "${VLLM_GPUS}" | awk -F',' '{print NF}')
  TRAIN_NPROC=$(echo "${TRAIN_GPUS}" | awk -F',' '{print NF}')
fi
echo "Images: VLLM=${VLLM_IMAGE} | TRAIN=${TRAIN_IMAGE}"
echo "GPU split: vLLM(TP=${VLLM_TP})=[${VLLM_GPUS}] | Halo Trainer(DP=${TRAIN_NPROC})=[${TRAIN_GPUS}]"

echo "=== [2/6] Pull Official Halo 1.3.0 Public ECR Images ==="
docker pull "${VLLM_IMAGE}"
docker pull "${TRAIN_IMAGE}"

echo "=== [3/6] Merge Qwen/Qwen3.8-27B + super-adapter (Exact FP32->BF16 on NVMe) ==="
if [ ! -f "${GUARDIAN_SCRATCH}/models/qwen3.8-27b-super-merged/config.json" ]; then
  docker run --rm --gpus all --ipc=host --shm-size=32g \
    -e HF_TOKEN="${HF_TOKEN}" \
    -e HF_HOME=/tmp/work/hf \
    -e PYTHONUNBUFFERED=1 \
    -v "${REPO_DIR}:/workspace" \
    -v "${GUARDIAN_SCRATCH}:/tmp/work" \
    -w /workspace \
    "${TRAIN_IMAGE}" \
    python3 /workspace/guardian/merge_lora_fp32.py \
      --base Qwen/Qwen3.8-27B \
      --adapter harness-hub/Qwen3.8-27B-super-adapter \
      --out /tmp/work/models/qwen3.8-27b-super-merged
else
  echo "Reusing existing merged base at ${GUARDIAN_SCRATCH}/models/qwen3.8-27b-super-merged"
fi

echo "=== [4/6] Start Official Halo vLLM Rollout Server Container on GPU(s) [${VLLM_GPUS}] :${VLLM_PORT} ==="
VLLM_CONTAINER="guardian-vllm-${VLLM_PORT}"
docker rm -f "${VLLM_CONTAINER}" >/dev/null 2>&1 || true

cleanup() {
  echo "[cleanup] Stopping ${VLLM_CONTAINER} and syncing final checkpoints to ${HF_BUCKET_DEST}..."
  docker rm -f "${VLLM_CONTAINER}" >/dev/null 2>&1 || true
  if [ -d "${GUARDIAN_SCRATCH}/checkpoints/${CKPT_SUBDIR}" ]; then
    docker run --rm \
      -e HF_TOKEN="${HF_TOKEN}" \
      -v "${GUARDIAN_SCRATCH}:/tmp/work" \
      "${TRAIN_IMAGE}" \
      bash -c "hf buckets sync '/tmp/work/checkpoints/${CKPT_SUBDIR}' '${HF_BUCKET_DEST}'" || true
  fi
}
trap cleanup EXIT

docker run -d --rm --name "${VLLM_CONTAINER}" \
  --gpus all --network host --ipc=host --shm-size=64g \
  -e CUDA_VISIBLE_DEVICES="${VLLM_GPUS}" \
  -e VLLM_SERVER_DEV_MODE=1 \
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -e NCCL_DEBUG=WARN \
  -e NCCL_IB_DISABLE=1 \
  -e NCCL_NET=Socket \
  -e NCCL_SOCKET_IFNAME="^docker,veth" \
  -e HF_TOKEN="${HF_TOKEN}" \
  -e HF_HOME=/tmp/work/hf \
  -v "${REPO_DIR}/jinja-templates:/jinja-templates:ro" \
  -v "${GUARDIAN_SCRATCH}:/tmp/work" \
  "${VLLM_IMAGE}" \
  /tmp/work/models/qwen3.8-27b-super-merged \
    --host 0.0.0.0 \
    --port "${VLLM_PORT}" \
    --tensor-parallel-size "${VLLM_TP}" \
    --dtype bfloat16 \
    --max-model-len 131072 \
    --gpu-memory-utilization 0.88 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --chat-template /jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja \
    --weight-transfer-config '{"backend":"nccl"}' \
    --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs

for i in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    echo "vLLM rollout server HEALTHY after $((i * 3))s!"
    break
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "${VLLM_CONTAINER}"; then
    echo "ERROR: ${VLLM_CONTAINER} exited during startup!" >&2
    docker logs --tail 60 "${VLLM_CONTAINER}" 2>&1 || true
    exit 1
  fi
  sleep 3
done

if ! curl -fsS "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
  echo "ERROR: vLLM rollout server failed health check after 360s!" >&2
  docker logs --tail 60 "${VLLM_CONTAINER}" 2>&1 || true
  exit 1
fi

echo "=== [5/6] Start Background HF Bucket Checkpoint Sync (Every 10m) ==="
(
  while sleep 600; do
    if [ -d "${GUARDIAN_SCRATCH}/checkpoints/${CKPT_SUBDIR}" ]; then
      docker run --rm \
        -e HF_TOKEN="${HF_TOKEN}" \
        -v "${GUARDIAN_SCRATCH}:/tmp/work" \
        "${TRAIN_IMAGE}" \
        bash -c "hf buckets sync '/tmp/work/checkpoints/${CKPT_SUBDIR}' '${HF_BUCKET_DEST}'" >/dev/null 2>&1 || true
    fi
  done
) &
SYNC_PID=$!

# Respect the YAML's gradient_accumulation_steps unless GUARDIAN_GRAD_ACC is explicitly set
GRAD_ACC_OVERRIDE=""
if [ -n "${GUARDIAN_GRAD_ACC:-}" ]; then
  GRAD_ACC_OVERRIDE="--gradient_accumulation_steps=${GUARDIAN_GRAD_ACC}"
fi

echo "=== [6/6] Launch Halo Stage 4 Async Environmental GRPO Trainer on GPU(s) [${TRAIN_GPUS}] ==="
docker run --rm --name "guardian-trainer-${VLLM_PORT}" \
  --gpus all --network host --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=128g \
  -e CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" \
  -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e DIST_NCCL_TIMEOUT_MINUTES="${DIST_NCCL_TIMEOUT_MINUTES:-90}" \
  -e NCCL_DEBUG=WARN \
  -e NCCL_IB_DISABLE=1 \
  -e NCCL_NET=Socket \
  -e NCCL_SOCKET_IFNAME="^docker,veth" \
  -e PYTHONPATH=/workspace \
  -e HF_TOKEN="${HF_TOKEN}" \
  -e HF_HOME=/tmp/work/hf \
  -e HF_DATASETS_CACHE=/tmp/work/hf/datasets \
  -e HALO_DATA_ROOT=/tmp/work \
  -e TMPDIR=/tmp/work/tmp \
  -e WHITECIRCLE_API_KEY="${WHITECIRCLE_API_KEY}" \
  -e HALO_WHITECIRCLE_CHUNK_EVENTS="${HALO_WHITECIRCLE_CHUNK_EVENTS:-4}" \
  -e HALO_WHITECIRCLE_CHUNK_DELAY_S="${HALO_WHITECIRCLE_CHUNK_DELAY_S:-1.15}" \
  -e OPENROUTER_HALO_API_KEY="${OPENROUTER_HALO_API_KEY}" \
  -e OPENROUTER_API_KEY="${OPENROUTER_API_KEY}" \
  -e MODAL_TOKEN_ID="${MODAL_TOKEN_ID}" \
  -e MODAL_TOKEN_SECRET="${MODAL_TOKEN_SECRET}" \
  -e TOKENIZERS_PARALLELISM=false \
  -e PYTHONUNBUFFERED=1 \
  -v "${REPO_DIR}:/workspace" \
  -v "${GUARDIAN_SCRATCH}:/tmp/work" \
  -w /workspace \
  "${TRAIN_IMAGE}" \
  bash -lc "
    set -euo pipefail
    python3 -c 'import guardian.cve_env, whitecircle, modal; from halo.environments.registry import get_registered_environments; assert \"guardian_cve\" in get_registered_environments(); print(\"PREFLIGHT OK: guardian_cve + whitecircle + modal\")'
    torchrun --nproc_per_node=${TRAIN_NPROC} --master_port=29510 guardian/train_cve_grpo.py ${CONFIG} ${GRAD_ACC_OVERRIDE}
  " 2>&1 | tee "${GUARDIAN_SCRATCH}/logs/grpo_train.log"
TRAIN_RC=${PIPESTATUS[0]}

kill "${SYNC_PID}" 2>/dev/null || true
exit "${TRAIN_RC}"
