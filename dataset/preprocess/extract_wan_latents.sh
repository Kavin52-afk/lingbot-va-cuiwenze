#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DATASET_ROOT="${DATASET_ROOT:-${ROOT_DIR}/dataset/Put_the_dish_into_the_oven_to_heat_it_up}"
MODEL_ROOT="${MODEL_ROOT:-${ROOT_DIR}/checkpoints/lingbot-va-base}"
WAN_ROOT="${WAN_ROOT:-${ROOT_DIR}/checkpoints/Wan-AI}"
SIF_IMAGE="${SIF_IMAGE:-/mnt/inspurfs/eb3d_t/gaochao/sifs/wam.sif}"
LOG_FILE="${LOG_FILE:-${ROOT_DIR}/extract_wan_latents.log}"

GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
NODES="${NODES:-1}"
NTASKS="${NTASKS:-$((NODES * GPUS_PER_NODE))}"
NTASKS_PER_NODE="${NTASKS_PER_NODE:-${GPUS_PER_NODE}}"
CPUS="${CPUS:-16}"
MEM="${MEM:-128G}"
PARTITION="${PARTITION:-wam_model}"
JOBID="${JOBID:-}"
JOB_NAME="${JOB_NAME:-extract_wan_latents}"

VIDEO_KEYS="${VIDEO_KEYS:-images.rgb.head images.rgb.hand_left images.rgb.hand_right}"
TARGET_FPS="${TARGET_FPS:-10}"
HEIGHT="${HEIGHT:-256}"
WIDTH="${WIDTH:-256}"
DEVICE="${DEVICE:-cuda:0}"
TEXT_ENCODER_DEVICE="${TEXT_ENCODER_DEVICE:-cpu}"
DTYPE="${DTYPE:-auto}"
OVERWRITE="${OVERWRITE:-0}"
MAX_FRAMES="${MAX_FRAMES:-}"
LIMIT_SEGMENTS="${LIMIT_SEGMENTS:-}"
PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_ALLOC_CONF
export DEVICE

PY_CMD=(
  python dataset/preprocess/feature_extractor.py
  --dataset-root "${DATASET_ROOT}"
  --model-root "${MODEL_ROOT}"
  --wan-root "${WAN_ROOT}"
  --target-fps "${TARGET_FPS}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --device "${DEVICE}"
  --text-encoder-device "${TEXT_ENCODER_DEVICE}"
  --dtype "${DTYPE}"
)

if [ -n "${VIDEO_KEYS}" ]; then
  read -r -a VIDEO_KEY_ARRAY <<< "${VIDEO_KEYS}"
  PY_CMD+=(--video-keys "${VIDEO_KEY_ARRAY[@]}")
fi

if [ "${OVERWRITE}" = "1" ]; then
  PY_CMD+=(--overwrite)
fi

if [ -n "${MAX_FRAMES}" ]; then
  PY_CMD+=(--max-frames "${MAX_FRAMES}")
fi

if [ -n "${LIMIT_SEGMENTS}" ]; then
  PY_CMD+=(--limit-segments "${LIMIT_SEGMENTS}")
fi

if [ "$#" -gt 0 ]; then
  PY_CMD+=("$@")
fi

BASE_CMD=(
  srun
  --ntasks="${NTASKS}"
  --nodes="${NODES}"
  --ntasks-per-node="${NTASKS_PER_NODE}"
  --gres="gpu:${GPUS_PER_NODE}"
  --cpus-per-task="${CPUS}"
  --mem="${MEM}"
  -p "${PARTITION}"
  --job-name="${JOB_NAME}"
)

if [ -n "${JOBID}" ]; then
  BASE_CMD+=(--jobid="${JOBID}")
fi

SINGULARITY_CMD=(
  singularity exec --nv --no-home
  --bind /mnt/petrelfs:/mnt/petrelfs
  --bind /mnt/hwfile:/mnt/hwfile
  --bind /mnt/inspurfs:/mnt/inspurfs
  "${SIF_IMAGE}"
)

"${BASE_CMD[@]}" "${SINGULARITY_CMD[@]}" bash -s "${ROOT_DIR}" "${JOB_NAME}" "${PY_CMD[@]}" <<'INNER_EOF' 2>&1 | tee "${LOG_FILE}"
set -euo pipefail

ROOT_DIR="$1"
JOB_NAME="$2"
shift 2

cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

NUM_SHARDS="${SLURM_NTASKS:-1}"
SHARD_INDEX="${SLURM_PROCID:-0}"
LOCAL_RANK="${SLURM_LOCALID:-${SHARD_INDEX}}"

echo "[extract] job=${JOB_NAME} root=${ROOT_DIR} shard=${SHARD_INDEX}/${NUM_SHARDS}"

RUNTIME_DEVICE="${DEVICE:-cuda:0}"
if [[ "${RUNTIME_DEVICE}" == "cuda" || "${RUNTIME_DEVICE}" == "cuda:0" ]]; then
  if [ "${NUM_SHARDS}" -gt 1 ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
      IFS=',' read -r -a VISIBLE_GPU_ARRAY <<< "${CUDA_VISIBLE_DEVICES}"
      VISIBLE_GPU_COUNT="${#VISIBLE_GPU_ARRAY[@]}"
      if [ "${VISIBLE_GPU_COUNT}" -gt 1 ]; then
        GPU_SLOT=$((LOCAL_RANK % VISIBLE_GPU_COUNT))
        export CUDA_VISIBLE_DEVICES="${VISIBLE_GPU_ARRAY[$GPU_SLOT]}"
      fi
    else
      export CUDA_VISIBLE_DEVICES="${LOCAL_RANK}"
    fi
    RUNTIME_DEVICE="cuda:0"
  fi
fi

echo "[extract] local_rank=${LOCAL_RANK} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "[extract] command=$* --device ${RUNTIME_DEVICE} --num-shards ${NUM_SHARDS} --shard-index ${SHARD_INDEX}"

exec "$@" --device "${RUNTIME_DEVICE}" --num-shards "${NUM_SHARDS}" --shard-index "${SHARD_INDEX}"
INNER_EOF
