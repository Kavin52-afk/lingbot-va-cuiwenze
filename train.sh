#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NODES="${NODES:-1}"
CPUS="${CPUS:-64}"
MEM="${MEM:-128G}"
PARTITION="${PARTITION:-wam_model}"
JOBID="${JOBID:-}"
JOB_NAME="${JOB_NAME:-train_oven}"
CONFIG_NAME="${CONFIG_NAME:-oven_train}"
SIF_IMAGE="${SIF_IMAGE:-/mnt/inspurfs/eb3d_t/gaochao/sifs/wam_20260526.sif}"
LOG_FILE="${LOG_FILE:-${ROOT_DIR}/${JOB_NAME}.log}"

CMD=(
  srun
  --ntasks="${NODES}"
  --nodes="${NODES}"
  --ntasks-per-node=1
  --gres="gpu:${GPUS_PER_NODE}"
  --cpus-per-task="${CPUS}"
  --mem="${MEM}"
  -p "${PARTITION}"
  --job-name="${JOB_NAME}"
)

if [ -n "${JOBID}" ]; then
  CMD+=(--jobid="${JOBID}")
fi

CMD+=(
  singularity exec --nv --no-home
  --bind /mnt/petrelfs:/mnt/petrelfs
  --bind /mnt/hwfile:/mnt/hwfile
  --bind /mnt/inspurfs:/mnt/inspurfs
  "${SIF_IMAGE}"
  bash -lc '
    set -euo pipefail

    ROOT_DIR="$1"
    GPUS_PER_NODE="$2"
    JOB_NAME="$3"
    CONFIG_NAME="$4"
    shift 4

    cd "${ROOT_DIR}"

    export PATH="/opt/conda/envs/wam/bin:${PATH}"
    LEROBOT_TARGET="${ROOT_DIR}/.venv/lerobot"
    mkdir -p "${LEROBOT_TARGET}"
    python -m pip install --no-index --no-deps --upgrade \
      --target "${LEROBOT_TARGET}" \
      /mnt/inspurfs/eb3d_t/gaochao/deps/lerobot-0.3.3-py3-none-any.whl
    export PYTHONPATH="${LEROBOT_TARGET}:${ROOT_DIR}:${PYTHONPATH:-}"
    export HF_HOME="${ROOT_DIR}/checkpoints/huggingface_cache"
    export HF_DATASETS_CACHE="${ROOT_DIR}/checkpoints/huggingface_cache/datasets"
    export HYDRA_FULL_ERROR=1
    export MASTER_PORT="${MASTER_PORT:-29501}"

    echo "[train] job=${JOB_NAME} ngpu=${GPUS_PER_NODE} config=${CONFIG_NAME}"
    NGPU="${GPUS_PER_NODE}" CONFIG_NAME="${CONFIG_NAME}" bash script/run_va_posttrain.sh "$@"
  ' bash "${ROOT_DIR}" "${GPUS_PER_NODE}" "${JOB_NAME}" "${CONFIG_NAME}" "$@"
)

"${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
