#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
NODES="${NODES:-1}"
CPUS="${CPUS:-64}"
MEM="${MEM:-256G}"
PARTITION="${PARTITION:-wam_model}"
JOBID="${JOBID:-}"
JOB_NAME="${JOB_NAME:-extract_wan22_latents}"

SIF_IMAGE="${SIF_IMAGE:-/mnt/inspurfs/eb3d_t/gaochao/sifs/wam.sif}"
DATASET="${DATASET:-/mnt/hwfile/cuiwenze/datasets/Put_the_dish_into_the_oven_to_heat_it_up}"
VAE_PATH="${VAE_PATH:-${ROOT_DIR}/vae}"
TEXT_ENCODER_PATH="${TEXT_ENCODER_PATH:-${ROOT_DIR}/text_encoder}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${ROOT_DIR}/tokenizer}"
FPS="${FPS:-10}"
HEIGHT="${HEIGHT:-256}"
WIDTH="${WIDTH:-256}"
LOG_FILE="${LOG_FILE:-${ROOT_DIR}/${JOB_NAME}.log}"

EXTRA_ARGS=("$@")

BASE_CMD=(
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
  BASE_CMD+=(--jobid="${JOBID}")
fi

SINGULARITY_CMD=(
  singularity exec --nv --no-home
  --bind /mnt/petrelfs:/mnt/petrelfs
  --bind /mnt/hwfile:/mnt/hwfile
  --bind /mnt/inspurfs:/mnt/inspurfs
  "${SIF_IMAGE}"
)

CMD=(
  "${BASE_CMD[@]}"
  "${SINGULARITY_CMD[@]}"
  bash "${ROOT_DIR}/script/run_extract_wan22_latents_inner.sh"
  "${ROOT_DIR}"
  "${DATASET}"
  "${VAE_PATH}"
  "${TEXT_ENCODER_PATH}"
  "${TOKENIZER_PATH}"
  "${FPS}"
  "${HEIGHT}"
  "${WIDTH}"
  "${GPUS_PER_NODE}"
)
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

"${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
