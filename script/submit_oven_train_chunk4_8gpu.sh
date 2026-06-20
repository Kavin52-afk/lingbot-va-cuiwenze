#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/mnt/petrelfs/cuiwenze/lingbot-va2/lingbot-va}
PARTITION=${PARTITION:-wam_model}
JOB_NAME=${JOB_NAME:-oven_train_chunk4_8gpu}
NGPU=${NGPU:-8}
CPUS_PER_TASK=${CPUS_PER_TASK:-128}
MEM=${MEM:-512G}
TIME_LIMIT=${TIME_LIMIT:-14-00:00:00}
MASTER_PORT=${MASTER_PORT:-29531}
CONFIG_NAME=${CONFIG_NAME:-oven_train}
NUM_STEPS=${NUM_STEPS:-50000}
SAVE_ROOT=${SAVE_ROOT:-${ROOT_DIR}/train_out/oven_chunk4}
SIF_IMAGE=${SIF_IMAGE:-/mnt/inspurfs/eb3d_t/gaochao/sifs/wam.sif}

OUT_LOG=${OUT_LOG:-${ROOT_DIR}/${JOB_NAME}.%j.out}
ERR_LOG=${ERR_LOG:-${ROOT_DIR}/${JOB_NAME}.%j.err}

cd "${ROOT_DIR}"

read -r -d '' TRAIN_CMD <<EOF || true
cd ${ROOT_DIR} && \
NGPU=${NGPU} MASTER_PORT=${MASTER_PORT} CONFIG_NAME=${CONFIG_NAME} \
bash script/run_va_posttrain.sh \
  --num-steps ${NUM_STEPS} \
  --save-root ${SAVE_ROOT}
EOF

if [[ -f "${SIF_IMAGE}" ]]; then
  read -r -d '' WRAP_CMD <<EOF || true
singularity exec --nv --no-home \
  --bind /mnt/hwfile:/mnt/hwfile \
  --bind /mnt/petrelfs:/mnt/petrelfs \
  --bind /mnt/inspurfs:/mnt/inspurfs \
  ${SIF_IMAGE} \
  bash -lc '${TRAIN_CMD}'
EOF
else
  WRAP_CMD="${TRAIN_CMD}"
fi

sbatch \
  --partition="${PARTITION}" \
  --job-name="${JOB_NAME}" \
  --nodes=1 \
  --ntasks=1 \
  --ntasks-per-node=1 \
  --gres="gpu:${NGPU}" \
  --cpus-per-task="${CPUS_PER_TASK}" \
  --mem="${MEM}" \
  --time="${TIME_LIMIT}" \
  --output="${OUT_LOG}" \
  --error="${ERR_LOG}" \
  --wrap="${WRAP_CMD}"
