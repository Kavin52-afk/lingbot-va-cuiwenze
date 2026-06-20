#!/usr/bin/env bash
set -euo pipefail
set -x

umask 007

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

APPTAINER_BIN="${APPTAINER_BIN:-apptainer}"
SIF_IMAGE="${SIF_IMAGE:-/mnt/inspurfs/eb3d_t/gaochao/sifs/wam.sif}"

NGPU="${NGPU:-4}"
MASTER_PORT="${MASTER_PORT:-29501}"
PORT="${PORT:-1106}"
LOG_RANK="${LOG_RANK:-0}"
TORCHFT_LIGHTHOUSE="${TORCHFT_LIGHTHOUSE:-http://localhost:29510}"
CONFIG_NAME="${CONFIG_NAME:-oven_lift2_fdm_infer}"
SERVER_CONFIG_NAME="${SERVER_CONFIG_NAME:-${CONFIG_NAME}}"
SAVE_ROOT="${SAVE_ROOT:-${ROOT_DIR}/visualization}"

if ! command -v "${APPTAINER_BIN}" >/dev/null 2>&1; then
  echo "Cannot find ${APPTAINER_BIN}. Set APPTAINER_BIN=/path/to/apptainer or load the apptainer module." >&2
  exit 1
fi

if [ ! -f "${SIF_IMAGE}" ]; then
  echo "SIF image not found: ${SIF_IMAGE}" >&2
  exit 1
fi

"${APPTAINER_BIN}" exec --nv --no-home \
  --bind /mnt/petrelfs:/mnt/petrelfs \
  --bind /mnt/hwfile:/mnt/hwfile \
  --bind /mnt/inspurfs:/mnt/inspurfs \
  "${SIF_IMAGE}" \
  bash -s \
    "${ROOT_DIR}" \
    "${NGPU}" \
    "${MASTER_PORT}" \
    "${PORT}" \
    "${LOG_RANK}" \
    "${TORCHFT_LIGHTHOUSE}" \
    "${CONFIG_NAME}" \
    "${SERVER_CONFIG_NAME}" \
    "${SAVE_ROOT}" \
    "$@" <<'INNER_EOF'
set -euo pipefail
set -x

ROOT_DIR="$1"
NGPU="$2"
MASTER_PORT="$3"
PORT="$4"
LOG_RANK="$5"
TORCHFT_LIGHTHOUSE="$6"
CONFIG_NAME="$7"
SERVER_CONFIG_NAME="$8"
SAVE_ROOT="$9"
shift 9

cd "${ROOT_DIR}"

export NGPU
export MASTER_PORT
export PORT
export LOG_RANK
export TORCHFT_LIGHTHOUSE
export CONFIG_NAME
export SERVER_CONFIG_NAME
export SAVE_ROOT

bash script/run_lift2_va_server.sh "$@"
INNER_EOF
