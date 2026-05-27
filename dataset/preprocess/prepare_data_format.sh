#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DATASET_ROOT="${DATASET_ROOT:-${ROOT_DIR}/dataset/Put_the_dish_into_the_oven_to_heat_it_up}"
SIF_IMAGE="${SIF_IMAGE:-/mnt/inspurfs/eb3d_t/gaochao/sifs/wam.sif}"
ACTION_TEXT="${ACTION_TEXT:-}"
OVERWRITE_ACTION="${OVERWRITE_ACTION:-0}"
OVERWRITE_ACTION_CONFIG="${OVERWRITE_ACTION_CONFIG:-0}"

PY_CMD=(
  python -m dataset.preprocess.data_format
  --dataset-root "${DATASET_ROOT}"
)

if [ -n "${ACTION_TEXT}" ]; then
  PY_CMD+=(--action-text "${ACTION_TEXT}")
fi

if [ "${OVERWRITE_ACTION}" = "1" ]; then
  PY_CMD+=(--overwrite-action)
fi

if [ "${OVERWRITE_ACTION_CONFIG}" = "1" ]; then
  PY_CMD+=(--overwrite-action-config)
fi

if [ "$#" -gt 0 ]; then
  PY_CMD+=("$@")
fi

SINGULARITY_CMD=(
  singularity exec --nv --no-home
  --bind /mnt/petrelfs:/mnt/petrelfs
  --bind /mnt/hwfile:/mnt/hwfile
  --bind /mnt/inspurfs:/mnt/inspurfs
  "${SIF_IMAGE}"
)

"${SINGULARITY_CMD[@]}" bash -s "${ROOT_DIR}" "${PY_CMD[@]}" <<'INNER_EOF'
set -euo pipefail

ROOT_DIR="$1"
shift

cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

exec "$@"
INNER_EOF
