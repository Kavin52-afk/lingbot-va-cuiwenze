#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-/mnt/petrelfs/cuiwenze/lingbot-va2/lingbot-va}"

NGPU="${NGPU:-8}"
SERVER_GPUS="${SERVER_GPUS:-${NGPU}}"
CPUS="${CPUS:-$((SERVER_GPUS * 16))}"
MEM="${MEM:-512G}"
PARTITION="${PARTITION:-wam_model}"
JOBID="${JOBID:-}"
JOB_NAME="${JOB_NAME:-lingbot_va_oven_fdm_async_server}"

SIF_IMAGE="${SIF_IMAGE:-/mnt/inspurfs/eb3d_t/gaochao/sifs/wam.sif}"
LOG_FILE="${LOG_FILE:-${ROOT_DIR}/${JOB_NAME}.log}"

CONFIG_NAME="${CONFIG_NAME:-oven_lift2_fdm_infer}"
SERVER_CONFIG_NAME="${SERVER_CONFIG_NAME:-${CONFIG_NAME}}"
SERVER_PORT="${SERVER_PORT:-1206}"
MASTER_PORT="${MASTER_PORT:-29531}"
ATTN_MODE="${ATTN_MODE:-torch}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-25}"
ACTION_NUM_INFERENCE_STEPS="${ACTION_NUM_INFERENCE_STEPS:-20}"
VIDEO_EXEC_STEP="${VIDEO_EXEC_STEP:--1}"
FDM_NUM_INFERENCE_STEPS="${FDM_NUM_INFERENCE_STEPS:-}"
FDM_ACTION_NUM_INFERENCE_STEPS="${FDM_ACTION_NUM_INFERENCE_STEPS:-}"
FDM_VIDEO_EXEC_STEP="${FDM_VIDEO_EXEC_STEP:-}"
FRAME_CHUNK_SIZE="${FRAME_CHUNK_SIZE:-}"
ATTN_WINDOW="${ATTN_WINDOW:-${PRESET_ATTN_WINDOW:-}}"
DISABLE_ASYNC_SAVE="${DISABLE_ASYNC_SAVE:-${PRESET_DISABLE_ASYNC_SAVE:-}}"
DISABLE_TQDM="${DISABLE_TQDM:-${PRESET_DISABLE_TQDM:-}}"
LOG_RANK="${LOG_RANK:-0}"
TORCHFT_LIGHTHOUSE="${TORCHFT_LIGHTHOUSE:-http://localhost:29510}"
SAVE_ROOT="${SAVE_ROOT:-${ROOT_DIR}/visualization}"
LOCAL_LINGBOT_MODEL_ROOT="${ROOT_DIR}/checkpoints/lingbot-va-base"
LOCAL_LINGBOT_TRANSFORMER_PATH="${ROOT_DIR}/train_out/oven_fdm/checkpoints/checkpoint_step_50000/transformer"
LINGBOT_MODEL_ROOT="${LINGBOT_MODEL_ROOT:-${LOCAL_LINGBOT_MODEL_ROOT}}"
LINGBOT_TRANSFORMER_PATH="${LINGBOT_TRANSFORMER_PATH:-${LOCAL_LINGBOT_TRANSFORMER_PATH}}"

DISABLE_ASYNC_SAVE_ARG=""
if [ "${DISABLE_ASYNC_SAVE}" = "1" ]; then
  DISABLE_ASYNC_SAVE_ARG="--disable-async-save"
fi
DISABLE_TQDM_ARG=""
if [ "${DISABLE_TQDM}" = "1" ]; then
  DISABLE_TQDM_ARG="--disable-tqdm"
fi

BASE_CMD=(
  srun
  --ntasks=1
  --nodes=1
  --ntasks-per-node=1
  --gres="gpu:${SERVER_GPUS}"
  --cpus-per-task="${CPUS}"
  --mem="${MEM}"
  -p "${PARTITION}"
  --job-name="${JOB_NAME}"
)

if [ -n "${JOBID}" ]; then
  BASE_CMD+=(--jobid="${JOBID}")
fi

if [ ! -d "${LINGBOT_MODEL_ROOT}/vae" ] || [ ! -d "${LINGBOT_MODEL_ROOT}/tokenizer" ] || [ ! -d "${LINGBOT_MODEL_ROOT}/text_encoder" ]; then
  echo "[server][error] Lingbot base model components not found under: ${LINGBOT_MODEL_ROOT}" >&2
  exit 1
fi

if [ ! -d "${LINGBOT_TRANSFORMER_PATH}" ]; then
  echo "[server][error] Lingbot transformer path not found or not readable: ${LINGBOT_TRANSFORMER_PATH}" >&2
  echo "[server][hint] Set LINGBOT_TRANSFORMER_PATH to the same transformer checkpoint used by local infer_lingbot.py." >&2
  exit 1
fi

SINGULARITY_CMD=(
  singularity exec --nv --no-home
  --bind /mnt/petrelfs:/mnt/petrelfs
  --bind /mnt/hwfile:/mnt/hwfile
  --bind /mnt/inspurfs:/mnt/inspurfs
  "${SIF_IMAGE}"
)

CMD=("${BASE_CMD[@]}" "${SINGULARITY_CMD[@]}" bash -s)

"${CMD[@]}" <<INNER_EOF 2>&1 | tee "${LOG_FILE}"
  set -euo pipefail
  cd "${ROOT_DIR}"

  export PYTHONPATH="/mnt/hwfile/cuiwenze/env/wam_lerobot_site:${ROOT_DIR}:${ROOT_DIR}/src:${PYTHONPATH:-}"
  export HYDRA_FULL_ERROR=1
  export HF_HOME="${ROOT_DIR}/checkpoints/huggingface_cache"
  export HF_DATASETS_CACHE="\${HF_HOME}/datasets"
  export HUGGINGFACE_HUB_CACHE="\${HF_HOME}/hub"
  export TOKENIZERS_PARALLELISM=false
  export TORCH_NCCL_ENABLE_MONITORING=${TORCH_NCCL_ENABLE_MONITORING:-0}
  export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}

  mkdir -p "${SAVE_ROOT}"

  echo "[server] root=${ROOT_DIR}"
  echo "[server] mode=fdm_async"
  echo "[server] config=${SERVER_CONFIG_NAME}"
  echo "[server] websocket_port=${SERVER_PORT}"
  echo "[server] torch_master_port=${MASTER_PORT}"
  echo "[server] attn_mode=${ATTN_MODE}"
  echo "[server] num_inference_steps=${NUM_INFERENCE_STEPS}"
  echo "[server] action_num_inference_steps=${ACTION_NUM_INFERENCE_STEPS}"
  echo "[server] video_exec_step=${VIDEO_EXEC_STEP}"
  echo "[server] fdm_num_inference_steps=${FDM_NUM_INFERENCE_STEPS:-<global>}"
  echo "[server] fdm_action_num_inference_steps=${FDM_ACTION_NUM_INFERENCE_STEPS:-<global>}"
  echo "[server] fdm_video_exec_step=${FDM_VIDEO_EXEC_STEP:-<global>}"
  echo "[server] frame_chunk_size=${FRAME_CHUNK_SIZE:-<config-default>}"
  echo "[server] attn_window=${ATTN_WINDOW:-<config-default>}"
  echo "[server] disable_async_save=${DISABLE_ASYNC_SAVE:-0}"
  echo "[server] disable_tqdm=${DISABLE_TQDM:-0}"
  echo "[server] gpus=${SERVER_GPUS}"
  echo "[server] save_root=${SAVE_ROOT}"
  echo "[server] model_root=${LINGBOT_MODEL_ROOT}"
  echo "[server] transformer_path=${LINGBOT_TRANSFORMER_PATH}"
  echo "[server] slurm_job_id=${SLURM_JOB_ID:-unknown}"
  echo "[server] slurm_nodelist=${SLURM_NODELIST:-unknown}"
  echo "[server] compute_node=$(hostname -f 2>/dev/null || hostname)"
  echo "[server] healthz_url=http://$(hostname -f 2>/dev/null || hostname):${SERVER_PORT}/healthz"

  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" TORCHFT_LIGHTHOUSE="${TORCHFT_LIGHTHOUSE}" \
  python -m torch.distributed.run \
    --nproc_per_node="${SERVER_GPUS}" \
    --local-ranks-filter="${LOG_RANK}" \
    --master_port "${MASTER_PORT}" \
    --tee 3 \
    -m wan_va.wan_va_server_fdm_async \
    --config-name "${SERVER_CONFIG_NAME}" \
    --port "${SERVER_PORT}" \
    --save_root "${SAVE_ROOT}" \
    --model-root "${LINGBOT_MODEL_ROOT}" \
    --transformer-path "${LINGBOT_TRANSFORMER_PATH}" \
    --attn-mode "${ATTN_MODE}" \
    --num-inference-steps "${NUM_INFERENCE_STEPS}" \
    --action-num-inference-steps "${ACTION_NUM_INFERENCE_STEPS}" \
    --video-exec-step "${VIDEO_EXEC_STEP}" \
    ${FDM_NUM_INFERENCE_STEPS:+--fdm-num-inference-steps "${FDM_NUM_INFERENCE_STEPS}"} \
    ${FDM_ACTION_NUM_INFERENCE_STEPS:+--fdm-action-num-inference-steps "${FDM_ACTION_NUM_INFERENCE_STEPS}"} \
    ${FDM_VIDEO_EXEC_STEP:+--fdm-video-exec-step "${FDM_VIDEO_EXEC_STEP}"} \
    ${FRAME_CHUNK_SIZE:+--frame-chunk-size "${FRAME_CHUNK_SIZE}"} \
    ${ATTN_WINDOW:+--attn-window "${ATTN_WINDOW}"} \
    ${DISABLE_ASYNC_SAVE_ARG} \
    ${DISABLE_TQDM_ARG}

INNER_EOF
