#!/usr/bin/bash

set -x

umask 007

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

NGPU=${NGPU:-"4"}
MASTER_PORT=${MASTER_PORT:-"29501"}
PORT=${PORT:-"1106"}
LOG_RANK=${LOG_RANK:-"0"}
TORCHFT_LIGHTHOUSE=${TORCHFT_LIGHTHOUSE:-"http://localhost:29510"}

CONFIG_NAME=${CONFIG_NAME:-"oven_lift2_fdm_infer"}
SERVER_CONFIG_NAME=${SERVER_CONFIG_NAME:-"${CONFIG_NAME}"}
SAVE_ROOT=${SAVE_ROOT:-"${ROOT_DIR}/visualization"}

overrides=""
if [ $# -ne 0 ]; then
    overrides="$*"
fi

num_gpu=${NGPU}
master_port=${MASTER_PORT}
log_rank=${LOG_RANK}
torchft_lighthouse=${TORCHFT_LIGHTHOUSE}
server_config_name=${SERVER_CONFIG_NAME}
server_port=${PORT}
save_root=${SAVE_ROOT}

cd "${ROOT_DIR}"
mkdir -p "${save_root}"

export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="/mnt/hwfile/cuiwenze/env/wam_lerobot_site:${ROOT_DIR}:${ROOT_DIR}/src:${PYTHONPATH:-}"
export HF_HOME="${ROOT_DIR}/checkpoints/huggingface_cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TORCH_NCCL_ENABLE_MONITORING=${TORCH_NCCL_ENABLE_MONITORING:-0}
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}

PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" TORCHFT_LIGHTHOUSE=${torchft_lighthouse} \
python -m torch.distributed.run \
    --nproc_per_node=${num_gpu} \
    --local-ranks-filter=${log_rank} \
    --master_port ${master_port} \
    --tee 3 \
    -m wan_va.wan_va_server \
    --config-name ${server_config_name} \
    --port ${server_port} \
    --save_root ${save_root} \
    $overrides
