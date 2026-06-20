#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$1
DATASET=$2
VAE_PATH=$3
TEXT_ENCODER_PATH=$4
TOKENIZER_PATH=$5
FPS=$6
HEIGHT=$7
WIDTH=$8
GPUS_PER_NODE=$9
shift 9
EXTRA_ARGS=("$@")

cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export HF_HOME="${ROOT_DIR}/checkpoints/huggingface_cache"
export HF_DATASETS_CACHE="${ROOT_DIR}/checkpoints/huggingface_cache/datasets"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

python - <<'PY_CHECK'
import torch
print('[env] python ok', flush=True)
print('[env] cuda', torch.cuda.is_available(), torch.cuda.device_count(), flush=True)
try:
    import av
    print('[env] pyav ok', flush=True)
except Exception as exc:
    print('[env] pyav missing', repr(exc), flush=True)
PY_CHECK

pids=()
for shard_id in $(seq 0 $((GPUS_PER_NODE - 1))); do
  (
    export CUDA_VISIBLE_DEVICES="${shard_id}"
    echo "[shard ${shard_id}/${GPUS_PER_NODE}] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" 
    python -u script/extract_wan22_latents.py \
      --dataset "${DATASET}" \
      --vae "${VAE_PATH}" \
      --text-encoder "${TEXT_ENCODER_PATH}" \
      --tokenizer "${TOKENIZER_PATH}" \
      --fps "${FPS}" \
      --height "${HEIGHT}" \
      --width "${WIDTH}" \
      --device cuda \
      --num-shards "${GPUS_PER_NODE}" \
      --shard-id "${shard_id}" \
      "${EXTRA_ARGS[@]}"
  ) &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
exit "${status}"
