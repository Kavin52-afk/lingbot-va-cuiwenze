#!/usr/bin/env bash
#SBATCH --job-name=extract_wan22_latents_4gpu
#SBATCH --partition=wam_model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --output=/mnt/hwfile/cuiwenze/lingbot-va2/lingbot-va/extract_wan22_latents_4gpu.sbatch.%j.out
#SBATCH --error=/mnt/hwfile/cuiwenze/lingbot-va2/lingbot-va/extract_wan22_latents_4gpu.sbatch.%j.err

set -euo pipefail

ROOT_DIR=/mnt/hwfile/cuiwenze/lingbot-va2/lingbot-va
SIF_IMAGE=${SIF_IMAGE:-/mnt/inspurfs/eb3d_t/gaochao/sifs/wam.sif}
DATASET=${DATASET:-/mnt/hwfile/cuiwenze/datasets/Put_the_dish_into_the_oven_to_heat_it_up}
VAE_PATH=${VAE_PATH:-${ROOT_DIR}/vae}
TEXT_ENCODER_PATH=${TEXT_ENCODER_PATH:-${ROOT_DIR}/text_encoder}
TOKENIZER_PATH=${TOKENIZER_PATH:-${ROOT_DIR}/tokenizer}
FPS=${FPS:-10}
HEIGHT=${HEIGHT:-256}
WIDTH=${WIDTH:-256}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}

cd "${ROOT_DIR}"

singularity exec --nv --no-home \
  --bind /mnt/petrelfs:/mnt/petrelfs \
  --bind /mnt/hwfile:/mnt/hwfile \
  --bind /mnt/inspurfs:/mnt/inspurfs \
  "${SIF_IMAGE}" \
  bash "${ROOT_DIR}/script/run_extract_wan22_latents_inner.sh" \
    "${ROOT_DIR}" \
    "${DATASET}" \
    "${VAE_PATH}" \
    "${TEXT_ENCODER_PATH}" \
    "${TOKENIZER_PATH}" \
    "${FPS}" \
    "${HEIGHT}" \
    "${WIDTH}" \
    "${GPUS_PER_NODE}"
