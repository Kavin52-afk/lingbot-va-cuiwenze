#!/usr/bin/env bash
#SBATCH --job-name=oven_train_smoke_4gpu
#SBATCH --partition=wam_model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --output=/mnt/hwfile/cuiwenze/lingbot-va2/lingbot-va/oven_train_smoke_4gpu.%j.out
#SBATCH --error=/mnt/hwfile/cuiwenze/lingbot-va2/lingbot-va/oven_train_smoke_4gpu.%j.err

set -euo pipefail

ROOT_DIR=/mnt/hwfile/cuiwenze/lingbot-va2/lingbot-va
SIF_IMAGE=${SIF_IMAGE:-/mnt/inspurfs/eb3d_t/gaochao/sifs/wam.sif}

cd "${ROOT_DIR}"

singularity exec --nv --no-home \
  --bind /mnt/hwfile:/mnt/hwfile \
  --bind /mnt/petrelfs:/mnt/petrelfs \
  --bind /mnt/inspurfs:/mnt/inspurfs \
  "${SIF_IMAGE}" \
  bash -lc 'cd /mnt/hwfile/cuiwenze/lingbot-va2/lingbot-va && NGPU=4 CONFIG_NAME=oven_train MASTER_PORT=29521 bash script/run_va_posttrain.sh --num-steps 1 --save-interval 1 --dataset-init-worker 8 --load-worker 4 --save-root /mnt/hwfile/cuiwenze/lingbot-va2/lingbot-va/train_out/oven_smoke'
