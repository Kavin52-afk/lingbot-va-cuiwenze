#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/mnt/hwfile/cuiwenze/lingbot-va2/lingbot-va}
JOB_NAME=${JOB_NAME:-oven_train_8gpu}

cd "${ROOT_DIR}"

latest_log=$(ls -t "${JOB_NAME}".*.err oven_train_*.err 2>/dev/null | head -n 1 || true)
if [[ -z "${latest_log}" ]]; then
  echo "No training log found under ${ROOT_DIR}"
  exit 1
fi

job_id=""
if [[ "${latest_log}" =~ \.([0-9]+)\.err$ ]]; then
  job_id="${BASH_REMATCH[1]}"
fi

echo "log: ${ROOT_DIR}/${latest_log}"

if [[ -n "${job_id}" ]] && command -v squeue >/dev/null 2>&1; then
  echo
  squeue -j "${job_id}" || true
fi

echo
echo "latest progress:"
grep -a "Training:" "${latest_log}" | tail -n 1 || true

echo
echo "latest metrics:"
grep -aE "latent_loss=|action_loss=|step=" "${latest_log}" | tail -n 5 || true

echo
echo "log updated:"
stat -c "%y %n" "${latest_log}" 2>/dev/null || stat "${latest_log}"
