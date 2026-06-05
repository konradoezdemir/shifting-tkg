#!/bin/bash
#SBATCH --job-name=synthetic_collect
#SBATCH --partition=cpu
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8GB
#SBATCH --time=00:20:00
#SBATCH --output=slurm_outs/%x-%j.out
#SBATCH --export=NONE

set -euo pipefail

if [[ -n "${ROOT_DIR:-}" ]]; then
  cd "${ROOT_DIR}"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  cd "${SLURM_SUBMIT_DIR}"
else
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
fi

if [[ -z "${MANIFEST_PATH:-}" ]]; then
  echo "ERROR: MANIFEST_PATH must be provided."
  exit 1
fi

SUMMARY_DIR="${SUMMARY_DIR:-results/sweeps}"
RESULT_ROOT="${RESULT_ROOT:-results/sweeps}"
SLURM_OUT_DIR="${SLURM_OUT_DIR:-slurm_outs}"

mkdir -p "${SUMMARY_DIR}" "${SLURM_OUT_DIR}"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
else
  echo "ERROR: conda not found in PATH and fallback not available."
  exit 1
fi

conda activate tkg
export PATH="${CONDA_PREFIX}/bin:${PATH}"

python collect_sweep_results.py \
  --root "${RESULT_ROOT}" \
  --manifest "${MANIFEST_PATH}" \
  --out "${SUMMARY_DIR}/summary.csv" \
  --markdown-out "${SUMMARY_DIR}/summary.md" \
  --slurm-out-dir "${SLURM_OUT_DIR}"
