#!/bin/bash
#SBATCH --job-name=synthetic_tune
#SBATCH --partition=gpu-vram-48gb
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=128GB
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=slurm_outs/%x-%j.out
#SBATCH --export=NONE

set -euo pipefail

if [[ -z "${CONFIG_PATH:-}" ]]; then
  echo "ERROR: CONFIG_PATH must be provided."
  exit 1
fi

if [[ -n "${ROOT_DIR:-}" ]]; then
  cd "${ROOT_DIR}"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  cd "${SLURM_SUBMIT_DIR}"
else
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
fi

mkdir -p slurm_outs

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

echo "Host: $(hostname)"
echo "SLURM job id: ${SLURM_JOB_ID:-local}"
echo "Using config: ${CONFIG_PATH}"
python - "${CONFIG_PATH}" <<'PY'
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8")) or {}
print(f"tie_handling: {cfg.get('tie_handling', 'expected_rank')}")
print(f"tuning: {cfg.get('tuning', {})}")
PY
nvidia-smi || echo "WARNING: nvidia-smi not available on this node"

python run_tuning_job.py --config "${CONFIG_PATH}"
