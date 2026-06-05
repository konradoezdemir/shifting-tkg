#!/bin/bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

SWEEP_PATH="${SWEEP_PATH:-configs/sweeps/controlled_variants_sweep.yaml}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
SWEEP_RUN_DIR="${SWEEP_RUN_DIR:-results/sweep_runs/${RUN_STAMP}}"
RUN_NAME="$(basename "${SWEEP_RUN_DIR}")"
CONFIG_DIR="${SWEEP_RUN_DIR}/configs"
MANIFEST_PATH="${SWEEP_RUN_DIR}/manifest.json"
SUMMARY_DIR="${SWEEP_RUN_DIR}"
RESULT_ROOT="${RESULT_ROOT:-results/sweeps}"
SLURM_OUT_ROOT="${SLURM_OUT_ROOT:-slurm_outs/${RUN_NAME}}"
MAX_PARALLEL="${MAX_PARALLEL:-0}"

mkdir -p "${CONFIG_DIR}" "${SUMMARY_DIR}" "${SLURM_OUT_ROOT}"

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

echo "Materializing sweep configs from ${SWEEP_PATH}"
mapfile -t CONFIGS < <(
  python sweep.py \
    --sweep "${SWEEP_PATH}" \
    --write-configs "${CONFIG_DIR}" \
    --manifest "${MANIFEST_PATH}"
)

if [[ "${#CONFIGS[@]}" -eq 0 ]]; then
  echo "ERROR: sweep expansion produced no configs."
  exit 1
fi

echo "Submitting ${#CONFIGS[@]} training jobs."
JOB_IDS=()
for idx in "${!CONFIGS[@]}"; do
  config_path="${CONFIGS[$idx]}"
  job_metadata="$(
    python - "${config_path}" <<'PY'
import re
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8")) or {}
model = str(cfg.get("model", "")).strip().lower()
dataset = cfg.get("synthetic_dataset", {})
size = str(dataset.get("size", "")).strip().lower()
tuning = cfg.get("tuning", {})
tune_label = str(tuning.get("label", "default")).strip().lower() if isinstance(tuning, dict) else "default"
is_loop_tuning = bool(tuning.get("enabled", False)) and str(tuning.get("mode", "")).strip().lower() == "loop" if isinstance(tuning, dict) else False
raw = (
    f"{cfg.get('model')}"
    f"_x_{dataset.get('variant')}_{dataset.get('size')}"
    f"_x_seed_{cfg.get('seed')}"
)
if is_loop_tuning:
    raw = (
        f"{cfg.get('model')}"
        f"_x_{dataset.get('variant')}_{dataset.get('size')}"
        f"_x_tune_seed_{cfg.get('seed')}"
    )
if tune_label and tune_label != "default":
    raw = f"{raw}_x_tune_{tune_label}"
job_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)
log_subdir = re.sub(
    r"[^A-Za-z0-9_.-/]+",
    "_",
    f"{'tuning/' if is_loop_tuning else ''}{cfg.get('model')}/{dataset.get('variant')}_{dataset.get('size')}",
)
if model in {"recurrency_baseline", "tlogic", "edgebank", "oracle"}:
    partition = "cpu"
    gres = "gpu:0"
elif size == "large":
    partition = "gpu-vram-48gb,gpu-vram-32gb,gpu-vram-94gb"
    gres = "gpu:1"
elif size == "small":
    partition = "gpu-vram-12gb,gpu-vram-32gb"
    gres = "gpu:1"
else:
    raise SystemExit(f"Unsupported synthetic_dataset.size for partition routing: {size!r}")
script = "jobs/run_synthetic_tuning_config.sh" if is_loop_tuning else "jobs/run_synthetic_config.sh"
print(f"{job_name}\t{partition}\t{gres}\t{log_subdir}\t{script}")
PY
  )"
  IFS=$'\t' read -r job_name partition gres log_subdir job_script <<< "${job_metadata}"
  if [[ -z "${job_name}" || -z "${partition}" || -z "${gres}" || -z "${log_subdir}" || -z "${job_script}" ]]; then
    echo "ERROR: failed to parse job metadata for ${config_path}: ${job_metadata}" >&2
    exit 1
  fi
  log_dir="${SLURM_OUT_ROOT}/${log_subdir}"
  mkdir -p "${log_dir}"
  sbatch_args=(--parsable)
  if [[ "${MAX_PARALLEL}" -gt 0 && "${idx}" -ge "${MAX_PARALLEL}" ]]; then
    dependency_idx=$((idx - MAX_PARALLEL))
    sbatch_args+=(--dependency="afterany:${JOB_IDS[$dependency_idx]}")
  fi
  job_id="$(
    sbatch "${sbatch_args[@]}" \
      --partition="${partition}" \
      --gres="${gres}" \
      --job-name="${job_name}" \
      --output="${log_dir}/${job_name}-%j.out" \
      --export=ALL,ROOT_DIR="${ROOT_DIR}",CONFIG_PATH="${config_path}" \
      "${job_script}"
  )"
  JOB_IDS+=("${job_id}")
  echo "Submitted ${job_id} (${job_name}, partition=${partition}, gres=${gres}): ${config_path}"
done

dependency="$(IFS=:; echo "${JOB_IDS[*]}")"
# Aggregation is CPU-only (see jobs/collect_synthetic_sweep.sh). Do not request GPUs here:
# a gpu:1 collector counts against QOSMaxGRESPerUser and often fails after training jobs submit.
collector_partition="${COLLECT_PARTITION:-cpu}"
collector_job="$(
  sbatch --parsable \
    --dependency=afterany:${dependency} \
    --partition="${collector_partition}" \
    --output="${SLURM_OUT_ROOT}/synthetic_collect-%j.out" \
    --export=ALL,ROOT_DIR="${ROOT_DIR}",MANIFEST_PATH="${MANIFEST_PATH}",SUMMARY_DIR="${SUMMARY_DIR}",RESULT_ROOT="${RESULT_ROOT}",SLURM_OUT_DIR="${SLURM_OUT_ROOT}" \
    jobs/collect_synthetic_sweep.sh
)"

echo "Submitted collector job ${collector_job} with afterany dependency on: ${dependency}"
echo "Manifest: ${MANIFEST_PATH}"
echo "Slurm logs: ${SLURM_OUT_ROOT}"
echo "Summary CSV will be: ${SUMMARY_DIR}/summary.csv"
echo "Summary Markdown will be: ${SUMMARY_DIR}/summary.md"
