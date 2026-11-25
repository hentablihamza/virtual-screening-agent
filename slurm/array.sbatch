#!/bin/bash
#SBATCH --job-name=vs-agent
#SBATCH --array=1-@@N_BATCHES@@%@@MAX_CONCURRENT@@
#SBATCH --cpus-per-task=@@CPUS@@
#SBATCH --mem=@@MEM@@
#SBATCH --time=@@TIME@@
#SBATCH --partition=@@PARTITION@@
#SBATCH --output=@@LOG_DIR@@/batch_%a.out
#SBATCH --error=@@LOG_DIR@@/batch_%a.err

# vs-agent batched screening array.
# One array task scores one batch file; the agent merges them afterwards with
# collect_results. Edit the module loads / environment activation below to match
# your cluster, then submit with:  sbatch slurm/array.sbatch
set -euo pipefail

BATCH_DIR="@@BATCH_DIR@@"
RESULT_DIR="@@RESULT_DIR@@"
SCORER="@@SCORER@@"

# --- cluster environment -----------------------------------------------------
# module load miniconda3
# source activate vs-agent
# -----------------------------------------------------------------------------

INDEX=$(printf "%05d" "${SLURM_ARRAY_TASK_ID}")
INPUT="${BATCH_DIR}/batch_${INDEX}.csv"
OUTPUT="${RESULT_DIR}/batch_${INDEX}.out.csv"

mkdir -p "${RESULT_DIR}"

if [[ -s "${OUTPUT}" ]]; then
  echo "batch ${INDEX} already scored, skipping (checkpoint restart)"
  exit 0
fi

echo "scoring ${INPUT} with scorer '${SCORER}' on $(hostname)"
python -m vs_agent.batch_worker \
  --input "${INPUT}" \
  --output "${OUTPUT}.partial" \
  --scorer "${SCORER}"

mv "${OUTPUT}.partial" "${OUTPUT}"
echo "batch ${INDEX} done"
