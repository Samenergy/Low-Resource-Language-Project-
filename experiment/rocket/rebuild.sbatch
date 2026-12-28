#!/bin/bash
# Runs after all score_cell tasks (submit.sh adds the dependency): rebuild all_items.csv. CPU only.
#SBATCH --job-name=conf-rebuild
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=experiment/rocket/logs/%x_%j.out
#SBATCH --account=ealloc_ati-1-tran
# No --partition: Slurm's default partition (CPU). Set one if the default does not accept the account.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source experiment/rocket/env.sh
python experiment/run.py --rebuild_only --output_dir "${OUTPUT_DIR:-experiment/output}"
wc -l "${OUTPUT_DIR:-experiment/output}/all_items.csv"
