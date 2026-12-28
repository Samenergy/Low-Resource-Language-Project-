#!/bin/bash
# One array task = one model x one language (all three tasks). Submit with submit.sh, not directly.
#
# Rocket settings (account, partition and GPU as in the team's apertus_smoke.sbatch). --time from the
# 20-item test (2026-12-28): slowest model SmolLM3 0.76 s/item x 1207 items = 15 min; 1 h leaves 4x margin.
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --job-name=conf-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=experiment/rocket/logs/%x_%A_%a.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source experiment/rocket/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # everything comes from the cache filled by prefetch.py

mapfile -t MODELS < <(grep -v '^\s*#' experiment/rocket/models.txt | sed 's/#.*//; /^\s*$/d')
mapfile -t LANGS < <(grep -v '^\s*#' experiment/rocket/languages.txt | sed 's/#.*//; /^\s*$/d')
MODEL="${MODELS[$((SLURM_ARRAY_TASK_ID / ${#LANGS[@]}))]}"
LANG_CODE="${LANGS[$((SLURM_ARRAY_TASK_ID % ${#LANGS[@]}))]}"
echo "task ${SLURM_ARRAY_TASK_ID}: ${MODEL} ${LANG_CODE} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# --no_rebuild: parallel tasks must not write all_items.csv at the same time (rebuild.sbatch does it).
# No --skip_missing: prefetch.py found every task/language, so a cell that cannot load is an error and
# stops the task (add --skip_missing via RUN_ARGS only for a language that really lacks a task).
python experiment/run.py --models "${MODEL}" --languages "${LANG_CODE}" --no_rebuild \
    --output_dir "${OUTPUT_DIR:-experiment/output}" ${RUN_ARGS:-}
