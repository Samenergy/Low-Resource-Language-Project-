#!/bin/bash
# One array task = one model x one language (all three tasks). Submit with submit.sh, not directly.
#
# EDIT the #SBATCH lines for Rocket: check partitions and GPU names with `sinfo -o "%P %G %l"`.
#SBATCH --job-name=conf-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=experiment/rocket/logs/%x_%A_%a.out
# TODO if needed: #SBATCH --account=<your project account>
# 8B models in bfloat16 need about 16 GB of GPU memory plus activations: ask for a GPU with >= 24 GB,
# e.g. #SBATCH --gres=gpu:a100:1 (the GPU type name on Rocket may differ).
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
# --skip_missing: a language without a Global PIQA config is skipped, as listed by prefetch.py.
python experiment/run.py --models "${MODEL}" --languages "${LANG_CODE}" --no_rebuild --skip_missing \
    --output_dir "${OUTPUT_DIR:-experiment/output}" ${RUN_ARGS:-}
