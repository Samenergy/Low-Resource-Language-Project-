#!/bin/bash
# Submit one GPU task per model x language, then a rebuild of all_items.csv when all have finished.
# From the repository root on a Rocket login node:
#   OUTPUT_DIR=experiment/output_test RUN_ARGS="--num_samples 20" bash experiment/rocket/submit.sh   # test first
#   bash experiment/rocket/submit.sh                                                                # full run
#   RESCORE_PILOT=1 bash experiment/rocket/submit.sh       # full run that also rescores the pilot models
#     (recommended: the 20-item test showed 1-4% of answers differ between the pilot hardware and Rocket)
#   GPU=h200-141g bash experiment/rocket/submit.sh         # another GPU type (default a100-80g, as in Part 1)
#     (sinfo -p gpu shows the types and which nodes are idle; the GPU of each task is in its log)
# A test with --num_samples must use its own OUTPUT_DIR: in experiment/output its rebuild would replace the
# full all_items.csv with 20-item cells.
# Saved cells are skipped, so resubmitting resumes after a failure or time-out.
set -euo pipefail
mkdir -p experiment/rocket/logs

n_models=$(grep -v '^\s*#' experiment/rocket/models.txt | sed 's/#.*//; /^\s*$/d' | wc -l)
n_langs=$(grep -v '^\s*#' experiment/rocket/languages.txt | sed 's/#.*//; /^\s*$/d' | wc -l)
n=$((n_models * n_langs))
OUTPUT_DIR="${OUTPUT_DIR:-experiment/output}"
GPU="${GPU:-a100-80g}"
if [[ "${RUN_ARGS:-}" == *num_samples* && "${OUTPUT_DIR}" == "experiment/output" ]]; then
    echo "RUN_ARGS has --num_samples: set OUTPUT_DIR to a test folder (e.g. experiment/output_test)."; exit 1
fi
if [[ "${OUTPUT_DIR}" == "experiment/output" ]]; then
    # Keep the pilot items: rebuild.sbatch overwrites all_items.csv, compare_pilot.py reads this copy.
    if [[ ! -f experiment/output/pilot_all_items.csv ]]; then
        cp experiment/output/all_items.csv experiment/output/pilot_all_items.csv
        echo "saved the pilot items to experiment/output/pilot_all_items.csv"
    fi
    if [[ ! -d experiment/output/cells && "${RESCORE_PILOT:-0}" != "1" ]]; then
        # Fresh clone: cells/ is not committed. Recreate it from all_items.csv so pilot cells are not rescored.
        source experiment/rocket/env.sh
        python experiment/run.py --restore_cells
    elif [[ "${RESCORE_PILOT:-0}" == "1" ]]; then
        echo "RESCORE_PILOT=1: pilot cells are not restored, so the pilot models are scored again on Rocket"
    fi
fi
echo "${n_models} models x ${n_langs} languages = ${n} array tasks on gpu:${GPU}; OUTPUT_DIR=${OUTPUT_DIR} RUN_ARGS='${RUN_ARGS:-}'"

# %8: at most 8 tasks run at once; change it to suit the queue and the team's GPU quota.
array_id=$(sbatch --parsable --gres=gpu:${GPU}:1 --array=0-$((n - 1))%8 --export=ALL,RUN_ARGS="${RUN_ARGS:-}",OUTPUT_DIR="${OUTPUT_DIR}" \
    experiment/rocket/score_cell.sbatch)
rebuild_id=$(sbatch --parsable --dependency=afterany:${array_id} --export=ALL,OUTPUT_DIR="${OUTPUT_DIR}" \
    experiment/rocket/rebuild.sbatch)
echo "submitted array ${array_id} and rebuild ${rebuild_id}; watch with: squeue -u \$USER"
