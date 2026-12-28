#!/bin/bash
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=apertus_smoke
#SBATCH --output=/gpfs/helios/home/etais/hpc_sam/work/model_organisms_results/logs/%x_%j.out
#SBATCH --error=/gpfs/helios/home/etais/hpc_sam/work/model_organisms_results/logs/%x_%j.err
set -euo pipefail
export PYTHONNOUSERSITE=1
export HF_HOME="$HOME/hf_cache"
export RESULTS_ROOT="$HOME/work/model_organisms_results"
source "$HOME/work/.venv-calib/bin/activate"
cd "$HOME/work/Low-Resource-Language-Project-"
PYTHONPATH=experiment python experiment/run.py --models swiss-ai/Apertus-8B-2509 --languages eng swa kin --num_samples 50 --output_dir "$RESULTS_ROOT/apertus-8b-2509_smoke"
