#!/bin/bash
# GPU check after prepare.sh:  sbatch experiment/rocket/gpu_check.sbatch
# Shows the GPU and driver, checks that torch sees the GPU and supports bfloat16, then loads every model in
# models.txt and scores 3 English Belebele items (preflight.py --load), printing the answer-token masses
# and the time per item. Log: experiment/rocket/logs/gpu_check_<jobid>.out: paste it back.
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --job-name=gpu_check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=experiment/rocket/logs/%x_%j.out
set -uo pipefail

cd "${SLURM_SUBMIT_DIR}"
source experiment/rocket/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # compute nodes use only the cache filled by prepare.sh

echo "== node"; hostname; date; git log --oneline -1
echo "== GPU"; nvidia-smi
echo "== torch"
python - <<'PYEOF'
import torch
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "| bf16 supported:", torch.cuda.is_bf16_supported())
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print("bf16 matmul ok:", bool(torch.isfinite(x @ x).all()))
PYEOF

echo "== preflight --load (each model: load, 3 items, masses)"
MODELS=$(grep -v '^\s*#' experiment/rocket/models.txt | sed 's/#.*//; /^\s*$/d')
for m in $MODELS; do
    start=$(date +%s)
    python experiment/preflight.py --load --models "$m"
    echo "   $m: exit $?, $(( $(date +%s) - start )) s including loading"
done
echo "== done $(date)"
