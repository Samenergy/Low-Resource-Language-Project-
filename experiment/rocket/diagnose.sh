#!/bin/bash
# Read-only check of the Rocket environment for this pipeline: changes nothing, installs nothing,
# downloads nothing (one HTTP header request tests internet access). Run from the repository root:
#   bash experiment/rocket/diagnose.sh
# Output goes to the screen and to experiment/rocket/logs/diagnose_<date>.txt; paste that file back.

cd "$(dirname "$0")/../.." || exit 1
mkdir -p experiment/rocket/logs
LOG="experiment/rocket/logs/diagnose_$(date +%Y%m%d_%H%M%S).txt"

section() { printf '\n========== %s ==========\n' "$1"; }
run() { printf '$ %s\n' "$*"; timeout 60 bash -c "$*" 2>&1 | head -n "${LINES_MAX:-40}"; }

{
section "1. Where and who"
run 'date; hostname; whoami; pwd'
run 'cat /etc/os-release | head -3'
echo "SHELL=$SHELL"

section "2. Git: branch and state (must be Sam_exp)"
run 'git branch --show-current'
run 'git log --oneline -3'
run 'git status --short | head -20'
run 'git remote -v'

section "3. Line endings of the shell scripts (CRLF would break them)"
for f in experiment/rocket/*.sh experiment/rocket/*.sbatch; do
    if grep -q $'\r' "$f"; then echo "CRLF: $f"; else echo "ok:   $f"; fi
done

section "4. Modules: Python and CUDA"
run 'type module'
LINES_MAX=60 run 'module -t avail python 2>&1 | sort -u'
LINES_MAX=60 run 'module -t avail cuda 2>&1 | sort -u'
run 'module list'
run 'which python3; python3 --version'

section "5. Slurm: partitions, time limits, GPUs"
LINES_MAX=60 run 'sinfo -o "%20P %5a %12l %6D %25G %8c %10m"'
LINES_MAX=60 run 'sinfo -N -o "%N %P %G" | sort -k2,3 -u'
run 'scontrol show config | grep -iE "^(ClusterName|MaxArraySize|DefMemPerCPU|MaxJobCount)"'

section "6. Your account, QOS and limits"
run 'sacctmgr -n show assoc user=$USER format=cluster,account,partition,qos,maxjobs,grptres'
run 'sacctmgr -n show qos format=name,maxwall,maxtrespu,maxjobspu | head -20'
run 'squeue -u $USER'

section "7. Disk space and quota"
run 'df -h "$HOME" "$PWD"'
run 'quota -s'
run 'lfs quota -h -u $USER "$PWD"'
run 'du -sh "$PWD"'
run 'ls -d /gpfs/space/projects/* /gpfs/helios/home/* 2>/dev/null | head -5'
echo "HF_HOME=${HF_HOME:-<not set>}"
run 'du -sh ~/.cache/huggingface'

section "8. Internet from this node (header only)"
run 'curl -sS -I --max-time 15 https://huggingface.co | head -1'
run 'curl -sS -I --max-time 15 https://download.pytorch.org/whl/ | head -1'

section "9. GPU on this node (login nodes usually have none)"
run 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv'
run 'nvidia-smi | head -4'

section "10. Pipeline files"
run 'ls experiment/rocket/'
echo "--- models.txt (active lines)"; grep -v '^\s*#' experiment/rocket/models.txt | sed '/^\s*$/d'
echo "--- languages.txt (active lines)"; grep -v '^\s*#' experiment/rocket/languages.txt | sed '/^\s*$/d'
echo "--- TODOs left in the scripts"; grep -n "TODO" experiment/rocket/*.sh experiment/rocket/*.sbatch experiment/rocket/*.txt
echo "--- #SBATCH lines of score_cell.sbatch"; grep -n "^#SBATCH" experiment/rocket/score_cell.sbatch
run 'ls -la experiment/output/ | head'
run 'wc -l experiment/output/all_items.csv'

section "11. Python syntax of the pipeline (standard library only)"
run 'python3 -c "import ast,glob; fs=glob.glob(\"experiment/*.py\")+glob.glob(\"experiment/rocket/*.py\"); [ast.parse(open(f).read(),f) for f in fs]; print(len(fs),\"files ok\")"'

section "12. Environment from setup_env.sh (only if already set up)"
if [ -f experiment/rocket/env.sh ]; then
    run 'cat experiment/rocket/env.sh'
    run 'source experiment/rocket/env.sh && python --version && python -c "import torch, transformers, datasets, pandas, sklearn; print(\"torch\", torch.__version__, \"cuda build\", torch.version.cuda, \"| transformers\", transformers.__version__, \"| datasets\", datasets.__version__, \"| pandas\", pandas.__version__)"'
else
    echo "not set up yet (no experiment/rocket/env.sh): expected before step 4"
fi

section "Done"
echo "Saved to $LOG"
} 2>&1 | tee "$LOG"
