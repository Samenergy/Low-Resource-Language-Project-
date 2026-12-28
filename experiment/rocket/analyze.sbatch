#!/bin/bash
# Step 4 analysis on a CPU node, after rebuild.sbatch: every target, then analysis/SUMMARY.md.
# Edit TARGETS and RELATED below (RQ2: the source related to each target).
#SBATCH --job-name=conf-analyze
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=experiment/rocket/logs/%x_%j.out
#SBATCH --account=ealloc_ati-1-tran
# No --partition: Slurm's default partition (CPU). Set one if the default does not accept the account.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source experiment/rocket/env.sh
TARGETS="${TARGETS:-kin lin yor zul}"
RELATED="${RELATED:-kin=swa lin=swa yor=swa zul=swa}"   # TODO: the team's choice of related proxy per target
# Proxies: the pilot sources, not the other targets (analyze_all.py's default would use every other language).
SOURCES="${SOURCES:-eng est azj swa}"
python experiment/status.py --not_available ${NOT_AVAILABLE:-} || echo "WARNING: some cells are missing or incomplete"
python experiment/analyze_all.py --targets ${TARGETS} --sources ${SOURCES} --related ${RELATED} ${ANALYZE_ARGS:-}
