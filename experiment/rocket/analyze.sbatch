#!/bin/bash
# Step 4 analysis on a CPU node, after rebuild.sbatch: every target, then analysis/SUMMARY.md.
# Edit TARGETS and RELATED below (RQ2: the source related to each target).
#SBATCH --job-name=conf-analyze
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=experiment/rocket/logs/%x_%j.out
#SBATCH --account=ealloc_ati-1-tran
# No --partition: Slurm's default partition (CPU). Set one if the default does not accept the account.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source experiment/rocket/env.sh
TARGETS="${TARGETS:-kin lin yor zul}"
# RQ2 related proxy: closest relative in the proxy set (Global PIQA has no Kirundi; Lingala's nearest is Swahili)
RELATED="${RELATED:-kin=swa lin=swa yor=ibo zul=xho}"
# Proxies: the pilot sources, not the other targets (analyze_all.py's default would use every other language).
SOURCES="${SOURCES:-eng est azj swa xho ibo hau amh bam plt fra rus hin tur fin}"
# Own folder, so the 4-proxy results in experiment/analysis/<target>/ are kept.
OUTDIR="${OUTDIR:-experiment/analysis/proxies15}"
# The scored items: the rebuild of submit.sh's OUTPUT_DIR (e.g. INPUT=experiment/output_h200/all_items.csv).
INPUT="${INPUT:-experiment/output/all_items.csv}"
echo "input ${INPUT} -> ${OUTDIR}"
python experiment/status.py --output_dir "$(dirname "${INPUT}")" --not_available ${NOT_AVAILABLE:-} \
    || echo "WARNING: some cells are missing or incomplete"
python experiment/analyze_all.py --input "${INPUT}" --targets ${TARGETS} --sources ${SOURCES} --related ${RELATED} --outdir ${OUTDIR} ${ANALYZE_ARGS:-}
