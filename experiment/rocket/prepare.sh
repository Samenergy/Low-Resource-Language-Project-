#!/bin/bash
# Login node, from the repository root:  bash experiment/rocket/prepare.sh
# 1. Hugging Face login status  2. download datasets and models into HF_HOME (prefetch.py)
# 3. --check_data for every language  4. preflight.py (tokenizers and prompts, no GPU).
# Everything is logged to experiment/rocket/logs/prepare_<date>.txt: paste that file back.
# Safe to rerun: finished downloads are reused.

cd "$(dirname "$0")/../.." || exit 1
mkdir -p experiment/rocket/logs
LOG="experiment/rocket/logs/prepare_$(date +%Y%m%d_%H%M%S).txt"
source experiment/rocket/env.sh

active() { grep -v '^\s*#' "$1" | sed 's/#.*//; /^\s*$/d'; }
section() { printf '\n========== %s ==========\n' "$1"; }

{
section "0. Setup"
date; git branch --show-current; git log --oneline -1
echo "HF_HOME=$HF_HOME"; python --version
mkdir -p "$HF_HOME"
echo "models:" $(active experiment/rocket/models.txt)
echo "languages:" $(active experiment/rocket/languages.txt)

section "1. Hugging Face login"
if ! hf auth whoami; then
    echo "NOT LOGGED IN: run 'hf auth login' (token from huggingface.co/settings/tokens), then rerun this script."
    exit 1
fi

section "2. Download datasets and models (prefetch.py)"
python experiment/rocket/prefetch.py
echo "prefetch exit code $?"
du -sh "$HF_HOME"

section "3. Data check, all languages (run.py --check_data)"
python experiment/run.py --check_data --languages $(active experiment/rocket/languages.txt)
echo "check_data exit code $?"

section "4. Tokenizers and prompts (preflight.py, no GPU)"
python experiment/preflight.py --models $(active experiment/rocket/models.txt)
echo "preflight exit code $?"

section "Done"
echo "Saved to $LOG"
} 2>&1 | tee "$LOG"
