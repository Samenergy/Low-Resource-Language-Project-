# Running Part 2 on Rocket

Everything runs on Rocket; nothing is downloaded on a laptop. All commands are run from the
repository root on a Rocket login node (Open OnDemand shell or ssh), unless a step says otherwise.
Lines marked TODO in the scripts need Rocket-specific values (module name, partition, GPU type,
account): check them with `module avail`, `sinfo -o "%P %G %l"` and the HPC documentation.

## 0. Before Rocket: decide

- The 15 proxy languages: add them to `data.py` (`LANGUAGE_CONFIGS`) and to `rocket/languages.txt`.
- The Olmo Hybrid 7B model id: put it in `rocket/models.txt`; check the other ids on huggingface.co.
- The open decisions in `ANALYSIS_PLAN.md`.

## 1. Setup (once)

With an existing environment (the team has `~/work/.venv-calib` and `~/hf_cache`), only write `env.sh`:

```
cat > experiment/rocket/env.sh <<'EOF'
export PYTHONNOUSERSITE=1
source $HOME/work/.venv-calib/bin/activate
export HF_HOME=$HOME/hf_cache
EOF
```

Otherwise create a new one:

```
git clone <repo> && cd <repo>
# edit PYTHON_MODULE and CUDA_INDEX in experiment/rocket/setup_env.sh, then:
bash experiment/rocket/setup_env.sh
source experiment/rocket/env.sh
hf auth login            # a token whose account accepted the Gemma and Llama licences
```

## 2. Download data and models (login node, needs internet)

```
python experiment/rocket/prefetch.py
```

It caches every dataset split and model in `hf_cache/` (several tens of GB with 8B models: check
the project disk quota) and lists task/language pairs that do not exist (likely some Global PIQA
languages). The GPU jobs then run offline.

## 3. Check data and models (minutes)

```
python experiment/run.py --check_data --languages $(grep -v '^#' experiment/rocket/languages.txt | sed 's/#.*//')
python experiment/preflight.py --models $(grep -v '^#' experiment/rocket/models.txt | sed 's/#.*//')
```

`--check_data` must end with CHECK PASSED (not-available pairs are listed, not failed). `preflight.py`
must end with PREFLIGHT PASSED: one-token answer choices, no open `<think>` block (SmolLM3), and pilot
prompts unchanged. Then, on a GPU (an interactive OnDemand GPU session or a short job), score 3 items
per model and check that the masses are close to 1:

```
python experiment/preflight.py --load --models <each new model id>
```

## 4. 20-item test run (a separate output folder)

```
OUTPUT_DIR=experiment/output_test RUN_ARGS="--num_samples 20" bash experiment/rocket/submit.sh
```

Look at `experiment/rocket/logs/`: every cell prints accuracy, mean scores, masses, verbal parse rate
and seconds per item. Use the seconds per item to set `--time` in `score_cell.sbatch` (one task = one
model and one language, 1207 items, 5 prompts each), with a margin. Any mass WARNING: stop and look.
Then compare with the pilot item by item: `python experiment/compare_pilot.py --new experiment/output_test`.

Result of the test on 2026-12-28 (all 120 cells done): 0.14-0.76 s/item, so a task takes at most 15 min
and `--time` is 1 h. Qwen and Gemma, with unchanged prompts, gave a different answer than the pilot on
1-1.3% of items, Llama (prompt date changed) on 4.3%; confidence scores moved by up to 0.1-0.4 on single
items. SmolLM3's 1/0 P(True) prompt has mass 0.68-0.89 in every cell (it starts a sentence instead of
answering `1`/`0`); `robustness.py` reports the subset without low-mass cells.

## 5. Full run

```
RESCORE_PILOT=1 bash experiment/rocket/submit.sh    # recommended: all models scored on Rocket
bash experiment/rocket/submit.sh                    # or: keep the pilot cells from the Mac run
```

It first copies the pilot items to `experiment/output/pilot_all_items.csv` (for `compare_pilot.py`).
Without `RESCORE_PILOT=1`, a fresh clone restores `experiment/output/cells/` from the committed
`all_items.csv`, so the pilot models are not rescored for the pilot languages. With it, every cell is
scored on Rocket (same GPU, software and prompts for all models; recommended, see step 4). One array task per model x language, at most
8 at once (`%8` in `submit.sh`), then `rebuild.sbatch` writes `all_items.csv`. A failed or timed-out
task: run `submit.sh` again; finished cells are skipped. Check with `squeue -u $USER` and the logs.

## 6. Check the run, then analyse (CPU, no GPU needed)

While jobs run, and before analysing:

```
python experiment/status.py --not_available piqa/lin ...    # pairs prefetch.py reported as not available
```

It lists missing or incomplete cells (resubmit with `submit.sh`) and cells whose mean answer-token mass
is below 0.90. When every cell is done:

```
sbatch experiment/rocket/analyze.sbatch      # or run analyze_all.py by hand:
python experiment/analyze_all.py --targets kin lin yor zul --related kin=swa lin=... yor=... zul=...
```

For each target it runs `analyze.py` and `robustness.py` into `experiment/analysis/<target>/`, then writes
`experiment/analysis/summary_by_target.csv` and `SUMMARY.md`: RQ1-RQ4 per target, a claim marked as holding
only if it holds in the main analysis and with each model left out (`ANALYSIS_PLAN.md`). Sources are every
non-target language unless `--sources` is given. Then commit `experiment/output/all_items.csv` and
`experiment/analysis/` (not `hf_cache/`, `output_test/` or `rocket/logs/`, which `.gitignore` excludes).

## Notes

- Without `RESCORE_PILOT=1` the pilot cells come from the Mac run and the rest from Rocket; bfloat16
  results differ between them (step 4). Rescoring everything on Rocket avoids mixing the two.
- 8B models in bfloat16 take about 16 GB of GPU memory: ask for a GPU with at least 24 GB.
