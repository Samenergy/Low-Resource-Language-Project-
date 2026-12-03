# Predicting AI Failure in Low-Resource Languages

Research codebase for evaluating whether **model confidence predicts failure**
on low-resource languages. We benchmark open-weight LLMs on three tasks across
four languages — English (high-resource control), Estonian, North Azerbaijani,
and Kinyarwanda — and measure task performance together with calibration
metrics (AUROC, ECE).

## Research Question

Do LLMs exhibit a **"strong English, weak target-language"** pattern, and does
their self-reported confidence (derived from token log-probabilities) predict
when they fail on low-resource inputs?

## Tasks & Datasets

| Task | Dataset | Split | Metric | Confidence source |
|------|---------|-------|--------|-------------------|
| Machine Translation (`mt`) | `openlanguagedata/flores_plus` | `devtest` | sentence-level chrF++ (`CHRF(word_order=2)`), pass threshold `--mt_threshold` (default 25.0) | `exp(mean_logprob)` over generated English translation |
| Multiple-Choice RC (`mc`) | `facebook/belebele` | `test` | Accuracy (A/B/C/D) | softmax over the 4 option-token logits |
| Topic Classification (`topic`) | `Davlan/sib200` | `test` | Accuracy (A–G over 7 categories) | softmax over the 7 option-token logits |

### Language codes (important!)

Estonian uses **different config codes per dataset family**:

- FLORES+: `ekk_Latn`
- Belebele / SIB-200: `est_Latn`

This is handled centrally in `src/config.py` (`LANGUAGE_CODES`).

MT direction is `<target_lang> -> eng_Latn` (English is the reference). The
English control for MT evaluates `eng_Latn -> eng_Latn` (identity baseline).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Hugging Face authentication

Several resources are gated. Log in and accept the licenses:

```bash
huggingface-cli login
```

Accept the model/dataset licenses for:

- `meta-llama/Llama-3.2-3B-Instruct`
- `google/gemma-2-2b-it`
- `openlanguagedata/flores_plus` (dataset)
- `facebook/belebele` (dataset)

## Usage

```bash
# Fast sweep: one model, 100 samples per split, all tasks & languages
python run_benchmark.py \
  --models Qwen/Qwen2.5-3B-Instruct \
  --num_samples 100

# Full splits
python run_benchmark.py --num_samples all

# Subset of tasks / languages
python run_benchmark.py --tasks mt mc --languages est kin --num_samples 50

# Custom output dir + MT threshold
python run_benchmark.py --output_dir results_v2 --mt_threshold 30.0
```

### CLI flags

- `--models` — HF model ids (default: all 5 candidates in `src/config.py`)
- `--tasks` — subset of `mt`, `mc`, `topic`
- `--languages` — subset of `eng`, `est`, `azj`, `kin`
- `--num_samples` — integer, or `all`/`none` for full splits (default `100`)
- `--output_dir` — default `results`
- `--mt_threshold` — chrF++ pass threshold (default `25.0`)
- `--word_freq` — optional JSON `{word: count}` for unseen-word rate
- `--dtype` — `bfloat16` (default), `float16`, `float32`
- `--max_new_tokens` — MT generation length (default `256`)

## Outputs

```
results/
  raw/<model_slug>_<task>_<lang>.csv   # row-level predictions + confidence + coverage
  summary_metrics.csv                  # per model/task/language aggregates
  REPORT.md                            # human-readable analysis
```

`summary_metrics.csv` columns:
`model, task, language, n_samples, accuracy_or_chrf, mean_confidence,
overconfidence_gap, auroc, ece, mean_subword_fertility`

`REPORT.md` compares English control vs. target languages, flags models
matching the "strong English, weak target" criteria, and lists up to 5
high-confidence failure examples (`confidence > 0.70` but wrong) per run.

## Project Structure

```
run_benchmark.py      # CLI entrypoint
src/
  config.py           # task/language/model registry, SIB-200 letter map
  data_loader.py      # FLORES+, Belebele, SIB-200 loaders
  inference.py        # HF model wrapper (chat templates, logprob extraction)
  metrics.py          # AUROC, ECE, chrF++
  coverage.py         # pre-inference input features (fertility, unseen words)
```

## Notes

- Models are loaded with `dtype=bfloat16` and `device_map="auto"`.
- Chat templates are used when available; models without system-role support
  (e.g. Gemma) fall back gracefully.
- MC confidence is a softmax over **only** the option-token logits, so
  probabilities sum to 1.0 across the choices.
