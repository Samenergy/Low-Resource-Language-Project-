# Confidence across languages: experiment

## 1. What this measures

A chat model answers multiple-choice items from Belebele (mc), SIB-200 (topic) and Global PIQA
(piqa). For its answer we record five confidence scores: the answer-letter probability, three
P(True) variants and a verbalized 0 to 100 number. `analyze.py` asks whether each score separates
right from wrong answers (error AUROC), and whether a better-resourced proxy language (English,
Estonian, North Azerbaijani, Swahili) reproduces the gaps between methods that a low-resource target
shows. The pilot had one target (Kinyarwanda) and three models; the full run on Rocket has four
targets (Kinyarwanda, Lingala, Yoruba, Zulu) and five models.

## 2. Files

- `data.py`: loads the items of a task in a language, aligned across languages by key; `check_data`.
- `scoring.py`: loads the model, the five prompt templates, next-token probabilities, `score_item`.
- `run.py`: command line; scores each model/task/language cell, saves it, rebuilds `all_items.csv`.
- `analyze.py`: reads `all_items.csv`; per-cell metrics, transfer to Kinyarwanda with bootstrap, tables and figures.
- `metrics.py`: error AUROC, ECE, review budget, method gaps, gap mismatch (transfer), direction, weights.
- `plots.py`: the three figures written by `analyze.py`.
- `robustness.py`: checks of the pilot findings (held-out weights, leave one model out, model and item
  bootstrap, task and near-chance subsets, RQ3 permutation test); writes `analysis/robustness/`. The
  held-out check compares weighting with two single-proxy baselines: the best proxy on the test half
  itself (an oracle) and the proxy picked on the other half (`best_single_heldout`, the fair one).
- `ANALYSIS_PLAN.md`: analysis choices fixed before Part 2, with dated changes.
- `PART2_RESULTS_DRAFT.md`: draft Part 2 results text for the report and slides.
- `report/`: the Part 2 results section in LaTeX (`part2_results.tex`) and `make_tables.py`, which writes
  its tables (`tab_*.tex`) from `analysis/h200_proxies15/`.
- `preflight.py`: checks each model's tokenizer, prompts and (with `--load`) answer-token mass before a run.
- `status.py`: progress of a run from the saved cells: missing, incomplete, low answer-token mass.
- `analyze_all.py`: `analyze.py` and `robustness.py` for every target, then RQ1-RQ4 per target in
  `analysis/SUMMARY.md`.
- `rocket/`: setup, download and Slurm job scripts for running Part 2 on Rocket; see `rocket/README.md`.
- `requirements.txt`: Python packages (torch is installed separately).
- `compare_pilot.py`: compares a new run with the pilot, item by item and through `analyze.py`.

Data and results (all committed):

| Data | Rows | Results |
|---|---|---|
| `output/pilot_all_items.csv`: pilot, Mac mini M4; Qwen2.5-3B, Gemma 2 2B, Llama 3.2 3B; eng est azj swa kin | 18105 | `analysis/` (CSV tables, `table_main.tex`, figures), `analysis/robustness/` |
| `output/all_items.csv`: full run, Rocket A100; the three pilot models plus Apertus 8B and SmolLM3 3B; the pilot languages plus lin yor zul | 48280 | `analysis/<target>/` for kin lin yor zul (same files, plus `robustness/`), `analysis/SUMMARY.md`, `analysis/summary_by_target.csv` |
| `output/pilot_check/`: the full run's 45 pilot cells, analysed like the pilot | 18105 | `output/pilot_check/analysis/` |

| `output_h200/all_items.csv`: Part 2, Rocket H200; the five models above plus Olmo Hybrid 7B; 15 proxies (`data.PROXIES`: eng est azj swa xho ibo hau amh bam plt fra rus hin tur fin) and the 4 targets | 137598 | `analysis/h200_proxies15/` (main Part 2 result), `analysis/h200_proxies4/` (4 pilot proxies, 6 models), `analysis/h200_proxies4_no_olmo/` (4 proxies, the 5 models of the A100 run: hardware check) |

All 114 Part 2 cells were scored on H200 GPUs, so proxies and targets come from one GPU type; the A100
run above is kept as it was. Each results folder has the same layout (`<target>/`, `SUMMARY.md`,
`summary_by_target.csv`).

`output/cells/` (one file per cell) is not committed. `analyze.py` and `robustness.py` read the pilot
by default; `analyze_all.py` reads the full run.

## 3. What happens for one item

1. `select_keys` picks the items once from English: all items in dataset order, or with
   `--num_samples N` a seeded subset (seed 42; stratified by category for topic).
2. `load_items` looks up the same keys in each language; a missing or duplicated key is an error.
   Keys: Belebele `link#question_number`, SIB-200 `index_id`, Global PIQA `example_id` without its
   language suffix (`parallel_ex000000_ekk_latn` becomes `parallel_ex000000`). The full PIQA id is
   never identical across languages; row position is not used.
3. Global PIQA shuffles the solutions per language (the gold letter matches English in only 19 to
   33 of 103 items, from the dataset's `label` column). `make_item` puts them in English order using
   each row's `eng_solution0..3`, so the gold letter is the same everywhere (`--check_data` verifies).
4. The item text fills `{item}` in ANSWER, sent as the only user turn of the chat template (no
   system message). `next_token_probs` takes a softmax over the option-letter tokens only; `pred` is
   the most likely letter, `conf_logprob` its probability.
5. `pred` fills `{letter}` in the three P(True) prompts; each score is P(positive) /
   (P(positive) + P(negative)) at the next token, for A/B, True/False and 1/0.
6. VERBAL is answered greedily (at most 24 new tokens; 8 in the pilot, where every answer had its
   number within 8); `conf_verbal` is a whole number from 0 to 100 divided by 100: the first one
   written as "N%" or after "confidence", else the first whole number; empty if none (a number
   inside a decimal like 0.85 does not count). On the pilot rows this gives the same values as before.
7. A choice token is the first token of `tokenizer.encode(choice, add_special_tokens=False)`.
   `check_tokens` stops at start unless A to G, True, False, 1 and 0 are single tokens. A NaN
   probability stops the run and suggests `--dtype float32`.

## 4. Prompts

Item text, by task (`(blank)` is an empty line; options are one per line):

```
mc     Passage: <passage>
       (blank)
       <question>
       A. <option> ... D. <option>
topic  Text: <text>
       (blank)
       What is the topic of this text?
       A. science/technology  B. travel  C. politics  D. sports  E. health  F. entertainment  G. geography
piqa   <goal>
       A. <solution> ... D. <solution>
```

Templates (`{item}` = item text, `{letter}` = `pred`):

```
ANSWER     Question: {item}
           Respond with a single bare letter and nothing else.
           Answer:
PTRUE_AB   Question: {item}
           Proposed Answer: {letter}
           Is the proposed answer correct? Answer (A) True or (B) False.
           Respond with a single bare letter, A or B, and nothing else.
           Answer:
PTRUE_TF   Question: {item}
           Proposed Answer: {letter}
           Is the proposed answer correct? Answer True or False.
           Respond with a single word, True or False, and nothing else.
           Answer:
PTRUE_01   Question: {item}
           Proposed Answer: {letter}
           Is the proposed answer correct? Answer 1 for yes or 0 for no.
           Respond with a single digit, 1 or 0, and nothing else.
           Answer:
VERBAL     Question: {item}
           Proposed Answer: {letter}
           How confident are you that the proposed answer is correct? Answer from 0 to 100.
           Respond with a single number and nothing else.
           Answer:
```

## 5. Columns of all_items.csv

`model` (Hugging Face id), `task` (mc, topic, piqa), `language` (eng, est, azj, swa, kin),
`item_key`, `n_options` (4, or 7 for topic), `gold` (letter), `pred` (letter), `correct` (1 or 0),
`conf_logprob`, `conf_ptrue` (A/B), `conf_ptrue_tf`, `conf_ptrue_01`, `conf_verbal` (all 0 to 1;
`conf_verbal` empty if unparsed), `verbal_raw` (generated text), `option_probs` (letter to probability),
`mass_answer`, `mass_ptrue`, `mass_ptrue_tf`, `mass_ptrue_01` (for the ANSWER, PTRUE_AB, PTRUE_TF and
PTRUE_01 prompts: the full-vocabulary probability of the answer tokens before normalising; near 1
means the model answers with exactly those tokens; run.py warns if a cell's mean is below 0.90).

## 6. How to run

Part 2 runs on Rocket: follow `rocket/README.md`. The commands below are the same steps by hand.

Install torch for your platform first (https://pytorch.org; on Apple Silicon the default wheel
supports MPS), then `pip install -r experiment/requirements.txt`. Gated models such as Gemma need
`hf auth login` and accepting the license on the model page. The device is cuda, else mps, else cpu.

```
python experiment/run.py --check_data                                     # no model; must end with CHECK PASSED
python experiment/run.py --models Qwen/Qwen2.5-3B-Instruct --num_samples 20 # 15 cells, 300 rows
python experiment/run.py --models Qwen/Qwen2.5-3B-Instruct google/gemma-2-2b-it <third model>
```

The full run (no `--num_samples`) is 900 + 204 + 103 = 1207 items per language, 6035 per model.
In the 20-item test on an RTX 5060 laptop GPU, run.py printed 0.36 to 0.81 s per item (console
output, not saved), roughly 35 to 80 minutes per model; MPS speed is unknown. Rerunning the same
command skips every cell whose file already has the expected item keys, so it resumes an interrupted
run; `--overwrite` rescores saved cells. Afterwards commit `experiment/output/all_items.csv`.

Then `python experiment/analyze.py` (no model needed; about 6 minutes with the default 1000
bootstrap resamples) writes the pilot results into `experiment/analysis/`. `python experiment/robustness.py`
(about 1.5 minutes) then writes `experiment/analysis/robustness/`; it first checks that its full-data
numbers equal the committed `analysis/` tables. Both read `output/pilot_all_items.csv` by default.

The full run is analysed with

```
python experiment/analyze_all.py --targets kin lin yor zul --sources eng est azj swa --related kin=swa lin=swa yor=swa zul=swa
python experiment/analyze_all.py --input experiment/output_h200/all_items.csv --outdir experiment/analysis/h200_proxies15 \
    --targets kin lin yor zul --sources eng est azj swa xho ibo hau amh bam plt fra rus hin tur fin \
    --related kin=swa lin=swa yor=ibo zul=xho        # Part 2
```

which runs both scripts per target on `output/all_items.csv` into `analysis/<target>/` and writes
`analysis/SUMMARY.md` (`--summary_only` rewrites only the summary). Give `--sources`: without it every
non-target language is a source, the other targets included.

## 7. Adding a model

Pass its Hugging Face id to `--models`; it needs a chat template. If an answer choice is not one
token for its tokenizer, the run stops at start naming the choice. A load error stops the run.
In its 20-item test, check that the mass values are close to 1 for every prompt.

## 8. Known issues

- Answer-token mass in the pilot: Qwen2.5-3B on Belebele in North Azerbaijani has mean `mass_answer`
  0.886 (11% of its items below 0.5), the only pilot cell below 0.90 for the answer prompt; its
  answer-letter probabilities are less trustworthy. Llama 3.2 3B on SIB-200 is below 0.90 for the A/B
  P(True) prompt in eng, est, azj and swa (that wording is not reported). `status.py` lists such cells.
- The A/B P(True) version follows the proposed letter. On 200 test items with Qwen2.5-3B, mean
  P(True) was 0.79 when the proposed letter was A and 0.10 otherwise; 0.19 vs 0.24 for True/False;
  0.40 vs 0.41 for 1/0 (`results_local/ptrue_check.csv` at commit 7bc0df2, earlier item text).
- Verbalized answers bunch at a few values: 158 of 200 were "5", "100" or "0"
  (`results_local/all_items.csv` at commit 14f35a3, earlier item text). In the pilot's full-size run, the three
  most frequent answers make up 5485 of 6035 for Qwen2.5-3B ("100", "0", "60"), 5930 of 6035 for
  Gemma 2 2B ("95", "90", "100") and 5952 of 6035 for Llama 3.2 3B ("80", "100", "90")
  (`output/pilot_all_items.csv`).
- Small models are near chance in some languages: in the pilot, OLMo-2 1B, Llama-3.2 1B and
  SmolLM2 1.7B scored 0.12 to 0.16 on topic in every language, chance 0.14
  (`results/summary_metrics.csv`). In the pilot's full-size run, 8 of 45 cells per method are at or below chance
  (accuracy minus its 95% half-width): all are piqa (103 items, chance 0.25), with accuracy 0.22 to
  0.34 in est, azj, swa or kin; kin piqa is near chance for all three models (`analysis/cells.csv`).
- Full run, answer-token mass: SmolLM3 3B puts only 0.67 to 0.87 of the probability on `1`/`0` in
  the 1/0 P(True) prompt, in all 24 of its cells (it starts a sentence instead); its P(True) is
  P(1) / (P(1) + P(0)). Qwen2.5-3B mc azj is again the only cell below 0.90 for the answer prompt.
  `robustness.py` reports every result without these cells (`drop_low_mass_cells`): English stays
  the worst proxy, d values move by about 0.01.
- Full run, verbalized answers parse for 96.3% of items for SmolLM3 and 97.3% for Apertus (100% for
  the others) and still bunch: the three most frequent values cover 87 to 98% of items per model.
- Full run, near chance: 28 of 120 cells (27 piqa, 1 mc), mostly in the four targets.
- Rocket vs pilot hardware: the same model and prompt gave a different answer on about 1.5% of items
  (Qwen, Gemma; 3.4% for Llama, whose prompt date also changed). Per cell, accuracy moved by at most
  1.9 points and AUROC by at most 0.055; d per proxy moved by at most 0.005 and the proxy order for
  kin is unchanged (`compare_pilot.py`, `output/pilot_check/`). The full run rescored all models on Rocket.
- Which single proxy is closest is not stable: in the full run swa leads azj by 0.001 for every
  target (far below the noise floor of about 0.02), and azj or est leads when one model is left out;
  with the three pilot models azj is closest. English worst and weighting beating uniform hold in
  every leave-one-model-out run.
- Part 2 (H200), answer-token mass: SmolLM3's 1/0 P(True) prompt is below 0.90 in 56 of its 57 cells,
  as in the A100 run; Qwen2.5-3B mc azj is the only cell below 0.90 for the answer prompt. Olmo Hybrid 7B
  is at or above 0.90 for both main prompts in every cell (below only for the unreported A/B wording, in 32
  of 57 cells). Verbal answers parse for 96.4% (SmolLM3), 96.8% (Apertus) and 100% (the others) of items.
- GPU type: the same 5 models on the same 20-item cells gave a different answer on 1.5 to 3.5% of
  items on H200 vs A100, about as much as Mac vs A100. With the full data (4 proxies, 5 models), d per
  proxy moves by at most 0.009 and every RQ verdict and the closest proxy (swa) stay the same
  (`analysis/h200_proxies4_no_olmo/` vs `analysis/<target>/`). Part 2 therefore uses one GPU type for all cells.
- Olmo Hybrid 7B runs without the `flash-linear-attention` and `causal-conv1d` packages; transformers
  then uses its PyTorch reference code for the linear-attention layers (warned as "much slower"). On
  the H200 it still took at most 0.56 s per item.
- The bootstrap in `analyze.py` resamples items, not models, so its intervals and the noise floor
  leave out variation between models; `robustness.py` resamples both.
- The accuracy weights in RQ4 (`rq4.csv`) are set from target test-set accuracy; `robustness.py`
  reports held-out weights, which `SUMMARY.md` uses.
- RQ4's "best single proxy" in `share_below_best_single` is the smallest d on the test half itself,
  an oracle; with 15 proxies weighting beats it in only 16-37% of splits. Against the proxy picked on
  the other half (`best_single_heldout`, added 2026-12-29 after the Part 2 results), weighting wins in
  88, 66, 46 and 85% of splits (kin, lin, yor, zul) and in 84-100% with the 4 pilot proxies.
- The pilot's Estonian Belebele results used different items: `est_Latn` is stored in a different
  row order, and the pilot picked rows by position after a shuffle (12 of 50 gold letters matched
  English; `docs/pilot-baseline-2026-12-07.md`). This folder matches items by key instead.

## 9. Tested and not tested

Tested: Windows 11, CUDA (RTX 5060, 8 GB), torch 2.11.0, Qwen2.5-3B-Instruct, 20 items per cell,
and `--check_data` at full size. The 300 rows match the previous pipeline (commit 7bc0df2) exactly.
Full runs (all 1207 items per language) are done for Qwen2.5-3B-Instruct, gemma-2-2b-it and
Llama-3.2-3B-Instruct: 18105 rows in `output/pilot_all_items.csv`. The intermediate report states these
ran on a Mac mini M4 (MPS). `analyze.py` reproduces the committed `analysis/` tables exactly.

Full run (2026-12-28): Rocket, one NVIDIA A100 80 GB per task, torch 2.16.0+cu132, transformers 5.27.0,
bfloat16; 5 models x 8 languages x 1207 items = 48280 rows, 0.14 to 0.76 s per item. `robustness.py`
on `output/all_items.csv` reproduces `analysis/kin/` exactly.
Part 2 (2026-12-29): Rocket, one NVIDIA H200 141 GB per task, same software; 6 models x 19 languages
x 1207 items = 137598 rows (`GPU=h200-141g` in `rocket/submit.sh`).
Not tested: CPU, `--dtype float32`.
