# Confidence across languages: experiment

## 1. What this measures

A chat model answers multiple-choice items from Belebele (mc), SIB-200 (topic) and Global PIQA
(piqa) in English, Estonian, North Azerbaijani, Swahili and Kinyarwanda. For its answer we record
five confidence scores: the answer-letter probability, three P(True) variants and a verbalized
0 to 100 number. The analysis (outside this folder) asks whether each score separates right from
wrong answers (error AUROC), and whether that holds in the lower-resourced languages.

## 2. Files

- `data.py`: loads the items of a task in a language, aligned across languages by key; `check_data`.
- `scoring.py`: loads the model, the five prompt templates, next-token probabilities, `score_item`.
- `run.py`: command line; scores each model/task/language cell, saves it, rebuilds `all_items.csv`.
- `requirements.txt`: Python packages (torch is installed separately).
- `output/all_items.csv`: one row per scored item (committed). `output/cells/`: one file per cell (not committed).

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
6. VERBAL is answered greedily (at most 8 new tokens); `conf_verbal` is the first whole number from
   0 to 100 divided by 100, empty if none (a number inside a decimal like 0.85 does not count).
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

## 7. Adding a model

Pass its Hugging Face id to `--models`; it needs a chat template. If an answer choice is not one
token for its tokenizer, the run stops at start naming the choice. A load error stops the run.
In its 20-item test, check that the mass values are close to 1 for every prompt.

## 8. Known issues

- The A/B P(True) version follows the proposed letter. On 200 test items with Qwen2.5-3B, mean
  P(True) was 0.79 when the proposed letter was A and 0.10 otherwise; 0.19 vs 0.24 for True/False;
  0.40 vs 0.41 for 1/0 (`results_local/ptrue_check.csv` at commit 7bc0df2, earlier item text).
- Verbalized answers bunch at a few values: 158 of 200 were "5", "100" or "0"
  (`results_local/all_items.csv` at commit 14f35a3, earlier item text). In the current 20-item test,
  "100", "60" and "0" make up 260 of 300 (`output/all_items.csv`).
- Small models are near chance in some languages: in the pilot, OLMo-2 1B, Llama-3.2 1B and
  SmolLM2 1.7B scored 0.12 to 0.16 on topic in every language, chance 0.14
  (`results/summary_metrics.csv`). Qwen2.5-3B in the 20-item test: piqa 0.20 to 0.30 in est, azj,
  swa and kin, chance 0.25; mc kin 0.10 (`output/all_items.csv`).
- The pilot's Estonian Belebele results used different items: `est_Latn` is stored in a different
  row order, and the pilot picked rows by position after a shuffle (12 of 50 gold letters matched
  English; `docs/pilot-baseline-2026-12-07.md`). This folder matches items by key instead.

## 9. Tested and not tested

Tested: Windows 11, CUDA (RTX 5060, 8 GB), torch 2.11.0, Qwen2.5-3B-Instruct, 20 items per cell,
and `--check_data` at full size. The 300 rows match the previous pipeline (commit 7bc0df2) exactly.
Not tested: macOS or MPS, CPU, `--dtype float32`, Gemma 2 2B, a third model, full-size runs.
