"""Score every item for each model, task and language; save each cell and rebuild all_items.csv."""

import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from data import LANGUAGES, TASKS, check_data, load_items, select_keys
from scoring import check_tokens, load_model, score_item

COLUMNS = ["model", "task", "language", "item_key", "n_options", "gold", "pred", "correct",
           "conf_logprob", "conf_ptrue", "conf_ptrue_tf", "conf_ptrue_01", "conf_verbal",
           "verbal_raw", "option_probs", "mass_answer", "mass_ptrue", "mass_ptrue_tf", "mass_ptrue_01"]

CONF_COLUMNS = [c for c in COLUMNS if c.startswith("conf_")]

# mass column -> prompt it belongs to
MASS_PROMPTS = {"mass_answer": "ANSWER", "mass_ptrue": "PTRUE_AB", "mass_ptrue_tf": "PTRUE_TF", "mass_ptrue_01": "PTRUE_01"}

MIN_MEAN_MASS = 0.90


def parse_args():
    """Command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", help="Hugging Face chat model ids.")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--languages", nargs="+", default=LANGUAGES, choices=LANGUAGES)
    p.add_argument("--num_samples", default="all", help='Items per task: an integer or "all".')
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--output_dir", type=Path, default=Path(__file__).parent / "output")
    p.add_argument("--overwrite", action="store_true", help="Rescore cells that are already saved.")
    p.add_argument("--check_data", action="store_true", help="Check item alignment without a model, then exit.")
    return p.parse_args()


def cell_is_done(path, keys):
    """True if the saved cell has all current columns and exactly the expected item keys, in order."""
    if not path.exists():
        return False
    saved = pd.read_csv(path, dtype={"item_key": str})
    return list(saved.columns) == COLUMNS and saved["item_key"].tolist() == keys


def score_cell(tokenizer, model, model_id, task, lang, items):
    """One row per item for one cell, and the seconds per item."""
    start = time.perf_counter()
    rows = []
    for i, item in enumerate(items, 1):
        scores = score_item(tokenizer, model, item)
        rows.append({"model": model_id, "task": task, "language": lang, "item_key": item["item_key"],
                     "n_options": len(item["letters"]), "gold": item["gold"],
                     "correct": int(scores["pred"] == item["gold"]), **scores})
        print(f"  {i}/{len(items)}", end="\r", flush=True)
    return pd.DataFrame(rows)[COLUMNS], (time.perf_counter() - start) / len(items)


def summary_line(df, seconds_per_item):
    """n, accuracy, chance, predicted letter counts, mean scores, mean masses, verbal parse rate, speed."""
    n_options = int(df["n_options"].iloc[0])
    counts = Counter(df["pred"])
    letters = " ".join(f"{letter}={counts[letter]}" for letter in "ABCDEFG"[:n_options])
    means = " ".join(f"{c[len('conf_'):]}={df[c].mean():.3f}" for c in CONF_COLUMNS)
    masses = " ".join(f"{c[len('mass_'):]}={df[c].mean():.3f}" for c in MASS_PROMPTS)
    return (f"n={len(df)} acc={df['correct'].mean():.3f} chance={1 / n_options:.3f} pred {letters} | "
            f"mean {means} | mass {masses} | verbal parsed {df['conf_verbal'].notna().mean():.2f} | "
            f"{seconds_per_item:.3f} s/item")


def mass_warnings(df, label):
    """A warning for every prompt whose mean choice-token mass is below MIN_MEAN_MASS."""
    return [f"WARNING {label} prompt {prompt}: on average only {df[c].mean():.3f} of the next-token "
            f"probability is on the answer tokens (threshold {MIN_MEAN_MASS}); the rest goes to other tokens, "
            f"so the scores from this prompt are not trustworthy for this cell."
            for c, prompt in MASS_PROMPTS.items() if df[c].mean() < MIN_MEAN_MASS]


def rebuild_all_items(output_dir):
    """Concatenate every saved cell into all_items.csv (columns missing from older cells stay empty)."""
    cells = [pd.read_csv(path, dtype={"item_key": str, "verbal_raw": str}, keep_default_na=False, na_values=[""])
             for path in sorted((output_dir / "cells").glob("*.csv"))]
    pd.concat(cells).reindex(columns=COLUMNS).to_csv(output_dir / "all_items.csv", index=False)


def main():
    """Run the check or the scoring loop."""
    args = parse_args()
    num_samples = None if args.num_samples == "all" else int(args.num_samples)
    if args.check_data:
        sys.exit(0 if check_data(args.tasks, args.languages, num_samples) else 1)
    if not args.models:
        sys.exit("--models is required unless --check_data is given.")

    (args.output_dir / "cells").mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        tokenizer = model = None
        for task in args.tasks:
            keys = select_keys(task, num_samples)
            for lang in args.languages:
                label = f"[{model_id} | {task} | {lang}]"
                path = args.output_dir / "cells" / f"{re.sub(r'[^A-Za-z0-9]+', '_', model_id)}_{task}_{lang}.csv"
                if not args.overwrite and cell_is_done(path, keys):
                    print(label, "skipped, already saved")
                    continue
                if model is None:
                    tokenizer, model = load_model(model_id, args.dtype)
                    check_tokens(tokenizer, model_id)
                df, seconds_per_item = score_cell(tokenizer, model, model_id, task, lang, load_items(task, lang, keys))
                df.to_csv(path, index=False)
                rebuild_all_items(args.output_dir)
                print(label, summary_line(df, seconds_per_item))
                for warning in mass_warnings(df, label):
                    print(warning)


if __name__ == "__main__":
    main()
