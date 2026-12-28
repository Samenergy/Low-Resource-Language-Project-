"""Progress of a run: which model x task x language cells are saved, incomplete or missing, and warnings.

Reads only the saved cell files (no model, no dataset download), so it runs on a login node while jobs run:
  python experiment/status.py                                   # models.txt x languages.txt, output/
  python experiment/status.py --output_dir experiment/output_test --expect_items 20
Exit code 1 if a cell is missing or incomplete.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FULL_ITEMS = {"mc": 900, "topic": 204, "piqa": 103}  # items per language in a full run (README section 6)
MASS_COLUMNS = ["mass_answer", "mass_ptrue", "mass_ptrue_tf", "mass_ptrue_01"]
MIN_MEAN_MASS = 0.90  # as in run.py


def read_list(path):
    """Non-empty lines of a file, without # comments."""
    return [line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.split("#")[0].strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output_dir", type=Path, default=HERE / "output")
    p.add_argument("--models_file", type=Path, default=HERE / "rocket" / "models.txt")
    p.add_argument("--languages_file", type=Path, default=HERE / "rocket" / "languages.txt")
    p.add_argument("--expect_items", type=int, default=None,
                   help="Items per cell for a --num_samples run (default: the full sizes 900/204/103).")
    p.add_argument("--not_available", nargs="*", default=[],
                   help="task/language pairs that do not exist (from prefetch.py), e.g. piqa/lin.")
    args = p.parse_args()

    models, languages = read_list(args.models_file), read_list(args.languages_file)
    rows = []
    for model in models:
        for task, full in FULL_ITEMS.items():
            for lang in languages:
                expected = min(args.expect_items, full) if args.expect_items else full
                path = args.output_dir / "cells" / f"{re.sub(r'[^A-Za-z0-9]+', '_', model)}_{task}_{lang}.csv"
                row = {"model": model.split("/")[-1], "task": task, "language": lang, "expected": expected}
                if f"{task}/{lang}" in args.not_available:
                    rows.append(row | {"status": "not available"})
                    continue
                if not path.exists():
                    rows.append(row | {"status": "missing"})
                    continue
                df = pd.read_csv(path)
                low = [c for c in MASS_COLUMNS if c in df and df[c].mean() < MIN_MEAN_MASS]
                rows.append(row | {"status": "done" if len(df) == expected else f"incomplete ({len(df)} rows)",
                                   "accuracy": round(df["correct"].mean(), 3),
                                   "chance": round(1 / df["n_options"].iloc[0], 3),
                                   "verbal_parsed": round(df["conf_verbal"].notna().mean(), 2),
                                   "low_mass": " ".join(low)})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 2000)
    problems = table[~table["status"].isin(["done", "not available"])]
    warnings = table[table.get("low_mass", pd.Series("", index=table.index)).fillna("").astype(bool)]
    print(table["status"].str.replace(r" \(.*", "", regex=True).value_counts().to_string(), "\n")
    if len(problems):
        print("Missing or incomplete:\n", problems[["model", "task", "language", "status"]].to_string(index=False), "\n")
    if len(warnings):
        print(f"Mean answer-token mass below {MIN_MEAN_MASS} (scores from that prompt not trustworthy):\n",
              warnings[["model", "task", "language", "low_mass"]].to_string(index=False), "\n")
    done = table[table["status"] == "done"]
    if len(done):
        print("Accuracy per model and language (mean over tasks):\n",
              done.pivot_table(index="model", columns="language", values="accuracy").round(2).to_string())
    print(f"\n{len(done)} of {len(table)} cells done")
    sys.exit(1 if len(problems) else 0)


if __name__ == "__main__":
    main()
