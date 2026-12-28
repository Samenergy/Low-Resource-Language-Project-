"""Compare a new run with the committed pilot, item by item, for the cells both contain.

The 20-item test picks a subset of the pilot items (same keys), so pilot models in pilot languages can be
checked: same prediction? how far apart are the confidence scores? Qwen and Gemma prompts are unchanged
(differences = hardware and library versions); Llama's prompt date changed (differences include that).
  python experiment/compare_pilot.py --new experiment/output_test
"""

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["model", "task", "language", "item_key"]
CONF = ["conf_logprob", "conf_ptrue", "conf_ptrue_tf", "conf_ptrue_01", "conf_verbal"]


def read(path):
    return pd.read_csv(path, dtype={"item_key": str, "verbal_raw": str}, keep_default_na=False, na_values=[""])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new", type=Path, required=True, help="Output folder of the new run (its cells/ are read).")
    default = HERE / "output" / "pilot_all_items.csv"  # saved by submit.sh before the full run
    p.add_argument("--pilot", type=Path, default=default if default.exists() else HERE / "output" / "all_items.csv")
    args = p.parse_args()
    new = pd.concat([read(f) for f in sorted((args.new / "cells").glob("*.csv"))])
    both = read(args.pilot).merge(new, on=KEY, suffixes=("_pilot", "_new"))
    if both.empty:
        raise SystemExit("No items in common with the pilot (only pilot models in pilot languages can match).")
    rows = []
    for (model, task, lang), g in both.groupby(["model", "task", "language"]):
        row = {"model": model.split("/")[-1], "task": task, "language": lang, "items": len(g),
               "same_pred": (g["pred_pilot"] == g["pred_new"]).mean(),
               "same_verbal": (g["verbal_raw_pilot"].fillna("") == g["verbal_raw_new"].fillna("")).mean()}
        for c in CONF:
            row[f"maxdiff_{c[len('conf_'):]}"] = (g[f"{c}_pilot"] - g[f"{c}_new"]).abs().max()
        rows.append(row)
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(table.round(3).to_string(index=False))
    print("\nPer model (mean over its cells):")
    print(table.groupby("model")[["same_pred", "same_verbal"] + [c for c in table if c.startswith("maxdiff")]]
          .mean().round(3).to_string())
    print(f"\n{len(both)} items compared in {len(table)} cells. same_pred 1.0 and small maxdiff = the run reproduces "
          f"the pilot; Llama's prompt date differs from the pilot's, so it may differ more.")


if __name__ == "__main__":
    main()
