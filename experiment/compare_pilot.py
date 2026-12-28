"""Compare a new run with the committed pilot, item by item, for the cells both contain.

The 20-item test picks a subset of the pilot items (same keys), so pilot models in pilot languages can be
checked: same prediction? how far apart are the confidence scores? Qwen and Gemma prompts are unchanged
(differences = hardware and library versions); Llama's prompt date changed (differences include that).
  python experiment/compare_pilot.py --new experiment/output_test
"""

import argparse
import subprocess
import sys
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
    p.add_argument("--no_analysis", action="store_true", help="Skip rerunning analyze.py on the pilot cells.")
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
    if not args.no_analysis:
        analysis_check(both, new, args.new)


def analysis_check(both, new, new_dir):
    """Rerun analyze.py on the new items of the pilot models and languages; compare with the committed pilot."""
    pilot_cells = set(map(tuple, both[["model", "task", "language"]].drop_duplicates().to_numpy()))
    keep = [tuple(r) in pilot_cells for r in new[["model", "task", "language"]].to_numpy()]
    out = new_dir / "pilot_check"
    out.mkdir(parents=True, exist_ok=True)
    new[keep].to_csv(out / "all_items.csv", index=False)
    print(f"\nRerunning analyze.py on the new run's pilot cells ({sum(keep)} items) into {out / 'analysis'} ...")
    subprocess.run([sys.executable, str(HERE / "analyze.py"), "--input", str(out / "all_items.csv"),
                    "--outdir", str(out / "analysis")], check=True, stdout=subprocess.DEVNULL)
    old, nw = HERE / "analysis", out / "analysis"

    cols = ["language", "transfer", "direction", "ci_low", "ci_high"]
    t = pd.read_csv(old / "transfer.csv")[cols].merge(pd.read_csv(nw / "transfer.csv")[cols], on="language",
                                                       suffixes=("_pilot", "_rocket"))
    print("\nGap mismatch d per proxy (target kin), pilot vs Rocket:")
    print(t.round(3).to_string(index=False))
    for name, frame in [("pilot", t["transfer_pilot"]), ("rocket", t["transfer_rocket"])]:
        ranked = t.assign(d=frame).sort_values("d")
        order = [l for l in ranked["language"] if not l.endswith("_noise_floor")]
        print(f"  {name}: closest to farthest {' < '.join(order)}")

    c_old, c_new = pd.read_csv(old / "cells.csv"), pd.read_csv(nw / "cells.csv")
    key = ["model", "task", "language", "method"]
    c = c_old[key + ["accuracy", "auroc"]].merge(c_new[key + ["accuracy", "auroc"]], on=key, suffixes=("_p", "_r"))
    c = c[c["method"].isin(["conf_logprob", "conf_ptrue_01", "conf_verbal"])]
    c["d_auroc"] = (c["auroc_r"] - c["auroc_p"]).abs()
    c["d_acc"] = (c["accuracy_r"] - c["accuracy_p"]).abs()
    print("\nPer cell |Rocket - pilot| (mean and max over cells):")
    print(c.groupby("method")[["d_acc", "d_auroc"]].agg(["mean", "max"]).round(3).to_string())
    for f in ["rq4.csv"]:
        print(f"\n{f} pilot:\n{pd.read_csv(old / f).round(3).to_string(index=False)}")
        print(f"{f} Rocket:\n{pd.read_csv(nw / f).round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
