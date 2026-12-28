"""Analyse all_items.csv: per-cell confidence metrics, transfer from source languages to Kinyarwanda, figures."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import (accuracy_weight, direction, ece, error_auroc, gaps, percentile, review_budget,
                     share_green, share_smaller, transfer_value, weighted_mean)
from plots import plot_fig1, plot_fig2, plot_fig3

# Defaults are the pilot; --target and --sources change them (set_languages). The lists are changed
# in place so modules that imported them (robustness.py) see the same values.
SOURCES = ["eng", "est", "azj", "swa"]
TARGET = "kin"
LANGUAGES = SOURCES + [TARGET]


def set_languages(target, sources):
    """Use another target and other source languages for every function in this module."""
    global TARGET
    if target in sources:
        raise SystemExit(f"--target {target} is also in --sources.")
    TARGET = target
    SOURCES[:] = list(sources)
    LANGUAGES[:] = SOURCES + [TARGET]
CELL = ["model", "task", "language"]


# Command-line arguments.
def parse_args():
    here = Path(__file__).parent
    p = argparse.ArgumentParser(description=__doc__)
    # Default: the pilot (Mac run), which the top-level analysis/ folder holds. The full Rocket run is
    # output/all_items.csv, analysed per target into analysis/<target>/ by analyze_all.py.
    p.add_argument("--input", type=Path, default=here / "output" / "pilot_all_items.csv")
    p.add_argument("--outdir", type=Path, default=here / "analysis")
    p.add_argument("--ptrue", default="conf_ptrue_01", help="P(True) column used as a main method.")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--target", default=TARGET, help="Target language (short code from data.py).")
    p.add_argument("--sources", nargs="+", default=list(SOURCES), help="Source (proxy) languages.")
    return p.parse_args()


# Read the item file, turn index answers into letters and put every confidence column on a 0 to 1 scale.
def load_data(path):
    df = pd.read_csv(path, dtype={"item_key": str, "verbal_raw": str, "pred": str, "gold": str},
                     keep_default_na=False, na_values=[""])
    df["pred"] = [chr(ord("A") + int(p)) if isinstance(p, str) and p.isdigit() else p for p in df["pred"]]
    for c in conf_columns(df):
        print(f"{c}: min {df[c].min():.4f}, max {df[c].max():.4f}")
    if df["conf_verbal"].max() > 1:
        df["conf_verbal"] = df["conf_verbal"] / 100
        print(f"conf_verbal was on a 0 to 100 scale: divided by 100, now max {df['conf_verbal'].max():.4f}")
    return df


# Keep only the target and source languages; stop if one of them has no rows or a cell is missing.
def select_languages(df):
    missing = [lang for lang in LANGUAGES if lang not in set(df["language"])]
    if missing:
        raise SystemExit(f"No rows for {missing} in the input.")
    df = df[df["language"].isin(LANGUAGES)].copy()
    counts = df.groupby(["model", "task"])["language"].nunique()
    incomplete = counts[counts < len(LANGUAGES)]
    if len(incomplete):
        print("WARNING: model/task pairs not scored in every language (the language means then mix "
              "different tasks):", "; ".join(f"{m} {t}" for m, t in incomplete.index))
    print(f"target {TARGET}, sources {' '.join(SOURCES)}")
    return df


# All confidence columns in the file.
def conf_columns(df):
    return [c for c in df.columns if c.startswith("conf_")]


# Method name without the conf_ prefix, for column names.
def short(method):
    return method.removeprefix("conf_")


# Error AUROC of each method in one cell, using only the rows that have a score for that method.
def cell_aurocs(g, methods):
    out = {}
    for m in methods:
        scored = g[g[m].notna()]
        out[m] = error_auroc(scored["correct"], scored[m])
    return out


# One row per cell and method: accuracy, chance, at or below chance, AUROC, ECE and review-budget scores.
def cell_table(df, methods):
    rows = []
    for (model, task, lang), g in df.groupby(CELL):
        n = len(g)
        acc = g["correct"].mean()
        chance = 1 / g["n_options"].iloc[0]
        half = 1.96 * math.sqrt(acc * (1 - acc) / n)
        for m in methods:
            scored = g[g[m].notna()]
            precision, recall = review_budget(scored["correct"], scored[m])
            rows.append({"model": model, "task": task, "language": lang, "method": m, "n": n,
                         "accuracy": acc, "chance": chance, "near_chance": acc - half <= chance,
                         "auroc": error_auroc(scored["correct"], scored[m]), "ece": ece(scored["correct"], scored[m]),
                         "err_precision_20": precision, "err_recall_20": recall, "share_scored": len(scored) / n})
    return pd.DataFrame(rows)


# Macro-average AUROC and accuracy per language and method, plus the number of cells with NaN AUROC.
def language_table(cells):
    out = cells.groupby(["language", "method"]).agg(
        auroc=("auroc", "mean"), accuracy=("accuracy", "mean"), nan_cells=("auroc", lambda s: s.isna().sum()))
    out = out.reset_index()
    out["order"] = out["language"].map(LANGUAGES.index)
    return out.sort_values(["order", "method"]).drop(columns="order").reset_index(drop=True)


# Bootstrap: resample items within each task (same keys for every language and model), recompute transfer and direction.
def bootstrap(df, methods, pairs, kin_gaps, n_boot):
    rng = np.random.default_rng(42)
    keys = {task: g["item_key"].unique() for task, g in df.groupby("task")}
    cells = {k: g.set_index("item_key")[["correct"] + methods] for k, g in df.groupby(CELL)}
    values = {lang: [] for lang in SOURCES}
    directions = {lang: [] for lang in SOURCES}
    floor = []
    for i in range(n_boot):
        drawn = {task: rng.choice(k, size=len(k), replace=True) for task, k in keys.items()}
        rows = []
        for (model, task, lang), cell in cells.items():
            part = cell.reindex(drawn[task]).dropna(subset=["correct"])
            rows.append({"language": lang} | cell_aurocs(part, methods))
        table = pd.DataFrame(rows).groupby("language")[methods].mean()
        boot_kin = gaps(table.loc[TARGET], pairs)
        for lang in SOURCES:
            values[lang].append(transfer_value(gaps(table.loc[lang], pairs), boot_kin))
            directions[lang].append(direction(gaps(table.loc[lang], pairs), boot_kin))
        floor.append(transfer_value(kin_gaps, boot_kin))
        if (i + 1) % 100 == 0:
            print(f"bootstrap {i + 1}/{n_boot}")
    return values, floor, directions


# Share of resamples where each source has the strictly smallest transfer value (ties count for no source).
def share_closest(boot_values):
    v = np.array([boot_values[lang] for lang in SOURCES], dtype=float)
    v = v[:, ~np.isnan(v).any(axis=0)]
    if v.shape[1] == 0:
        return {lang: np.nan for lang in SOURCES}
    smallest = v.min(axis=0)
    unique = (v == smallest).sum(axis=0) == 1
    return {lang: np.mean((v[i] == smallest) & unique) for i, lang in enumerate(SOURCES)}


# Transfer table: gaps, transfer value, direction, bootstrap interval and shares, noise floor.
def transfer_table(auroc, pairs, boot_values, floor, boot_directions):
    kin_gaps = gaps(auroc.loc[TARGET], pairs)
    names = [f"{short(a)}_minus_{short(b)}" for a, b in pairs]
    closest = share_closest(boot_values)
    rows = []
    for lang in SOURCES:
        src_gaps = gaps(auroc.loc[lang], pairs)
        row = {"language": lang}
        row |= {f"source_{n}": v for n, v in zip(names, src_gaps)}
        row |= {f"{TARGET}_{n}": v for n, v in zip(names, kin_gaps)}
        row |= {"transfer": transfer_value(src_gaps, kin_gaps), "direction": direction(src_gaps, kin_gaps),
                "ci_low": percentile(boot_values[lang], 2.5), "ci_high": percentile(boot_values[lang], 97.5),
                "boot_valid": int(np.sum(~np.isnan(boot_values[lang]))),
                "p_green": share_green(boot_directions[lang]),
                "p_closer_than_eng": np.nan if lang == "eng" else share_smaller(boot_values[lang], boot_values["eng"]),
                "p_closest": closest[lang]}
        rows.append(row)
    row = {"language": f"{TARGET}_noise_floor"} | {f"{TARGET}_{n}": v for n, v in zip(names, kin_gaps)}
    row |= {"transfer": percentile(floor, 50), "direction": "", "ci_low": np.nan,
            "ci_high": percentile(floor, 95), "boot_valid": int(np.sum(~np.isnan(floor)))}
    rows.append(row)
    return pd.DataFrame(rows)


# RQ3 table: accuracy and AUROC per language (over models and tasks) and per source-model pair (over tasks).
def rq3_table(cells, methods, pairs):
    wide = cells.pivot(index=CELL, columns="method", values="auroc")[methods]
    wide["accuracy"] = cells.groupby(CELL)["accuracy"].first()
    wide = wide.reset_index()
    langs = wide.groupby("language")[["accuracy"] + methods].mean().reindex(LANGUAGES).reset_index()
    langs.insert(0, "panel", "language")
    langs.insert(2, "model", "all")
    pairs_df = wide[wide["language"].isin(SOURCES)].groupby(["language", "model"])[["accuracy"] + methods].mean()
    pairs_df = pairs_df.reset_index()
    pairs_df.insert(0, "panel", "pair")
    out = pd.concat([langs, pairs_df], ignore_index=True)
    kin_gaps = gaps(langs.set_index("language").loc[TARGET], pairs)
    kin_acc = langs.set_index("language").loc[TARGET, "accuracy"]
    out["direction"] = [direction(gaps(r, pairs), kin_gaps) for _, r in out.iterrows()]
    out["acc_gap"] = (out["accuracy"] - kin_acc).abs()
    out["transfer"] = [transfer_value(gaps(r, pairs), kin_gaps) for _, r in out.iterrows()]
    is_kin = (out["panel"] == "language") & (out["language"] == TARGET)
    out.loc[is_kin, "direction"] = "target"
    out.loc[is_kin, ["acc_gap", "transfer"]] = np.nan
    return out


# Report table: one row per language with accuracy, AUROC of the main methods, transfer and direction.
def main_table(by_lang, transfer, methods, names):
    auroc = by_lang.pivot(index="language", columns="method", values="auroc").reindex(LANGUAGES)
    acc = by_lang[by_lang["method"] == methods[0]].set_index("language")["accuracy"].reindex(LANGUAGES)
    out = pd.DataFrame({"language": LANGUAGES, "accuracy": acc.values})
    for m in methods:
        out[names[m]] = auroc[m].values
    src = transfer.set_index("language").reindex(LANGUAGES)
    out["transfer"] = src["transfer"].values
    out["direction"] = src["direction"].fillna("").values
    return out.round(2)


# RQ4: three source proxies (uniform, weighted languages, weighted pairs) against kin, plus the weights used.
def rq4_tables(auroc, lang_acc, rq3, methods, pairs):
    acc_kin = lang_acc[TARGET]
    pair_rows = rq3[rq3["panel"] == "pair"]
    w_lang = np.array([accuracy_weight(lang_acc[lang], acc_kin) for lang in SOURCES])
    w_pair = np.array([accuracy_weight(a, acc_kin) for a in pair_rows["accuracy"]])
    proxies = {
        "uniform": {m: auroc.loc[SOURCES, m].mean() for m in methods},
        "weighted_languages": {m: weighted_mean(auroc.loc[SOURCES, m], w_lang) for m in methods},
        "weighted_pairs": {m: weighted_mean(pair_rows[m], w_pair) for m in methods},
    }
    kin_gaps = gaps(auroc.loc[TARGET], pairs)
    rows = []
    for name, values in proxies.items():
        g = gaps(values, pairs)
        rows.append({"proxy": name} | values | {"transfer": transfer_value(g, kin_gaps), "direction": direction(g, kin_gaps)})
    rows.append({"proxy": TARGET} | {m: auroc.loc[TARGET, m] for m in methods} | {"transfer": np.nan, "direction": ""})
    weights = pd.concat([
        pd.DataFrame({"proxy": "weighted_languages", "language": SOURCES, "model": "all",
                      "accuracy": [lang_acc[lang] for lang in SOURCES], "weight": w_lang / w_lang.sum()}),
        pd.DataFrame({"proxy": "weighted_pairs", "language": pair_rows["language"].values,
                      "model": pair_rows["model"].values, "accuracy": pair_rows["accuracy"].values,
                      "weight": w_pair / w_pair.sum()}),
    ], ignore_index=True)
    return pd.DataFrame(rows), weights


# Sanity checks: P(True) per proposed letter, items with low answer mass, most frequent verbal answers.
def checks_table(df):
    rows = []
    ptrue_cols = [c for c in df.columns if c.startswith("conf_ptrue")]
    for model, g in df.groupby("model"):
        for c in ptrue_cols:
            for letter, h in g.groupby("pred"):
                rows.append(("ptrue_by_letter", model, f"{c} {letter} mean", h[c].mean()))
                rows.append(("ptrue_by_letter", model, f"{c} {letter} n", h[c].notna().sum()))
        for lang, h in g.groupby("language"):
            rows.append(("low_answer_mass", model, lang, (h["mass_answer"] < 0.5).mean()))
        for raw, count in g["verbal_raw"].fillna("(empty)").value_counts().head(5).items():
            rows.append(("verbal_top5", model, raw, count))
    return pd.DataFrame(rows, columns=["check", "model", "group", "value"])


# One row per language: cells, cells near chance, mean and minimum share of items with a verbal score.
def diagnostics_table(cells):
    verbal = cells[cells["method"] == "conf_verbal"]
    out = verbal.groupby("language").agg(cells=("near_chance", "size"), near_chance=("near_chance", "sum"),
                                         verbal_scored_mean=("share_scored", "mean"),
                                         verbal_scored_min=("share_scored", "min"))
    return out.reindex(LANGUAGES).reset_index()


# Run every step and write all outputs.
def main():
    args = parse_args()
    set_languages(args.target, args.sources)
    start = time.time()
    args.outdir.mkdir(parents=True, exist_ok=True)
    df = select_languages(load_data(args.input))
    print("models:", ", ".join(df["model"].unique()))
    methods = ["conf_logprob", args.ptrue, "conf_verbal"]
    names = {"conf_logprob": "Log-probability", args.ptrue: "P(True)", "conf_verbal": "Verbalized"}
    pairs = [(methods[0], methods[1]), (methods[0], methods[2]), (methods[1], methods[2])]
    written = []

    # Write a table to outdir and remember its name.
    def save(table, name):
        table.to_csv(args.outdir / name, index=False)
        written.append(name)

    cells = cell_table(df, conf_columns(df))
    save(cells, "cells.csv")
    by_lang = language_table(cells)
    save(by_lang, "by_language.csv")
    auroc = by_lang.pivot(index="language", columns="method", values="auroc").reindex(LANGUAGES)
    lang_acc = by_lang[by_lang["method"] == methods[0]].set_index("language")["accuracy"]

    kin_gaps = gaps(auroc.loc[TARGET], pairs)
    boot_values, floor, boot_directions = bootstrap(df, methods, pairs, kin_gaps, args.n_boot)
    transfer = transfer_table(auroc, pairs, boot_values, floor, boot_directions)
    save(transfer, "transfer.csv")
    plot_fig1(auroc, methods, names, transfer, LANGUAGES, TARGET, args.outdir / "fig1_rq1_rq2.png")
    written += ["fig1_rq1_rq2.png", "fig1_rq1_rq2.pdf"]

    rq3 = rq3_table(cells, methods, pairs)
    save(rq3, "rq3.csv")
    plot_fig2(rq3, methods, names, transfer, TARGET, args.outdir / "fig2_rq3.png")
    written += ["fig2_rq3.png", "fig2_rq3.pdf"]

    rq4, weights = rq4_tables(auroc, lang_acc, rq3, methods, pairs)
    save(rq4, "rq4.csv")
    save(weights, "rq4_weights.csv")
    plot_fig3(rq4, methods, names, args.outdir / "fig3_rq4.png")
    written += ["fig3_rq4.png", "fig3_rq4.pdf"]

    save(checks_table(df), "checks.csv")

    table = main_table(by_lang, transfer, methods, names)
    save(table, "table_main.csv")
    (args.outdir / "table_main.tex").write_text(
        table.to_latex(index=False, float_format="%.2f", na_rep=""), encoding="utf-8")
    written.append("table_main.tex")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\nBy language:\n", by_lang.to_string(index=False))
    print("\nTransfer:\n", transfer.to_string(index=False))
    rq3_pairs = rq3[rq3["panel"] == "pair"].sort_values("acc_gap")
    print("\nRQ3 pairs by accuracy gap to kin:\n",
          rq3_pairs[["language", "model", "accuracy", "acc_gap", "transfer", "direction"]].to_string(index=False))
    main_cells = cells[cells["method"].isin(methods)]
    print(f"\nCells with NaN AUROC: {cells['auroc'].isna().sum()} of {len(cells)} "
          f"(main methods: {main_cells['auroc'].isna().sum()} of {len(main_cells)})")
    print("\nCells per language (near chance = at or below chance; share_scored of conf_verbal):\n",
          diagnostics_table(cells).to_string(index=False))
    nan_cells = main_cells[main_cells["auroc"].isna()]
    if len(nan_cells):
        print("WARNING: main-method cells with NaN AUROC:",
              "; ".join(f"{r.model} {r.task} {r.language} {r.method}" for r in nan_cells.itertuples()))
    print(f"Files written to {args.outdir}:", ", ".join(written))
    print(f"Done in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
