"""Robustness checks for the pilot findings, using only all_items.csv (no model runs).

1. Held-out weights: set the RQ4 accuracy weights on one half of the items, measure gap mismatch on the other.
2. Leave one model out: recompute every result with each model dropped.
3. Model and item bootstrap: resample models as well as items, so intervals include model variation.
4. Subsets: drop near-chance cells, drop piqa, each task alone; each with its own kin noise floor.
5. RQ3: rank correlation of accuracy gap with gap mismatch, with a permutation p-value, overall and per model.

Gap mismatch d is computed exactly as in analyze.py; the full-data numbers are checked against
analysis/transfer.csv and analysis/rq4.csv at the start.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import analyze
from analyze import CELL, SOURCES, TARGET, load_data, select_languages, set_languages
from metrics import accuracy_weight, direction, gaps, percentile, transfer_value, weighted_mean

METHODS = ["conf_logprob", "conf_ptrue_01", "conf_verbal"]
# prompt mass that belongs to each main method (verbal is generated text, so it has none)
MASS_OF_METHOD = {"conf_logprob": "mass_answer", "conf_ptrue_01": "mass_ptrue_01"}
MIN_MEAN_MASS = 0.90  # as in run.py
PAIRS = [(METHODS[0], METHODS[1]), (METHODS[0], METHODS[2]), (METHODS[1], METHODS[2])]
PROXIES = SOURCES + ["uniform", "weighted_languages", "weighted_pairs"]


def parse_args():
    here = Path(__file__).parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Default: the pilot (Mac run), which the top-level analysis/ folder holds. The full Rocket run is
    # output/all_items.csv, analysed per target into analysis/<target>/ by analyze_all.py.
    p.add_argument("--input", type=Path, default=here / "output" / "pilot_all_items.csv")
    p.add_argument("--analysis", type=Path, default=here / "analysis", help="Committed analyze.py outputs.")
    p.add_argument("--outdir", type=Path, default=here / "analysis" / "robustness")
    p.add_argument("--n_splits", type=int, default=200, help="Random half splits for held-out weights.")
    p.add_argument("--n_boot", type=int, default=1000, help="Resamples for the model and item bootstrap.")
    p.add_argument("--n_floor", type=int, default=500, help="Resamples for the noise floor of each subset.")
    p.add_argument("--n_perm", type=int, default=10000, help="Permutations for the RQ3 p-value.")
    p.add_argument("--target", default=TARGET, help="Target language (as given to analyze.py).")
    p.add_argument("--sources", nargs="+", default=list(SOURCES), help="Source languages (as given to analyze.py).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Cells as numpy arrays, so resampling is fast
# ---------------------------------------------------------------------------

def auroc(correct, conf):
    """P(conf of a right answer > conf of a wrong one), ties count half; equals metrics.error_auroc."""
    n1 = correct.sum()
    n0 = len(correct) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(conf)
    return (ranks[correct == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def build_cells(df):
    """{(model, task, language): dict of arrays aligned to the task's item order}, and the item order per task."""
    order = {task: np.array(sorted(g["item_key"].unique())) for task, g in df.groupby("task")}
    cells = {}
    for key, g in df.groupby(CELL):
        g = g.set_index("item_key").reindex(order[key[1]])
        if g["correct"].isna().any():
            raise ValueError(f"cell {key} is missing items")
        cells[key] = {"correct": g["correct"].to_numpy(int),
                      **{m: g[m].to_numpy(float) for m in METHODS},
                      "n_options": int(g["n_options"].iloc[0]),
                      "mass": {c: g[c].mean() for c in MASS_OF_METHOD.values() if c in g}}
    return cells, order


def cell_stats(cells, idx=None, keep=None):
    """One row per cell: accuracy and AUROC of each method on the items `idx[task]` (all items if None)."""
    rows = []
    for (model, task, lang), c in cells.items():
        if keep is not None and not keep(model, task, lang):
            continue
        sel = slice(None) if idx is None else idx[task]
        correct = c["correct"][sel]
        row = {"model": model, "task": task, "language": lang, "accuracy": correct.mean()}
        for m in METHODS:
            conf = c[m][sel]
            ok = ~np.isnan(conf)
            row[m] = auroc(correct[ok], conf[ok])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Gap mismatch of every proxy, as in analyze.py
# ---------------------------------------------------------------------------

def evaluate(stats, weight_stats=None, model_counts=None):
    """Gap mismatch d and direction for each single source and the three averaged proxies.

    stats: cell_stats rows used for AUROC. weight_stats: cell_stats rows whose accuracies set the RQ4
    weights (defaults to stats, as in analyze.py). model_counts: {model: times drawn} for a model
    bootstrap; a model drawn twice counts twice in every average.
    """
    weight_stats = stats if weight_stats is None else weight_stats

    def weights_of(frame):
        if model_counts is None:
            return np.ones(len(frame))
        return frame["model"].map(model_counts).fillna(0).to_numpy(float)

    def wmean(frame, cols, by):
        w = weights_of(frame)
        f = frame.assign(_w=w)
        f = f[f["_w"] > 0]
        out = {}
        for key, g in f.groupby(by):
            out[key] = {c: weighted_mean(g[c], g["_w"]) for c in cols}
        return pd.DataFrame(out).T

    cols = ["accuracy"] + METHODS
    lang = wmean(stats, cols, "language")
    lang_w = wmean(weight_stats, ["accuracy"], "language")
    # A language-model pair averages over tasks; its weight in a model bootstrap is the model's count.
    pair = stats.groupby(["language", "model"])[cols].mean()
    pair_w = weight_stats.groupby(["language", "model"])["accuracy"].mean()
    pair = pair[pair.index.get_level_values("language").isin(SOURCES)]
    pair_count = np.ones(len(pair)) if model_counts is None else \
        np.array([model_counts.get(m, 0) for m in pair.index.get_level_values("model")], float)

    kin_gaps = gaps(lang.loc[TARGET], PAIRS)
    acc_kin = lang_w.loc[TARGET, "accuracy"]
    values = {s: lang.loc[s, METHODS] for s in SOURCES}
    values["uniform"] = lang.loc[SOURCES, METHODS].mean()
    w_lang = np.array([accuracy_weight(lang_w.loc[s, "accuracy"], acc_kin) for s in SOURCES])
    values["weighted_languages"] = pd.Series({m: weighted_mean(lang.loc[SOURCES, m], w_lang) for m in METHODS})
    w_pair = np.array([accuracy_weight(pair_w.loc[k], acc_kin) for k in pair.index]) * pair_count
    values["weighted_pairs"] = pd.Series({m: weighted_mean(pair[m], w_pair) for m in METHODS})

    out = {}
    for name in PROXIES:
        g = gaps(values[name], PAIRS)
        out[name] = {"d": transfer_value(g, kin_gaps), "direction": direction(g, kin_gaps)}
    return out


def d_row(result):
    return {name: result[name]["d"] for name in PROXIES}


def noise_floor(cells, order, keep, n, rng):
    """95th percentile of d between kin on all items and kin on resampled items (kin cells only)."""
    kin_keep = lambda m, t, l: l == TARGET and keep(m, t, l)
    full = cell_stats(cells, keep=kin_keep)
    full_gaps = gaps(full[METHODS].mean(), PAIRS)
    floor = []
    for _ in range(n):
        idx = {t: rng.integers(0, len(k), len(k)) for t, k in order.items()}
        boot = cell_stats(cells, idx, keep=kin_keep)
        floor.append(transfer_value(gaps(boot[METHODS].mean(), PAIRS), full_gaps))
    return percentile(floor, 95)


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def check_against_committed(full, analysis_dir):
    """Stop if the full-data d values differ from analyze.py's committed tables."""
    transfer = pd.read_csv(analysis_dir / "transfer.csv").set_index("language")
    rq4 = pd.read_csv(analysis_dir / "rq4.csv").set_index("proxy")
    expected = {s: transfer.loc[s, "transfer"] for s in SOURCES}
    expected |= {p: rq4.loc[p, "transfer"] for p in ["uniform", "weighted_languages", "weighted_pairs"]}
    diff = max(abs(full[k]["d"] - v) for k, v in expected.items())
    if diff > 1e-9:
        raise SystemExit(f"Full-data d differs from {analysis_dir} by {diff:.2e}; is all_items.csv the same?")
    print(f"full-data d matches analyze.py outputs (max difference {diff:.1e})")


def heldout_weights(cells, order, n_splits, rng):
    """Per split: d of every proxy on the test half, with weights from the test half (in-sample, as the
    pilot did) and from the dev half (held out).

    Two "best single proxy" baselines: the oracle (the smallest d on the test half itself, which favours
    single proxies more the more of them there are) and the held-out pick (the source with the smallest d
    on the dev half, scored on the test half: what a user without target labels for the test items gets).
    The held-out pick uses no random numbers, so the other results of this function are unchanged."""
    rows = []
    for i in range(n_splits):
        dev, test = {}, {}
        for task, keys in order.items():
            perm = rng.permutation(len(keys))
            dev[task], test[task] = perm[: len(keys) // 2], perm[len(keys) // 2:]
        s_dev, s_test = cell_stats(cells, dev), cell_stats(cells, test)
        insample, heldout = evaluate(s_test), evaluate(s_test, weight_stats=s_dev)
        on_dev = evaluate(s_dev)
        pick = min(SOURCES, key=lambda s: on_dev[s]["d"])
        rows.append({"split": i} | {f"{k}": insample[k]["d"] for k in PROXIES}
                    | {f"{k}_heldout": heldout[k]["d"] for k in ["weighted_languages", "weighted_pairs"]}
                    | {"best_single_heldout": insample[pick]["d"], "best_single_heldout_pick": pick})
    splits = pd.DataFrame(rows)
    singles = splits[SOURCES].min(axis=1)
    picked = splits["best_single_heldout"]
    picks = splits["best_single_heldout_pick"].value_counts(normalize=True)
    summary = []
    for col in PROXIES + ["weighted_languages_heldout", "weighted_pairs_heldout", "best_single_heldout"]:
        v = splits[col]
        averaged = col not in SOURCES and col != "best_single_heldout"
        summary.append({"proxy": col, "d_mean": v.mean(), "d_p2_5": v.quantile(0.025), "d_p97_5": v.quantile(0.975),
                        "share_below_uniform": np.nan if col == "uniform" else (v < splits["uniform"]).mean(),
                        "share_below_best_single": (v < singles).mean() if col not in SOURCES else np.nan,
                        "share_below_best_single_heldout": (v < picked).mean() if averaged else np.nan,
                        "share_below_english": np.nan if col == "eng" else (v < splits["eng"]).mean(),
                        "picks": " ".join(f"{s}:{p:.2f}" for s, p in picks.items())
                        if col == "best_single_heldout" else ""})
    return splits, pd.DataFrame(summary)


def leave_one_model_out(cells, models):
    """d of every proxy and rank of English with each model dropped (and with all models)."""
    rows = []
    for dropped in [None] + models:
        stats = cell_stats(cells, keep=lambda m, t, l: m != dropped)
        res = evaluate(stats)
        d = d_row(res)
        singles = {s: d[s] for s in SOURCES}
        rows.append({"dropped_model": dropped or "(none)"} | d
                    | {"english_worst_single": max(singles, key=singles.get) == "eng",
                       "best_single": min(singles, key=singles.get),
                       "weighted_pairs_beats_uniform": d["weighted_pairs"] < d["uniform"],
                       "directions": " ".join(f"{s}:{res[s]['direction']}" for s in SOURCES)})
    return pd.DataFrame(rows)


def model_item_bootstrap(cells, order, models, n_boot, rng):
    """Resample models (with replacement) and items within each task; d of every proxy per resample."""
    rows = []
    for i in range(n_boot):
        drawn = rng.choice(models, size=len(models), replace=True)
        counts = pd.Series(drawn).value_counts().to_dict()
        idx = {t: rng.integers(0, len(k), len(k)) for t, k in order.items()}
        stats = cell_stats(cells, idx, keep=lambda m, t, l: m in counts)
        res = evaluate(stats, model_counts=counts)
        rows.append({"resample": i, "models": " ".join(sorted(drawn))} | d_row(res)
                    | {f"dir_{s}": res[s]["direction"] for s in SOURCES})
        if (i + 1) % 100 == 0:
            print(f"  model and item bootstrap {i + 1}/{n_boot}")
    boot = pd.DataFrame(rows)
    singles = boot[SOURCES]
    worst = singles.idxmax(axis=1)
    summary = []
    for p in PROXIES:
        v = boot[p]
        row = {"proxy": p, "d_median": v.median(), "ci_low": v.quantile(0.025), "ci_high": v.quantile(0.975)}
        if p in SOURCES:
            row |= {"share_worst_single": (worst == p).mean(),
                    "share_closer_than_eng": np.nan if p == "eng" else (v < boot["eng"]).mean(),
                    "share_same_ranking": (boot[f"dir_{p}"] == "green").mean()}
        else:
            row |= {"share_below_uniform": np.nan if p == "uniform" else (v < boot["uniform"]).mean(),
                    "share_below_best_single": (v < singles.min(axis=1)).mean()}
        summary.append(row)
    return boot, pd.DataFrame(summary)


def low_mass_cells(cells):
    """Cells where a main method's prompt has mean answer-token mass below MIN_MEAN_MASS."""
    return {key for key, c in cells.items() if any(v < MIN_MEAN_MASS for v in c["mass"].values())}


def subsets(cells, order, near_chance, n_floor, rng):
    """d of every proxy and the kin noise floor on subsets of cells."""
    variants = {
        "all": lambda m, t, l: True,
        "drop_near_chance_cells": lambda m, t, l: (m, t, l) not in near_chance,
        "drop_piqa": lambda m, t, l: t != "piqa",
        "mc_only": lambda m, t, l: t == "mc",
        "topic_only": lambda m, t, l: t == "topic",
        "piqa_only": lambda m, t, l: t == "piqa",
        # added later: it gets its own random generator (below) so all other results keep their draws
        "drop_low_mass_cells": lambda m, t, l: (m, t, l) not in low_mass,
    }
    low_mass = low_mass_cells(cells)
    print(f"  low-mass cells (main-method prompt mean mass < {MIN_MEAN_MASS}): {len(low_mass)}")
    rows = []
    for name, keep in variants.items():
        stats = cell_stats(cells, keep=keep)
        res = evaluate(stats)
        d = d_row(res)
        singles = {s: d[s] for s in SOURCES}
        floor = noise_floor(cells, order, keep, n_floor,
                            np.random.default_rng(43) if name == "drop_low_mass_cells" else rng)
        rows.append({"subset": name, "cells": len(stats), f"{TARGET}_accuracy": stats.loc[stats["language"] == TARGET, "accuracy"].mean()}
                    | d | {"noise_floor": floor,
                           "english_worst_single": max(singles, key=singles.get) == "eng",
                           "best_single": min(singles, key=singles.get),
                           "singles_within_floor": " ".join(s for s in SOURCES if d[s] <= floor) or "none",
                           "directions": " ".join(f"{s}:{res[s]['direction']}" for s in SOURCES)})
        print(f"  subset {name} done")
    return pd.DataFrame(rows)


def rq3_correlation(rq3, n_perm, rng):
    """Spearman rho of accuracy gap with d over source-model pairs, with a two-sided permutation p-value."""
    pairs = rq3[rq3["panel"] == "pair"]
    rows = []
    for label, g in [("all pairs", pairs)] + list(pairs.groupby("model")):
        x, y = g["acc_gap"].to_numpy(), g["transfer"].to_numpy()
        rho = spearmanr(x, y)[0]
        perm = np.array([spearmanr(x, rng.permutation(y))[0] for _ in range(n_perm)])
        rows.append({"group": label, "n_pairs": len(g), "spearman_rho": rho,
                     "p_permutation": (np.abs(perm) >= abs(rho) - 1e-12).mean()})
    return pd.DataFrame(rows)


def main():
    global TARGET, PROXIES
    args = parse_args()
    set_languages(args.target, args.sources)  # SOURCES is the same list object, changed in place
    TARGET = analyze.TARGET
    PROXIES = SOURCES + ["uniform", "weighted_languages", "weighted_pairs"]
    start = time.time()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    df = select_languages(load_data(args.input))
    models = sorted(df["model"].unique())
    cells, order = build_cells(df)
    print("models:", ", ".join(models))

    full = evaluate(cell_stats(cells))
    check_against_committed(full, args.analysis)

    print("1. held-out weights")
    splits, heldout = heldout_weights(cells, order, args.n_splits, rng)
    splits.to_csv(args.outdir / "heldout_splits.csv", index=False)
    heldout.to_csv(args.outdir / "heldout_summary.csv", index=False)

    print("2. leave one model out")
    lomo = leave_one_model_out(cells, models)
    lomo.to_csv(args.outdir / "leave_one_model_out.csv", index=False)

    print("3. model and item bootstrap")
    boot, boot_summary = model_item_bootstrap(cells, order, models, args.n_boot, rng)
    boot.to_csv(args.outdir / "model_item_bootstrap.csv", index=False)
    boot_summary.to_csv(args.outdir / "model_item_bootstrap_summary.csv", index=False)

    print("4. subsets")
    committed_cells = pd.read_csv(args.analysis / "cells.csv")
    nc = committed_cells[(committed_cells["method"] == METHODS[0]) & committed_cells["near_chance"]]
    near_chance = set(map(tuple, nc[CELL].to_numpy()))
    sub = subsets(cells, order, near_chance, args.n_floor, rng)
    sub.to_csv(args.outdir / "subsets.csv", index=False)

    print("5. RQ3 correlation")
    rq3 = rq3_correlation(pd.read_csv(args.analysis / "rq3.csv"), args.n_perm, rng)
    rq3.to_csv(args.outdir / "rq3_correlation.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    fmt = lambda t: t.round(3).to_string(index=False)
    print("\n1. Held-out weights (d on test halves, mean over splits):\n", fmt(heldout))
    print("\n2. Leave one model out:\n", fmt(lomo))
    print("\n3. Model and item bootstrap:\n", fmt(boot_summary))
    print("\n4. Subsets:\n", fmt(sub))
    print("\n5. RQ3 correlation:\n", fmt(rq3))
    print(f"\nFiles written to {args.outdir}. Done in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
