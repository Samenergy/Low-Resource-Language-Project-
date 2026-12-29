"""Step 4 analysis: analyze.py and robustness.py for every target, then one summary of RQ1-RQ4 per target.

  python experiment/analyze_all.py --targets kin lin yor zul --related kin=swa lin=swa yor=swa zul=swa

Sources are every language in all_items.csv that is not a target, unless --sources is given. Each target
gets experiment/analysis/<target>/ (and robustness/ inside it); the summary is written to
analysis/summary_by_target.csv and analysis/SUMMARY.md. A claim counts as holding only if it holds in the
main analysis and with each model left out (ANALYSIS_PLAN.md, item 8). CPU only; about 8 minutes per
target with the default resamples.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=HERE / "output" / "all_items.csv")
    p.add_argument("--outdir", type=Path, default=HERE / "analysis")
    p.add_argument("--targets", nargs="+", required=True)
    p.add_argument("--sources", nargs="+", default=None, help="Default: every non-target language in the input.")
    p.add_argument("--related", nargs="*", default=[], help="target=related_source pairs for RQ2, e.g. kin=swa.")
    p.add_argument("--n_boot", type=int, default=1000, help="Passed to analyze.py and robustness.py.")
    p.add_argument("--skip_existing", action="store_true", help="Do not rerun a target whose outputs exist.")
    p.add_argument("--summary_only", action="store_true", help="Only rebuild the summary from existing outputs.")
    return p.parse_args()


def run(cmd):
    """Run a command, stop if it fails."""
    print(">", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def analyse_target(args, target, sources):
    """analyze.py and robustness.py for one target into outdir/<target>/."""
    out = args.outdir / target
    if args.skip_existing and (out / "robustness" / "subsets.csv").exists():
        print(f"{target}: outputs exist, skipped")
        return
    common = ["--input", args.input, "--target", target, "--sources", *sources]
    run([sys.executable, HERE / "analyze.py", *common, "--outdir", out, "--n_boot", args.n_boot])
    run([sys.executable, HERE / "robustness.py", *common, "--analysis", out, "--outdir", out / "robustness",
         "--n_boot", args.n_boot])


def summarise_target(out, target, sources, related):
    """One row of RQ answers for one target from its analysis folder."""
    transfer = pd.read_csv(out / "transfer.csv").set_index("language")
    rq4 = pd.read_csv(out / "rq4.csv").set_index("proxy")
    rob = out / "robustness"
    lomo = pd.read_csv(rob / "leave_one_model_out.csv")
    lomo_drop = lomo[lomo["dropped_model"] != "(none)"]
    boot = pd.read_csv(rob / "model_item_bootstrap_summary.csv").set_index("proxy")
    held = pd.read_csv(rob / "heldout_summary.csv").set_index("proxy")
    subsets = pd.read_csv(rob / "subsets.csv").set_index("subset")
    rq3 = pd.read_csv(rob / "rq3_correlation.csv").set_index("group")

    d = transfer.loc[sources, "transfer"]
    floor = transfer.loc[f"{target}_noise_floor", "ci_high"]
    row = {"target": target, "sources": " ".join(sources), "noise_floor": floor,
           "best_single": d.idxmin(), "best_single_d": d.min(),
           "singles_within_floor": " ".join(d.index[d <= floor]) or "none"}

    # RQ1: is English the worst single proxy?
    if "eng" in sources:
        main = d.idxmax() == "eng"
        row |= {"rq1_eng_d": d["eng"], "rq1_eng_worst_main": main,
                "rq1_eng_worst_all_lomo": bool(lomo_drop["english_worst_single"].all()),
                "rq1_share_eng_worst_boot": boot.loc["eng", "share_worst_single"],
                "rq1_eng_worst_holds": main and bool(lomo_drop["english_worst_single"].all())}

    # RQ2: is the related source closer than every other source?
    rel = related.get(target)
    if rel in sources:
        others = [s for s in sources if s != rel]
        main = d[rel] < d[others].min()
        in_lomo = all(r[rel] < min(r[s] for s in others) for _, r in lomo_drop.iterrows())
        row |= {"rq2_related": rel, "rq2_related_d": d[rel], "rq2_best_other_d": d[others].min(),
                "rq2_best_other": d[others].idxmin(),
                "rq2_related_best_main": main, "rq2_related_best_all_lomo": in_lomo,
                "rq2_related_best_holds": main and in_lomo}

    # RQ3: does a smaller accuracy gap go with a smaller mismatch?
    row |= {"rq3_rho": rq3.loc["all pairs", "spearman_rho"], "rq3_p": rq3.loc["all pairs", "p_permutation"],
            "rq3_models_positive": int((rq3.drop("all pairs")["spearman_rho"] > 0).sum()),
            "rq3_models": len(rq3) - 1}

    # RQ4: with held-out weights (ANALYSIS_PLAN.md item 6), does weighting beat the uniform average?
    wp_held = held.loc["weighted_pairs_heldout", "d_mean"]
    uni_half = held.loc["uniform", "d_mean"]
    main = wp_held < uni_half
    lomo_ok = bool(lomo_drop["weighted_pairs_beats_uniform"].all())
    row |= {"rq4_uniform_d": rq4.loc["uniform", "transfer"], "rq4_weighted_pairs_d_test_weights": rq4.loc["weighted_pairs", "transfer"],
            "rq4_weighted_pairs_d_heldout_half": wp_held, "rq4_uniform_d_half": uni_half,
            "rq4_share_heldout_below_uniform": held.loc["weighted_pairs_heldout", "share_below_uniform"],
            "rq4_share_heldout_below_best_single": held.loc["weighted_pairs_heldout", "share_below_best_single"],
            # fair baseline: the single source picked on the dev half, scored on the test half
            **({"rq4_best_single_heldout_d": held.loc["best_single_heldout", "d_mean"],
                "rq4_best_single_heldout_picks": held.loc["best_single_heldout", "picks"],
                "rq4_share_heldout_below_best_single_heldout":
                    held.loc["weighted_pairs_heldout", "share_below_best_single_heldout"]}
               if "best_single_heldout" in held.index else {}),
            "rq4_weighting_beats_uniform_holds": main and lomo_ok,
            "rq4_weighted_within_floor": rq4.loc["weighted_pairs", "transfer"] <= floor}

    # Rankings and task dependence
    row |= {"ranking_same_share_boot_" + s: boot.loc[s, "share_same_ranking"] for s in sources}
    row |= {f"best_single_{t}": subsets.loc[t, "best_single"] for t in ["mc_only", "topic_only", "piqa_only"]
            if t in subsets.index}
    return row


def yes_no(v):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    return "" if pd.isna(v) else v


def write_markdown(summary, path):
    """A short human-readable version of summary_by_target.csv."""
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(yes_no(v))
    lines = ["# Summary by target", "", "Generated by analyze_all.py. d = gap mismatch (smaller is better); a claim",
             "\"holds\" if it holds in the main analysis and with each model left out.", ""]
    for _, r in summary.iterrows():
        lines += [f"## {r['target']}", "", f"Sources: {r['sources']}. Noise floor {f(r['noise_floor'])}; best single proxy "
                  f"{r['best_single']} (d = {f(r['best_single_d'])}); within the floor: {r['singles_within_floor']}.", ""]
        if "rq1_eng_d" in r and pd.notna(r.get("rq1_eng_d")):
            lines.append(f"- RQ1 English worst: **{f(r['rq1_eng_worst_holds'])}** (d = {f(r['rq1_eng_d'])}; "
                         f"worst in {f(r['rq1_share_eng_worst_boot'])} of model-and-item resamples)")
        if pd.notna(r.get("rq2_related", np.nan)):
            gap = abs(r["rq2_related_d"] - r["rq2_best_other_d"])
            lines.append(f"- RQ2 related {r['rq2_related']} closest: **{f(r['rq2_related_best_holds'])}** "
                         f"(d = {f(r['rq2_related_d'])} vs best other {r.get('rq2_best_other', '')} "
                         f"{f(r['rq2_best_other_d'])}; main analysis {f(r['rq2_related_best_main'])}, with every "
                         f"model left out {f(r['rq2_related_best_all_lomo'])}"
                         + ("; the difference is below the noise floor)" if gap < r["noise_floor"] else ")"))
        p_txt = "< 0.001" if r["rq3_p"] < 0.001 else f"= {f(r['rq3_p'])}"  # 10000 permutations
        lines.append(f"- RQ3 accuracy gap vs d: rho = {f(r['rq3_rho'])}, p {p_txt}; positive for "
                     f"{r['rq3_models_positive']} of {r['rq3_models']} models")
        lines.append(f"- RQ4 weighting beats uniform (held-out weights): **{f(r['rq4_weighting_beats_uniform_holds'])}** "
                     f"(half-data d {f(r['rq4_weighted_pairs_d_heldout_half'])} vs {f(r['rq4_uniform_d_half'])}; "
                     f"below the best single proxy in {f(r['rq4_share_heldout_below_best_single'])} of splits)")
        if pd.notna(r.get("rq4_best_single_heldout_d")):
            lines.append(f"- RQ4 fair baseline (single proxy picked on the other half): d "
                         f"{f(r['rq4_best_single_heldout_d'])} vs weighted {f(r['rq4_weighted_pairs_d_heldout_half'])}; "
                         f"weighting below it in {f(r['rq4_share_heldout_below_best_single_heldout'])} of splits; "
                         f"picks {r['rq4_best_single_heldout_picks']}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    related = dict(pair.split("=", 1) for pair in args.related)
    languages = sorted(pd.read_csv(args.input, usecols=["language"])["language"].unique())
    missing = [t for t in args.targets if t not in languages]
    if missing:
        sys.exit(f"Targets {missing} have no rows in {args.input}.")
    sources = args.sources or [lang for lang in languages if lang not in args.targets]
    # English first, as in the pilot tables
    sources = sorted(sources, key=lambda s: (s != "eng", s))
    print("targets:", " ".join(args.targets), "| sources:", " ".join(sources))

    rows = []
    for target in args.targets:
        if not args.summary_only:
            analyse_target(args, target, sources)
        rows.append(summarise_target(args.outdir / target, target, sources, related))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.outdir / "summary_by_target.csv", index=False)
    write_markdown(summary, args.outdir / "SUMMARY.md")
    print((args.outdir / "SUMMARY.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
