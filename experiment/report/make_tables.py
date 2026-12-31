"""Write the LaTeX tables of the Part 2 results section from analysis/h200_proxies15/.

    python experiment/report/make_tables.py

Writes experiment/report/tab_*.tex, which part2_results.tex includes. No model or GPU needed.
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RESULTS = HERE.parent / "analysis" / "h200_proxies15"
TARGETS = ["kin", "lin", "yor", "zul"]
NAMES = {"eng": "English", "est": "Estonian", "azj": "N. Azerbaijani", "swa": "Swahili", "xho": "Xhosa",
         "ibo": "Igbo", "hau": "Hausa", "amh": "Amharic", "bam": "Bambara", "plt": "Malagasy",
         "fra": "French", "rus": "Russian", "hin": "Hindi", "tur": "Turkish", "fin": "Finnish",
         "kin": "Kinyarwanda", "lin": "Lingala", "yor": "Yoruba", "zul": "Zulu"}
METHODS = ["conf_logprob", "conf_ptrue_01", "conf_verbal"]


def accuracy_and_auroc():
    """Accuracy and AUROC per method for every language (mean over models and tasks)."""
    frames = [pd.read_csv(RESULTS / t / "by_language.csv") for t in TARGETS]
    b = pd.concat(frames).drop_duplicates(["language", "method"])
    auroc = b.pivot(index="language", columns="method", values="auroc")[METHODS]
    auroc["accuracy"] = b.drop_duplicates("language").set_index("language")["accuracy"]
    return auroc


def transfer():
    """d per proxy (rows) and target (columns), and the noise floor of each target."""
    d, floor = {}, {}
    for t in TARGETS:
        tr = pd.read_csv(RESULTS / t / "transfer.csv").set_index("language")
        floor[t] = pd.read_csv(RESULTS / "summary_by_target.csv").set_index("target").loc[t, "noise_floor"]
        d[t] = tr.loc[[i for i in tr.index if "noise" not in i], "transfer"]
    return pd.DataFrame(d), pd.Series(floor)


def table_ranking(acc):
    d, floor = transfer()
    d = d.loc[d.mean(axis=1).sort_values().index]
    lines = [r"\begin{tabular}{lr" + "r" * len(TARGETS) + "}", r"\toprule",
             "Proxy & Acc. & " + " & ".join(NAMES[t] for t in TARGETS) + r" \\",
             r"\midrule"]
    for s, row in d.iterrows():
        cells = [rf"\textbf{{{v:.3f}}}" if v <= floor[t] else f"{v:.3f}" for t, v in row.items()]
        lines.append(f"{NAMES[s]} & {acc.loc[s, 'accuracy']:.2f} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule",
              "Noise floor & & " + " & ".join(f"{floor[t]:.3f}" for t in TARGETS) + r" \\",
              "Target accuracy & & " + " & ".join(f"{acc.loc[t, 'accuracy']:.2f}" for t in TARGETS) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_methods(acc):
    order = ["eng", "fra", "rus", "fin", "est", "swa", "xho", "ibo", "hau"] + TARGETS
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Language & Acc. & M1 & M2 & M3 & $g_{12}$ & $g_{13}$ & $g_{23}$ \\", r"\midrule"]
    for lang in order:
        r = acc.loc[lang]
        m1, m2, m3 = (r[m] for m in METHODS)
        if lang == TARGETS[0]:
            lines.append(r"\midrule")
        name = NAMES[lang] + (" (target)" if lang in TARGETS else "")
        lines.append(f"{name} & {r['accuracy']:.2f} & {m1:.3f} & {m2:.3f} & {m3:.3f} & "
                     f"{m1 - m2:+.3f} & {m1 - m3:+.3f} & {m2 - m3:+.3f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_rq(acc):
    s = pd.read_csv(RESULTS / "summary_by_target.csv").set_index("target")
    rows = [
        ("Best single proxy (d)", lambda r: f"{NAMES[r.best_single]} ({r.best_single_d:.3f})"),
        ("English d", lambda r: f"{r.rq1_eng_d:.3f}"),
        ("English worst: share of resamples", lambda r: f"{r.rq1_share_eng_worst_boot:.2f}"),
        ("Related proxy (d)", lambda r: f"{NAMES[r.rq2_related]} ({r.rq2_related_d:.3f})"),
        (r"RQ3 Spearman $\rho$ (models positive)", lambda r: f"{r.rq3_rho:.2f} ({r.rq3_models_positive}/{r.rq3_models})"),
        ("Uniform average d (half)", lambda r: f"{r.rq4_uniform_d_half:.3f}"),
        ("Weighted, held-out weights d (half)", lambda r: f"{r.rq4_weighted_pairs_d_heldout_half:.3f}"),
        ("Single proxy chosen on dev half d", lambda r: f"{r.rq4_best_single_heldout_d:.3f}"),
        ("Weighted below chosen single (share)", lambda r: f"{r.rq4_share_heldout_below_best_single_heldout:.2f}"),
        ("Weighted below uniform (share)", lambda r: f"{r.rq4_share_heldout_below_uniform:.2f}"),
    ]
    lines = [r"\begin{tabular}{l" + "r" * len(TARGETS) + "}", r"\toprule",
             " & " + " & ".join(NAMES[t] for t in TARGETS) + r" \\", r"\midrule"]
    for label, fn in rows:
        lines.append(label + " & " + " & ".join(fn(s.loc[t]) for t in TARGETS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    acc = accuracy_and_auroc()
    for name, text in [("tab_ranking", table_ranking(acc)), ("tab_methods", table_methods(acc)),
                       ("tab_rq", table_rq(acc))]:
        (HERE / f"{name}.tex").write_text(text + "\n", encoding="utf-8")
        print(f"wrote {name}.tex")


if __name__ == "__main__":
    main()
