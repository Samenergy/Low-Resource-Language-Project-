"""Figures for analyze.py: transfer per source, AUROC against accuracy, source proxies against kin."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WIDTH = 5.5  # text width of the report in inches, so fonts are printed at their real size
COLORS = ["#0072B2", "#E69F00", "#555555"]  # one colour and one marker per method, colour-blind safe
MARKERS = ["o", "s", "^"]
BAND = "0.88"  # grey of the noise-floor band
FIG1_METHODS = ["Answer-letter probability", "P(True)", "Verbalized confidence"]  # in the order of methods
LANGUAGE_NAMES = {"eng": "English", "est": "Estonian", "azj": "North Azerbaijani", "swa": "Swahili",
                  "kin": "Kinyarwanda", "lin": "Lingala", "yor": "Yoruba", "zul": "Zulu",
                  "xho": "Xhosa", "ibo": "Igbo", "hau": "Hausa", "amh": "Amharic", "bam": "Bambara",
                  "plt": "Malagasy", "fra": "French", "rus": "Russian", "hin": "Hindi", "tur": "Turkish",
                  "fin": "Finnish"}


# Display name of a language code (the code itself if it is not in LANGUAGE_NAMES).
def language_name(lang):
    return LANGUAGE_NAMES.get(lang, lang)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


# Dashed chance line at 0.5 and a y-axis that covers the AUROC values we see (not 0 to 1).
def auroc_axis(ax):
    ax.axhline(0.5, linestyle="--", color="0.4", linewidth=0.8)
    ax.set_ylim(0.4, 0.85)
    ax.set_ylabel("Error AUROC")


# 95th percentile of the kin noise floor, taken from the last row of the transfer table.
def noise_floor(transfer):
    return transfer.loc[transfer["language"].str.endswith("_noise_floor"), "ci_high"].iloc[0]


# Lay out the figure, save it as PNG and PDF and close it.
def save_figure(fig, path):
    fig.tight_layout(w_pad=2)
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


# Bold panel letter at the top left of a panel, left of its title.
def panel_label(ax, letter):
    ax.text(-0.3, 1.02, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


# Figure 1 (RQ1, RQ2): AUROC per language (A); gap mismatch per source with interval and noise floor (B).
def plot_fig1(auroc, methods, names, transfer, languages, target, path):
    # with many proxies (15 in Part 2) the figure grows and the ranking labels shrink to one line
    many = len(languages) > 7
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.0 + (0.12 * (len(languages) - 7) if many else 0)))
    x = np.arange(len(languages))
    # the three methods sit side by side within a language so equal values do not hide each other
    for i, (m, color, marker, label) in enumerate(zip(methods, COLORS, MARKERS, FIG1_METHODS)):
        left.plot(x + (i - 1) * 0.18, auroc.loc[languages, m], marker, color=color, markersize=5, label=label)
    auroc_axis(left)
    left.set_ylabel("Error detection AUROC\n(higher is better)")
    left.set_ylim(0.4, 1.0)  # room for the legend above the points
    left.set_xticks(x, [language_name(lang) + (" (target)" if lang == target else "") for lang in languages],
                    fontsize=6.5 if many else 7, rotation=65 if many else 35, ha="right",
                    rotation_mode="anchor")
    left.set_xlim(-0.5, len(languages) - 0.5)
    left.get_xticklabels()[languages.index(target)].set_fontweight("bold")
    # the title states the finding only if the data shows it: method 0's lead over method 1 is smaller in the target
    lead = auroc.loc[languages, methods[0]] - auroc.loc[languages, methods[1]]
    if lead[target] < lead.drop(target).min():
        title = f"Letter-probability lead is\nlarge in the proxies, smaller\nin {language_name(target)}"
    else:
        title = f"Error AUROC per language,\ntarget {language_name(target)}"
    left.set_title(title, loc="left")
    left.legend(loc="upper right")
    panel_label(left, "A")

    src = transfer[~transfer["language"].str.endswith("_noise_floor")].sort_values("transfer").reset_index(drop=True)
    y = np.arange(len(src))
    right.axvspan(0, noise_floor(transfer), color=BAND, linewidth=0)
    # with few resamples the point estimate can fall outside its interval; the bar then stops at the point
    xerr = [(src["transfer"] - src["ci_low"]).clip(lower=0), (src["ci_high"] - src["transfer"]).clip(lower=0)]
    right.errorbar(src["transfer"], y, xerr=xerr,
                   fmt="o", color="black", markersize=4.5, linewidth=1, capsize=2)
    # next to each source: in what share of resamples its three gap signs match kin, so the methods rank the same
    for i, r in src.iterrows():
        label = f"{r['p_green']:.0%}" if many else f"same ranking in {r['p_green']:.0%}\nof resamples"
        right.text(r["ci_high"] + 0.004, i, label, va="center", fontsize=6.5)
    right.text(noise_floor(transfer) / 2, len(src) - 1.5, "noise floor", ha="center", va="center", rotation=90,
               fontsize=6, color="0.3")
    right.set_yticks(y, [language_name(lang) for lang in src["language"]], fontsize=7)
    right.set_ylim(-0.6, len(src) - 0.1)
    right.set_xlim(0, src["ci_high"].max() + (0.03 if many else 0.085))
    right.set_xlabel(f"Gap mismatch with {language_name(target)}\n(smaller is better)")
    right.set_title("Gap mismatch per proxy,\n95% bootstrap interval\n" + ("(%: same ranking)" if many else ""),
                    loc="left")
    panel_label(right, "B")
    save_figure(fig, path)


# Figure 2 (RQ3): AUROC against accuracy per language (left); transfer against accuracy gap per source-model pair (right).
def plot_fig2(rq3, methods, names, transfer, target, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.75))
    langs = rq3[rq3["panel"] == "language"].sort_values("accuracy")
    for m, color, marker in zip(methods, COLORS, MARKERS):
        left.plot(langs["accuracy"], langs[m], marker=marker, color=color, markersize=4, linewidth=1.2, label=names[m])
    # language names under the points, every second one lower so neighbours do not overlap
    for i, (_, r) in enumerate(langs.iterrows()):
        y_text = 0.455 if i % 2 == 0 else 0.415
        left.plot([r["accuracy"]] * 2, [y_text + 0.03, r[methods].min() - 0.012], color="0.6", linewidth=0.4, zorder=0)
        left.text(r["accuracy"], y_text, r["language"], ha="center", va="bottom",
                  fontweight="bold" if r["language"] == target else "normal")
    auroc_axis(left)
    left.set_xlabel("Accuracy (macro-average)")
    lead = langs[methods[0]] - langs[methods[1]]
    shrinks = np.corrcoef(langs["accuracy"], lead)[0, 1] > 0
    left.set_title("Letter-probability lead shrinks\nas accuracy falls" if shrinks else "Error AUROC against accuracy",
                   loc="left")
    left.legend(loc="upper left")

    pairs_df = rq3[rq3["panel"] == "pair"]
    right.axhspan(0, noise_floor(transfer), color=BAND, linewidth=0)
    right.text(pairs_df["acc_gap"].max() * 1.12, noise_floor(transfer) / 2, "noise floor", ha="right", va="center",
               fontsize=6.5, color="0.3")
    # one marker shape per model: first model filled, second open
    for model, marker, face in zip(sorted(pairs_df["model"].unique()), ["o", "s", "D", "v"], ["black", "white", "0.6", "white"]):
        g = pairs_df[pairs_df["model"] == model]
        right.scatter(g["acc_gap"], g["transfer"], marker=marker, s=22, facecolor=face, edgecolor="black",
                      linewidth=0.9, label=model.split("/")[-1], zorder=3)
        for _, r in g.iterrows():
            # the label goes to the left of a point when another point sits just to its right
            dx, dy = pairs_df["acc_gap"] - r["acc_gap"], (pairs_df["transfer"] - r["transfer"]).abs()
            crowded = ((dx > 0) & (dx < 0.05) & (dy < 0.012)).any()
            right.annotate(r["language"], (r["acc_gap"], r["transfer"]), (-5 if crowded else 5, -3),
                           textcoords="offset points", fontsize=7, ha="right" if crowded else "left")
    right.set_xlim(0, pairs_df["acc_gap"].max() * 1.15)
    right.set_ylim(0, pairs_df["transfer"].max() * 1.15)
    right.set_xlabel(f"Accuracy gap to {target}")
    right.set_ylabel(f"Transfer distance to {target}")
    right.set_title("Closer accuracy, weakly\nsmaller mismatch", loc="left")
    right.legend(loc="upper left", handletextpad=0.2)
    save_figure(fig, path)


# Figure 3 (RQ4): AUROC of each main method for the three source averages and kin, transfer distance under each average.
def plot_fig3(rq4, methods, names, path):
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 2.6))
    x = np.arange(len(rq4))
    for i, (m, color, marker) in enumerate(zip(methods, COLORS, MARKERS)):
        ax.plot(x + (i - 1) * 0.18, rq4[m], marker, color=color, markersize=5, label=names[m])
    labels = {"uniform": "Uniform", "weighted_languages": "Weighted\nlanguages", "weighted_pairs": "Weighted\npairs"}
    ticks = [f"{proxy}\n(target)" if np.isnan(t) else f"{labels.get(proxy, proxy)}\nd = {t:.3f}"
             for proxy, t in zip(rq4["proxy"], rq4["transfer"])]
    ax.set_xticks(x, ticks)
    ax.set_xlim(-0.5, len(rq4) - 0.5)
    auroc_axis(ax)
    d = rq4.set_index("proxy")["transfer"]
    moves = d["weighted_pairs"] < d["uniform"] and d["weighted_languages"] < d["uniform"]
    ax.set_title(f"Accuracy weighting moves the\nsource average toward {rq4['proxy'].iloc[-1]}" if moves
                 else f"Source averages against {rq4['proxy'].iloc[-1]}", loc="left")
    ax.legend(loc="upper right")
    save_figure(fig, path)