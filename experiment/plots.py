"""Figures for analyze.py: transfer per source, AUROC against accuracy, source proxies against kin."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WIDTH = 5.5  # text width of the report in inches, so fonts are printed at their real size
COLORS = ["#0072B2", "#E69F00", "#555555"]  # one colour and one marker per method, colour-blind safe
MARKERS = ["o", "s", "^"]
BAND = "0.88"  # grey of the noise-floor band

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


# Dashed chance line at 0.5 and a y-axis that covers the AUROC values we see (not 0 to 1).
def auroc_axis(ax):
    ax.axhline(0.5, linestyle="--", color="0.4", linewidth=0.8)
    ax.set_ylim(0.4, 0.85)
    ax.set_ylabel("Error AUROC")


# 95th percentile of the kin noise floor, taken from the last row of the transfer table.
def noise_floor(transfer):
    return transfer.loc[transfer["language"] == "kin_noise_floor", "ci_high"].iloc[0]


# Lay out the figure, save it as PNG and PDF and close it.
def save_figure(fig, path):
    fig.tight_layout(w_pad=2)
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


# Figure 1 (RQ1, RQ2): AUROC per language (left); transfer distance per source with interval and noise floor (right).
def plot_fig1(auroc, methods, names, transfer, languages, target, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    x = np.arange(len(languages))
    # the three methods sit side by side within a language so equal values do not hide each other
    for i, (m, color, marker) in enumerate(zip(methods, COLORS, MARKERS)):
        left.plot(x + (i - 1) * 0.18, auroc.loc[languages, m], marker, color=color, markersize=5, label=names[m])
    auroc_axis(left)
    left.set_xticks(x, languages)
    left.set_xlim(-0.5, len(languages) - 0.5)
    left.get_xticklabels()[languages.index(target)].set_fontweight("bold")
    left.set_title("Method gaps are large in the\nsources, near zero in kin", loc="left")
    left.legend(loc="upper right")

    src = transfer[transfer["language"] != "kin_noise_floor"].sort_values("transfer").reset_index(drop=True)
    y = np.arange(len(src))
    right.axvspan(0, noise_floor(transfer), color=BAND, linewidth=0)
    # with few resamples the point estimate can fall outside its interval; the bar then stops at the point
    xerr = [(src["transfer"] - src["ci_low"]).clip(lower=0), (src["ci_high"] - src["transfer"]).clip(lower=0)]
    right.errorbar(src["transfer"], y, xerr=xerr,
                   fmt="o", color="black", markersize=4.5, linewidth=1, capsize=2)
    # next to each source: whether its three gap signs match kin, and in what share of resamples they do
    for i, r in src.iterrows():
        word = "match" if r["direction"] == "green" else "differ"
        right.text(r["ci_high"] + 0.006, i, f"signs {word}\n({r['p_green']:.0%} of resamples)", va="center", fontsize=6.5)
    right.text(noise_floor(transfer) / 2, len(src) - 0.4, "noise\nfloor", ha="center", va="center", fontsize=6.5, color="0.3")
    right.set_yticks(y, src["language"])
    right.set_ylim(-0.6, len(src) - 0.1)
    right.set_xlim(0, src["ci_high"].max() + 0.085)
    right.set_xlabel("Transfer distance to kin (smaller is better)")
    right.set_title("Transfer distance per source,\n95% bootstrap interval", loc="left")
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
    left.set_title("Letter-probability lead shrinks\nas accuracy falls", loc="left")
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
    right.set_xlabel("Accuracy gap to kin")
    right.set_ylabel("Transfer distance to kin")
    right.set_title("Sources closer in accuracy\ntransfer better", loc="left")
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
    ax.set_title("Accuracy weighting moves the\nsource average toward kin", loc="left")
    ax.legend(loc="upper right")
    save_figure(fig, path)