"""Figures for analyze.py: AUROC per language, AUROC against accuracy, source proxies against kin."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"green": "green", "red": "red", "unknown": "gray"}


# Dashed chance line at 0.5 and a y-axis from 0 to 1.
def auroc_axis(ax):
    ax.axhline(0.5, linestyle="--", color="black", linewidth=1)
    ax.set_ylim(0, 1)


# Lay out the figure, save it as PNG and PDF and close it.
def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


# Figure 1: grouped bars of macro-average error AUROC per language, tick colours show direction against kin.
def plot_fig1(auroc, methods, names, directions, languages, target, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(languages))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        ax.bar(x + (i - (len(methods) - 1) / 2) * width, auroc.loc[languages, m], width, label=names[m])
    auroc_axis(ax)
    ax.set_xticks(x, languages)
    for label, lang in zip(ax.get_xticklabels(), languages):
        if lang == target:
            label.set_fontweight("bold")
            label.set_color("black")
        else:
            label.set_color(COLORS[directions[lang]])
    ax.set_ylabel("Macro-average error AUROC")
    ax.set_title("Error AUROC per language (source label green/red: gap signs match kin or not)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(methods))
    save_figure(fig, path)


# Figure 2: AUROC against accuracy, per language (left) and per source-model pair plus kin average (right).
def plot_fig2(rq3, methods, names, target, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1, 1.6]})
    langs = rq3[rq3["panel"] == "language"].sort_values("accuracy")
    for m in methods:
        left.plot(langs["accuracy"], langs[m], marker="o", label=names[m])
    # labels sit at different heights so languages with the same accuracy do not overlap
    for i, (_, r) in enumerate(langs.iterrows()):
        left.axvline(r["accuracy"], color="lightgray", linewidth=0.8, zorder=0)
        left.annotate(r["language"], (r["accuracy"], 0.03 + 0.05 * i), ha="center", fontsize=9,
                      fontweight="bold" if r["language"] == target else "normal",
                      color="black" if r["language"] == target else COLORS[r["direction"]])
    auroc_axis(left)
    left.set_xlabel("Accuracy of the language (macro-average)")
    left.set_ylabel("Macro-average error AUROC")
    left.set_title("Per language")
    left.legend(loc="upper left")

    pairs_df = rq3[rq3["panel"] == "pair"]
    kin = rq3[(rq3["panel"] == "language") & (rq3["language"] == target)].assign(model="kin avg")
    cats = pd.concat([pairs_df, kin]).sort_values("accuracy").reset_index(drop=True)
    x = np.arange(len(cats))
    for m in methods:
        right.plot(x, cats[m], marker="o", label=names[m])
    labels = [f"kin avg, {a:.0%}" if mod == "kin avg" else f"{lang}, {mod.split('/')[-1]}, {a:.0%}"
              for lang, mod, a in zip(cats["language"], cats["model"], cats["accuracy"])]
    right.set_xticks(x, labels, fontsize=8, rotation=40, ha="right")
    for label, mod, d in zip(right.get_xticklabels(), cats["model"], cats["direction"]):
        if mod == "kin avg":
            label.set_fontweight("bold")
            label.set_color("black")
        else:
            label.set_color(COLORS[d])
    auroc_axis(right)
    right.set_ylabel("Error AUROC (mean over tasks)")
    right.set_title("Per source-model pair, ordered by accuracy")
    fig.suptitle("Label colour: green = all three gap signs match kin, red = at least one differs")
    save_figure(fig, path)


# Figure 3: AUROC of each main method for the three proxies and kin.
def plot_fig3(rq4, methods, names, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(rq4))
    for m in methods:
        ax.plot(x, rq4[m], marker="o", label=names[m])
    ax.set_xticks(x, rq4["proxy"])
    auroc_axis(ax)
    ax.set_ylabel("Error AUROC")
    ax.set_title("Source proxies against kin")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(methods))
    save_figure(fig, path)
