"""Small pure functions that define what we measure: AUROC, ECE, review budget, gaps, transfer, direction."""

import math

import numpy as np
from sklearn.metrics import roc_auc_score


# Error AUROC: how well 1 - confidence ranks wrong answers above right ones (NaN if all right or all wrong).
def error_auroc(correct, conf):
    wrong = 1 - np.asarray(correct)
    if len(wrong) == 0 or wrong.min() == wrong.max():
        return np.nan
    return roc_auc_score(wrong, 1 - np.asarray(conf))


# Expected calibration error with 10 equal-width confidence bins from 0 to 1.
def ece(correct, conf):
    correct, conf = np.asarray(correct), np.asarray(conf)
    if len(conf) == 0:
        return np.nan
    bins = np.minimum((conf * 10).astype(int), 9)
    total = 0.0
    for b in range(10):
        in_bin = bins == b
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return total


# Flag the 20% least confident items: share of flagged that are wrong, share of wrong that are flagged.
def review_budget(correct, conf):
    wrong = 1 - np.asarray(correct)
    k = math.ceil(len(wrong) / 5)
    flagged = np.argsort(np.asarray(conf), kind="stable")[:k]
    precision = wrong[flagged].mean() if k > 0 else np.nan
    recall = wrong[flagged].sum() / wrong.sum() if wrong.sum() > 0 else np.nan
    return precision, recall


# Gap per pair of main methods: AUROC(a) - AUROC(b), always in the same order.
def gaps(aurocs, pairs):
    return np.array([aurocs[a] - aurocs[b] for a, b in pairs], dtype=float)


# Transfer value: mean absolute difference between proxy gaps and kin gaps (smaller is better).
def transfer_value(proxy_gaps, kin_gaps):
    return np.mean(np.abs(proxy_gaps - kin_gaps))


# Direction: green if every gap has the same sign as in kin, red if one differs, unknown if a gap is NaN.
def direction(proxy_gaps, kin_gaps):
    if np.isnan(proxy_gaps).any() or np.isnan(kin_gaps).any():
        return "unknown"
    return "green" if (np.sign(proxy_gaps) == np.sign(kin_gaps)).all() else "red"


# Percentile that ignores NaN values (NaN when every value is NaN).
def percentile(values, q):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return np.percentile(v, q) if len(v) else np.nan


# Weighted mean that skips NaN values and renormalises the remaining weights.
def weighted_mean(values, weights):
    v, w = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    keep = ~np.isnan(v)
    return np.sum(v[keep] * w[keep]) / np.sum(w[keep]) if keep.any() else np.nan


# Weight of a unit: halves for every 5 accuracy points between the unit and kin.
def accuracy_weight(acc, acc_kin):
    return 0.5 ** (abs(acc - acc_kin) * 100 / 5)


# Share of resamples with direction green, among those where it is known.
def share_green(boot_directions):
    known = [d for d in boot_directions if d != "unknown"]
    return np.mean([d == "green" for d in known]) if known else np.nan


# Share of resamples where a's transfer value is smaller than b's, among those where both are not NaN.
def share_smaller(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = ~np.isnan(a) & ~np.isnan(b)
    return np.mean(a[keep] < b[keep]) if keep.any() else np.nan
