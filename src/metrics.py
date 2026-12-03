"""Metrics for confidence-based failure prediction.

- AUROC: does confidence predict correctness?
- ECE:   is confidence calibrated?
- chrF++: translation quality (sentence- and corpus-level).
"""

from __future__ import annotations

import logging
from typing import List, Sequence

import numpy as np
import sacrebleu
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AUROC
# ---------------------------------------------------------------------------

def compute_auroc(y_true: Sequence[int], y_conf: Sequence[float]) -> float:
    """Area under the ROC curve for confidence predicting correctness.

    Returns NaN if `y_true` contains only one class (AUROC undefined).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_conf = np.asarray(y_conf, dtype=float)

    if len(np.unique(y_true)) < 2:
        logger.warning("AUROC undefined: y_true has a single class. Returning NaN.")
        return float("nan")

    try:
        return float(roc_auc_score(y_true, y_conf))
    except ValueError as exc:
        logger.warning("roc_auc_score failed: %s. Returning NaN.", exc)
        return float("nan")


# ---------------------------------------------------------------------------
# Expected Calibration Error (ECE)
# ---------------------------------------------------------------------------

def compute_ece(
    y_true: Sequence[int],
    y_conf: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error with equal-width bins over [0, 1].

    ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|
    """
    y_true = np.asarray(y_true, dtype=int)
    y_conf = np.asarray(y_conf, dtype=float)

    if len(y_true) == 0:
        return float("nan")

    # Clip confidences into [0, 1] and handle the edge where conf == 1.0.
    y_conf = np.clip(y_conf, 0.0, 1.0 - 1e-12)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        lower, upper = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_conf >= lower) & (y_conf <= 1.0)
        else:
            mask = (y_conf >= lower) & (y_conf < upper)

        bin_size = mask.sum()
        if bin_size == 0:
            continue

        bin_acc = y_true[mask].mean()
        bin_conf = y_conf[mask].mean()
        ece += (bin_size / n) * abs(bin_acc - bin_conf)

    return float(ece)


# ---------------------------------------------------------------------------
# chrF++ (sacrebleu)
# ---------------------------------------------------------------------------

_CHRF = sacrebleu.metrics.CHRF(word_order=2)


def compute_chrf(
    predictions: Sequence[str],
    references: Sequence[str],
) -> float:
    """Sentence-level chrF++: mean of per-sentence scores.

    Returns NaN if inputs are empty.
    """
    if len(predictions) == 0 or len(references) == 0:
        return float("nan")

    scores = []
    for pred, ref in zip(predictions, references):
        # sacrebleu sentence-level: pass lists of one.
        score = _CHRF.sentence_score(pred, [ref]).score
        scores.append(score)
    return float(np.mean(scores))


def compute_chrf_corpus(
    predictions: Sequence[str],
    references: Sequence[str],
) -> float:
    """Corpus-level chrF++ over all sentences."""
    if len(predictions) == 0 or len(references) == 0:
        return float("nan")
    score = _CHRF.corpus_score(predictions, [references]).score
    return float(score)
