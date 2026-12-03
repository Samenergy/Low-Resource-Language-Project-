"""Data loading and caching for the benchmark datasets.

Each loader returns a list of unified dicts (one per example) so downstream
code can treat all tasks uniformly. Datasets are cached via the `datasets`
library's built-in caching; we additionally slice with `num_samples`.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional

from datasets import load_dataset
from tqdm import tqdm

from .config import LANGUAGE_CODES, SIB200_CATEGORY_TO_LETTER, TASKS

logger = logging.getLogger(__name__)


def _slice(ds, num_samples: Optional[int], seed: int = 42):
    """Deterministically shuffle, then take the first `num_samples` rows.

    Raw dataset splits can contain contiguous blocks of the same label
    (e.g. SIB-200 is grouped by category), so taking rows 0..N-1 in order
    would badly skew small subsets. A fixed-seed shuffle makes subsets
    reproducible while preserving the label distribution in expectation.
    Small models (1B-3B) are especially sensitive to such skew because a
    single dominant label can dominate the softmax over option tokens.
    """
    if num_samples is None:
        return ds
    n = min(num_samples, len(ds))
    return ds.shuffle(seed=seed).select(range(n))


def _stratified_slice(ds, num_samples: Optional[int], seed: int = 42):
    """Stratified deterministic sample for SIB-200 topic classification.

    Shuffles within each category, then round-robins across categories so
    every subset contains a balanced mix of all 7 topics regardless of
    `num_samples`. This prevents degenerate runs where a small sample is
    all one category (which would make AUROC/ECE meaningless).
    """
    if num_samples is None:
        return ds

    total = len(ds)
    target = min(num_samples, total)

    # Group row indices by category.
    by_cat: Dict[str, List[int]] = {}
    for i, cat in enumerate(ds["category"]):
        by_cat.setdefault(cat, []).append(i)

    # Deterministic per-category shuffle.
    rng = random.Random(seed)
    for indices in by_cat.values():
        rng.shuffle(indices)

    # Round-robin interleave across sorted category names.
    keys = sorted(by_cat.keys())
    order: List[int] = []
    while len(order) < target:
        progressed = False
        for k in keys:
            if by_cat[k] and len(order) < target:
                order.append(by_cat[k].pop())
                progressed = True
        if not progressed:
            break

    return ds.select(order)


# ---------------------------------------------------------------------------
# Task 1: FLORES+ machine translation
# ---------------------------------------------------------------------------

def load_flores_mt(
    target_lang: str,
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load FLORES+ devtest and align target-language rows with English by `id`.

    Returns dicts with keys: id, source_text, reference_text.
    Direction is <target_lang> -> eng_Latn.
    """
    cfg = LANGUAGE_CODES["mt"]
    target_cfg = cfg[target_lang]
    eng_cfg = cfg["eng"]

    ds_target = load_dataset(TASKS["mt"]["dataset_id"], target_cfg, split=TASKS["mt"]["split"])
    ds_eng = load_dataset(TASKS["mt"]["dataset_id"], eng_cfg, split=TASKS["mt"]["split"])

    # Index English rows by id for alignment.
    eng_by_id = {row["id"]: row["text"] for row in ds_eng}

    ds_target = _slice(ds_target, num_samples, seed=seed)

    examples = []
    for row in tqdm(ds_target, desc=f"FLORES+ {target_cfg}", unit="row"):
        ref = eng_by_id.get(row["id"])
        if ref is None:
            logger.warning("Missing English alignment for id=%s; skipping.", row["id"])
            continue
        examples.append(
            {
                "id": row["id"],
                "source_text": row["text"],
                "reference_text": ref,
            }
        )
    return examples


# ---------------------------------------------------------------------------
# Task 2: Belebele multiple-choice reading comprehension
# ---------------------------------------------------------------------------

def load_belebele(
    language: str,
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load Belebele test split for a language.

    Returns dicts with keys: id, passage, question, options (list of 4),
    correct_letter ("A".."D"), correct_answer_num.
    """
    cfg = LANGUAGE_CODES["mc"][language]
    ds = load_dataset(TASKS["mc"]["dataset_id"], cfg, split=TASKS["mc"]["split"])
    ds = _slice(ds, num_samples, seed=seed)

    examples = []
    for row in tqdm(ds, desc=f"Belebele {cfg}", unit="row"):
        options = [row[f"mc_answer{i}"] for i in range(1, 5)]
        num = int(row["correct_answer_num"])
        correct_letter = chr(ord("A") + num - 1)
        examples.append(
            {
                "id": row.get("id", len(examples)),
                "passage": row["flores_passage"],
                "question": row["question"],
                "options": options,
                "correct_letter": correct_letter,
                "correct_answer_num": num,
            }
        )
    return examples


# ---------------------------------------------------------------------------
# Task 3: SIB-200 topic classification
# ---------------------------------------------------------------------------

def load_sib200(
    language: str,
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load SIB-200 test split for a language.

    Returns dicts with keys: id, text, category, correct_letter ("A".."G").
    """
    cfg = LANGUAGE_CODES["topic"][language]
    ds = load_dataset(TASKS["topic"]["dataset_id"], cfg, split=TASKS["topic"]["split"])
    # Stratified sampling keeps all 7 categories represented in small subsets.
    ds = _stratified_slice(ds, num_samples, seed=seed)

    examples = []
    for row in tqdm(ds, desc=f"SIB-200 {cfg}", unit="row"):
        category = row["category"]
        correct_letter = SIB200_CATEGORY_TO_LETTER.get(category)
        if correct_letter is None:
            logger.warning("Unknown SIB-200 category %r; skipping.", category)
            continue
        examples.append(
            {
                "id": row.get("id", len(examples)),
                "text": row["text"],
                "category": category,
                "correct_letter": correct_letter,
            }
        )
    return examples


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def load_task_data(
    task: str,
    language: str,
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load data for a (task, language) pair.

    For `mt`, `language` is the target language (English is the reference).
    For `mc` and `topic`, `language` selects the config directly.
    """
    if task == "mt":
        # English control: eng_Latn -> eng_Latn (identity/copying baseline).
        # Target languages: <target_lang> -> eng_Latn.
        return load_flores_mt(language, num_samples=num_samples, seed=seed)
    if task == "mc":
        return load_belebele(language, num_samples=num_samples, seed=seed)
    if task == "topic":
        return load_sib200(language, num_samples=num_samples, seed=seed)
    raise ValueError(f"Unknown task: {task}")
