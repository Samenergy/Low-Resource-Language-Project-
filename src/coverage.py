"""Pre-inference input coverage features.

For every input sentence we compute:
  - word_count
  - char_count
  - subword_token_count   (tokenizer-dependent)
  - subword_fertility     = subword_token_count / word_count
  - unseen_word_rate      (optional, against a frequency JSON)

These features let us test whether input "coverage" (how well the tokenizer
covers the input) predicts model failure, independent of the model output.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def load_word_frequency(path: Optional[str]) -> Optional[Dict[str, int]]:
    """Load a word-frequency JSON ({word: count}) if provided."""
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        logger.warning("Word frequency file %s not found; unseen_word_rate disabled.", path)
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_coverage_features(
    texts: List[str],
    tokenizer,
    word_freq: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Compute coverage features for a list of input texts.

    `tokenizer` is a HF tokenizer (used only for counting subword tokens).
    `word_freq` is an optional {word: count} dict for unseen-word rate.
    """
    features: List[Dict[str, Any]] = []

    for text in tqdm(texts, desc="Coverage features", unit="sent"):
        words = _WORD_RE.findall(text)
        wc = len(words)
        cc = len(text)

        # Subword token count (no special tokens).
        subword_count = len(tokenizer.encode(text, add_special_tokens=False))

        fertility = (subword_count / wc) if wc > 0 else 0.0

        unseen_rate = None
        if word_freq is not None and wc > 0:
            unseen = sum(1 for w in words if w.lower() not in word_freq)
            unseen_rate = unseen / wc

        features.append(
            {
                "word_count": wc,
                "char_count": cc,
                "subword_token_count": subword_count,
                "subword_fertility": fertility,
                "unseen_word_rate": unseen_rate,
            }
        )

    return features
