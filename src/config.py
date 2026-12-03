# Central configuration for "Predicting AI Failure in Low-Resource Languages".
#
# Key subtlety: Estonian uses different FLORES+ config codes depending on the
# dataset family:
#   - flores_plus : ekk_Latn
#   - belebele   : est_Latn
#   - sib200     : est_Latn
# This is handled by the per-task language-code maps below.

# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASKS = {
    "mt": {
        "name": "machine_translation",
        "dataset_id": "openlanguagedata/flores_plus",
        "split": "devtest",
        "direction": "target_to_english",  # <target_lang> -> eng_Latn
        "metric": "chrf",
        "pass_threshold": 25.0,            # chrF++ threshold for binary pass/fail
    },
    "mc": {
        "name": "multiple_choice",
        "dataset_id": "facebook/belebele",
        "split": "test",
        "metric": "accuracy",
        "num_options": 4,
    },
    "topic": {
        "name": "topic_classification",
        "dataset_id": "Davlan/sib200",
        "split": "test",
        "metric": "accuracy",
        "num_options": 7,
    },
}

# ---------------------------------------------------------------------------
# Language codes per task.
# `eng_Latn` is the English control; the other three are target languages.
# ---------------------------------------------------------------------------

LANGUAGE_CODES = {
    "mt": {
        "eng": "eng_Latn",
        "est": "ekk_Latn",   # NOTE: Estonian is ekk_Latn in FLORES+
        "azj": "azj_Latn",
        "kin": "kin_Latn",
    },
    "mc": {
        "eng": "eng_Latn",
        "est": "est_Latn",
        "azj": "azj_Latn",
        "kin": "kin_Latn",
    },
    "topic": {
        "eng": "eng_Latn",
        "est": "est_Latn",
        "azj": "azj_Latn",
        "kin": "kin_Latn",
    },
}

# Human-readable display names for reports.
LANGUAGE_NAMES = {
    "eng": "English (control)",
    "est": "Estonian",
    "azj": "North Azerbaijani",
    "kin": "Kinyarwanda",
}

# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------

DEFAULT_MODELS = [
    "allenai/OLMo-2-1124-7B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-2-2b-it",
    "Qwen/Qwen2.5-3B-Instruct",
    "CohereLabs/aya-expanse-8b",
]

# ---------------------------------------------------------------------------
# SIB-200 category -> letter mapping (A..G)
# ---------------------------------------------------------------------------

SIB200_CATEGORIES = [
    "science/technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
]

SIB200_CATEGORY_TO_LETTER = {cat: chr(ord("A") + i) for i, cat in enumerate(SIB200_CATEGORIES)}
SIB200_LETTER_TO_CATEGORY = {v: k for k, v in SIB200_CATEGORY_TO_LETTER.items()}

# ---------------------------------------------------------------------------
# Generation defaults
# ---------------------------------------------------------------------------

GENERATION_MAX_NEW_TOKENS = 256
GENERATION_TEMPERATURE = 0.0  # greedy for reproducibility
