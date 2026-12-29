"""Items of Belebele (mc), SIB-200 (topic) and Global PIQA (piqa), aligned across languages by key."""

import functools
import re
import random

from datasets import load_dataset

# Every language the pipeline knows: short code -> (Belebele / SIB-200 config, Global PIQA config).
# Belebele and SIB-200 use FLORES-200 codes; Global PIQA uses lowercase codes and ISO 639-3
# individual languages (Estonian ekk, Swahili swh). To add a language, add one line here and run
# `run.py --check_data --languages <code>` on Rocket: it reports which tasks have the language.
# Part 2 codes below are not yet verified against the datasets (no downloads on the local machine).
LANGUAGE_CONFIGS = {
    # pilot
    "eng": ("eng_Latn", "eng_latn"),
    "est": ("est_Latn", "ekk_latn"),
    "azj": ("azj_Latn", "azj_latn"),
    "swa": ("swh_Latn", "swh_latn"),
    "kin": ("kin_Latn", "kin_latn"),
    # Part 2 targets (unverified)
    "lin": ("lin_Latn", "lin_latn"),
    "yor": ("yor_Latn", "yor_latn"),
    "zul": ("zul_Latn", "zul_latn"),
    # Part 2 proxies (11 more, 15 in all). Global PIQA codes from its dataset card (2026-12-29); it has
    # no Kirundi, Shona or Luganda. Belebele/SIB-200 codes are FLORES-200; prepare.sh checks all of them.
    "xho": ("xho_Latn", "xho_latn"),       # Xhosa, related to Zulu
    "ibo": ("ibo_Latn", "ibo_latn"),       # Igbo, related to Yoruba (Volta-Niger)
    "hau": ("hau_Latn", "hau_latn"),       # Hausa
    "amh": ("amh_Ethi", "amh_ethi"),       # Amharic
    "bam": ("bam_Latn", "bam_latn"),       # Bambara
    "plt": ("plt_Latn", "plt_latn"),       # Plateau Malagasy
    "fra": ("fra_Latn", "fra_latn_fran"),  # French (France variety in Global PIQA)
    "rus": ("rus_Cyrl", "rus_cyrl"),       # Russian
    "hin": ("hin_Deva", "hin_deva"),       # Hindi
    "tur": ("tur_Latn", "tur_latn"),       # Turkish, related to North Azerbaijani
    "fin": ("fin_Latn", "fin_latn"),       # Finnish, related to Estonian
}

PROXIES = ["eng", "est", "azj", "swa", "xho", "ibo", "hau", "amh", "bam", "plt", "fra", "rus", "hin", "tur", "fin"]
TARGETS = ["kin", "lin", "yor", "zul"]

LANGUAGES = list(LANGUAGE_CONFIGS)

PILOT_LANGUAGES = ["eng", "est", "azj", "swa", "kin"]

TASKS = {
    "mc": {"dataset": "facebook/belebele", "configs": {k: v[0] for k, v in LANGUAGE_CONFIGS.items()}},
    "topic": {"dataset": "Davlan/sib200", "configs": {k: v[0] for k, v in LANGUAGE_CONFIGS.items()}},
    "piqa": {"dataset": "mrlbenchmarks/global-piqa-parallel", "configs": {k: v[1] for k, v in LANGUAGE_CONFIGS.items()}},
}

CATEGORIES = ["science/technology", "travel", "politics", "sports", "health", "entertainment", "geography"]

LETTERS = "ABCDEFG"


def load_split(task, lang):
    """The test split of one task in one language."""
    return load_dataset(TASKS[task]["dataset"], TASKS[task]["configs"][lang], split="test")


@functools.lru_cache(maxsize=None)
def is_available(task, lang):
    """True if the test split of `task` in `lang` can be loaded (from the cache when offline).

    Loading is the test because offline the dataset's config list only shows what the cache index
    holds, which wrongly reports cached languages as missing. The reason for a failure is printed.
    """
    try:
        load_split(task, lang)
        return True
    except Exception as exc:
        print(f"  {task}/{lang} could not be loaded: {type(exc).__name__}: {str(exc)[:300]}")
        return False


PIQA_KEY = re.compile(r"^(parallel_ex\d+)_")


def row_key(task, row):
    """Item key of a dataset row. Global PIQA ids end in the language, in two or three parts
    (parallel_ex000000_eng_latn, parallel_ex000000_fra_latn_fran), so only the parallel_exNNNNNN part is kept."""
    if task == "mc":
        return f"{row['link']}#{row['question_number']}"
    if task == "topic":
        return str(row["index_id"])
    match = PIQA_KEY.match(row["example_id"])
    if not match:
        raise ValueError(f"unexpected Global PIQA example_id {row['example_id']!r}")
    return match.group(1)


def rows_by_key(task, lang):
    """All rows of one language indexed by item key; a duplicated key is an error."""
    rows = {}
    for row in load_split(task, lang):
        key = row_key(task, row)
        if key in rows:
            raise ValueError(f"Duplicate item key {key!r} in {task}/{lang}.")
        rows[key] = row
    return rows


def select_keys(task, num_samples=None, seed=42):
    """Item keys chosen once from English: all items in dataset order, or a
    seeded subset (stratified by category for topic, so all 7 labels occur)."""
    ds = load_split(task, "eng")
    if num_samples is not None:
        target = min(num_samples, len(ds))
        if task == "topic":
            by_cat = {}
            for i, cat in enumerate(ds["category"]):
                by_cat.setdefault(cat, []).append(i)
            rng = random.Random(seed)
            for indices in by_cat.values():
                rng.shuffle(indices)
            order = []
            while len(order) < target:
                for cat in sorted(by_cat):
                    if by_cat[cat] and len(order) < target:
                        order.append(by_cat[cat].pop())
            ds = ds.select(order)
        else:
            ds = ds.shuffle(seed=seed).select(range(target))
    return [row_key(task, row) for row in ds]


def make_item(task, lang, key, row, eng_row):
    """item_key, item_text, letters and gold letter for one row."""
    if task == "mc":
        head = f"Passage: {row['flores_passage']}\n\n{row['question']}"
        options = [row[f"mc_answer{i}"] for i in range(1, 5)]
        gold = int(row["correct_answer_num"]) - 1
    elif task == "topic":
        head = f"Text: {row['text']}\n\nWhat is the topic of this text?"
        options = CATEGORIES
        gold = CATEGORIES.index(row["category"])
    else:
        # The solutions are shuffled differently in every language. Each row has
        # eng_solution0..3 (English text of its solutions), so put them in English order.
        eng_options = [eng_row[f"solution{i}"] for i in range(4)]
        glosses = eng_options if lang == "eng" else [row[f"eng_solution{i}"] for i in range(4)]
        if sorted(glosses) != sorted(eng_options):
            raise ValueError(f"piqa/{lang} item {key}: English glosses do not match the English solutions.")
        order = [glosses.index(option) for option in eng_options]
        head = row["prompt"]
        options = [row[f"solution{j}"] for j in order]
        gold = order.index(int(row["label"]))
    letters = list(LETTERS[: len(options)])
    lines = [f"{letter}. {option}" for letter, option in zip(letters, options)]
    return {"item_key": key, "item_text": "\n".join([head, *lines]), "letters": letters, "gold": letters[gold]}


def load_items(task, lang, keys):
    """Items of one language in the order of `keys`; a missing key is an error."""
    rows = rows_by_key(task, lang)
    missing = [k for k in keys if k not in rows]
    if missing:
        raise ValueError(f"{len(missing)} item keys missing in {task}/{lang}, e.g. {missing[:3]}.")
    eng_rows = rows_by_key(task, "eng") if task == "piqa" else rows
    return [make_item(task, lang, k, rows[k], eng_rows[k]) for k in keys]


def check_data(tasks, languages, num_samples=None):
    """Without a model, verify that keys, order and gold answers are identical in all languages."""
    ok = True
    for task in tasks:
        keys = select_keys(task, num_samples)
        reference = None
        for lang in languages:
            if not is_available(task, lang):
                print(f"{task} {lang}: NOT AVAILABLE (no config {TASKS[task]['configs'][lang]!r} "
                      f"in {TASKS[task]['dataset']}); not an error, but this cell cannot be scored")
                continue
            items = load_items(task, lang, keys)
            pairs = [(item["item_key"], item["gold"]) for item in items]
            if reference is None:
                reference, reference_lang = pairs, lang
            same = pairs == reference
            ok = ok and same
            print(f"{task} {lang}: {len(items)} items, first {pairs[0]}, "
                  f"{'keys, order and gold match ' + reference_lang if same else 'MISMATCH with ' + reference_lang}")
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return ok
