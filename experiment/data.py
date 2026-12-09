"""Items of Belebele (mc), SIB-200 (topic) and Global PIQA (piqa), aligned across languages by key."""

import random

from datasets import load_dataset

LANGUAGES = ["eng", "est", "azj", "swa", "kin"]

FLORES_CODES = {"eng": "eng_Latn", "est": "est_Latn", "azj": "azj_Latn", "swa": "swh_Latn", "kin": "kin_Latn"}

TASKS = {
    "mc": {"dataset": "facebook/belebele", "configs": FLORES_CODES},
    "topic": {"dataset": "Davlan/sib200", "configs": FLORES_CODES},
    "piqa": {
        "dataset": "mrlbenchmarks/global-piqa-parallel",
        "configs": {"eng": "eng_latn", "est": "ekk_latn", "azj": "azj_latn", "swa": "swh_latn", "kin": "kin_latn"},
    },
}

CATEGORIES = ["science/technology", "travel", "politics", "sports", "health", "entertainment", "geography"]

LETTERS = "ABCDEFG"


def load_split(task, lang):
    """The test split of one task in one language."""
    return load_dataset(TASKS[task]["dataset"], TASKS[task]["configs"][lang], split="test")


def row_key(task, row):
    """Item key of a dataset row. Global PIQA ids end in the language
    (parallel_ex000000_eng_latn), so the suffix is dropped."""
    if task == "mc":
        return f"{row['link']}#{row['question_number']}"
    if task == "topic":
        return str(row["index_id"])
    return row["example_id"].rsplit("_", 2)[0]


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
            items = load_items(task, lang, keys)
            pairs = [(item["item_key"], item["gold"]) for item in items]
            reference = reference or pairs
            same = pairs == reference
            ok = ok and same
            print(f"{task} {lang}: {len(items)} items, first {pairs[0]}, "
                  f"{'keys, order and gold match ' + languages[0] if same else 'MISMATCH with ' + languages[0]}")
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return ok
