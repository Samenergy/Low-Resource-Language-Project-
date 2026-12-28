"""Download every dataset split and model into HF_HOME, so GPU jobs can run offline.

Run on a Rocket login node (it has internet; compute nodes may not), after `source experiment/rocket/env.sh`
and `hf auth login`:
  python experiment/rocket/prefetch.py                  # everything in models.txt and languages.txt
  python experiment/rocket/prefetch.py --datasets_only
A language missing from a dataset is reported and skipped, not an error.
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from data import TASKS, is_available, load_split  # noqa: E402


def read_list(path):
    """Non-empty lines of a file, without # comments."""
    return [line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.split("#")[0].strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models_file", type=Path, default=HERE / "models.txt")
    p.add_argument("--languages_file", type=Path, default=HERE / "languages.txt")
    p.add_argument("--datasets_only", action="store_true")
    p.add_argument("--models_only", action="store_true")
    args = p.parse_args()
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME is not set: run `source experiment/rocket/env.sh` first.")
    languages = read_list(args.languages_file)
    missing = []

    if not args.models_only:
        for task in TASKS:
            for lang in languages:
                if lang not in TASKS[task]["configs"]:
                    sys.exit(f"{lang} is in {args.languages_file} but not in data.py LANGUAGE_CONFIGS.")
                if not is_available(task, lang):
                    missing.append(f"{task}/{lang}")
                    print(f"{task} {lang}: NOT AVAILABLE in {TASKS[task]['dataset']}")
                    continue
                n = len(load_split(task, lang))
                print(f"{task} {lang}: {n} rows cached")

    if not args.datasets_only:
        from huggingface_hub import snapshot_download
        for model_id in read_list(args.models_file):
            # Skip duplicate original-format weights (Llama ships a second copy in original/).
            path = snapshot_download(model_id, ignore_patterns=["original/*", "*.pth", "*.gguf"])
            print(f"model {model_id}: cached at {path}")

    print("\nNot available (decide per ANALYSIS_PLAN.md):", ", ".join(missing) if missing else "none")


if __name__ == "__main__":
    main()
