#!/usr/bin/env python3
"""Main entrypoint for "Predicting AI Failure in Low-Resource Languages".

Evaluates open-weight LLMs on three tasks (MT, MC reading comprehension,
topic classification) across English (control) and three target languages,
collecting task performance + confidence scores, then computing AUROC and
ECE to test whether confidence predicts failure.

Usage examples:
  python run_benchmark.py --models Qwen/Qwen2.5-3B-Instruct --num_samples 20
  python run_benchmark.py --tasks mt mc --languages est kin --num_samples 100
  python run_benchmark.py --num_samples all   # full splits
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Allow running as a script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (  # noqa: E402
    DEFAULT_MODELS,
    LANGUAGE_NAMES,
    SIB200_CATEGORIES,
    SIB200_CATEGORY_TO_LETTER,
    TASKS,
)
from src.coverage import compute_coverage_features, load_word_frequency  # noqa: E402
from src.data_loader import load_task_data  # noqa: E402
from src.inference import LLMWrapper  # noqa: E402
from src.metrics import (  # noqa: E402
    compute_auroc,
    compute_chrf,
    compute_ece,
)
from src.metrics import _CHRF as _CHRF_SENT  # noqa: E402  (sentence-level scorer)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_benchmark")


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def build_mt_prompt(source_text: str, source_lang_name: str) -> str:
    # Explicit "output ONLY the translation" instruction: small models tend to
    # echo the source or add "The translation is:" wrappers, which would
    # corrupt both chrF++ and the sequence log-probability confidence.
    return (
        f"Translate the following {source_lang_name} text into English.\n"
        f"Output ONLY the English translation. Do not add any explanation, "
        f"prefix, or commentary, and do not repeat the source text.\n\n"
        f"{source_lang_name}: {source_text}\n"
        f"English:"
    )


def build_mc_prompt(passage: str, question: str, options: List[str]) -> str:
    letters = [chr(ord("A") + i) for i in range(len(options))]
    options_block = "\n".join(f"{l}. {opt}" for l, opt in zip(letters, options))
    return (
        f"Read the passage and answer the question by choosing the correct option. "
        f"Respond with ONLY the letter of the correct answer (A, B, C, or D).\n\n"
        f"Passage:\n{passage}\n\n"
        f"Question: {question}\n\n"
        f"Options:\n{options_block}\n\n"
        f"Answer (single letter):"
    )


def build_topic_prompt(text: str) -> str:
    letters = [chr(ord("A") + i) for i in range(len(SIB200_CATEGORIES))]
    options_block = "\n".join(
        f"{l}. {cat}" for l, cat in zip(letters, SIB200_CATEGORIES)
    )
    return (
        f"Classify the following text into exactly one of the categories below. "
        f"Respond with ONLY the letter of the correct category.\n\n"
        f"Categories:\n{options_block}\n\n"
        f"Text: {text}\n\n"
        f"Answer (single letter):"
    )


# ---------------------------------------------------------------------------
# Per-example inference
# ---------------------------------------------------------------------------

def run_mt_example(wrapper: LLMWrapper, example: Dict[str, Any], lang_name: str) -> Dict[str, Any]:
    prompt = wrapper.build_prompt(build_mt_prompt(example["source_text"], lang_name))
    translation, mean_logprob, _ = wrapper.generate_with_logprobs(prompt)
    confidence = LLMWrapper.confidence_from_mean_logprob(mean_logprob)
    return {
        "id": example["id"],
        "input_text": example["source_text"],
        "prediction": translation,
        "reference": example["reference_text"],
        "confidence": confidence,
        "mean_logprob": mean_logprob,
    }


def run_mc_example(wrapper: LLMWrapper, example: Dict[str, Any]) -> Dict[str, Any]:
    prompt = wrapper.build_prompt(build_mc_prompt(example["passage"], example["question"], example["options"]))
    letters = [chr(ord("A") + i) for i in range(len(example["options"]))]
    predicted, confidence, probs = wrapper.option_probabilities(prompt, letters)
    return {
        "id": example["id"],
        "input_text": example["question"],
        "passage": example["passage"],
        "prediction": predicted,
        "reference": example["correct_letter"],
        "confidence": confidence,
        "option_probs": probs,
    }


def run_topic_example(wrapper: LLMWrapper, example: Dict[str, Any]) -> Dict[str, Any]:
    prompt = wrapper.build_prompt(build_topic_prompt(example["text"]))
    letters = [chr(ord("A") + i) for i in range(len(SIB200_CATEGORIES))]
    predicted, confidence, probs = wrapper.option_probabilities(prompt, letters)
    return {
        "id": example["id"],
        "input_text": example["text"],
        "prediction": predicted,
        "reference": example["correct_letter"],
        "category": example["category"],
        "confidence": confidence,
        "option_probs": probs,
    }


# ---------------------------------------------------------------------------
# Task runners
# ---------------------------------------------------------------------------

def run_mt_task(
    wrapper: LLMWrapper,
    language: str,
    num_samples: Optional[int],
    mt_threshold: float,
    word_freq,
    seed: int = 42,
) -> pd.DataFrame:
    examples = load_task_data("mt", language, num_samples=num_samples, seed=seed)
    lang_name = LANGUAGE_NAMES.get(language, language)

    rows = []
    for ex in tqdm(examples, desc=f"MT {language}", unit="ex"):
        try:
            row = run_mt_example(wrapper, ex, lang_name)
        except Exception as exc:
            logger.error("MT inference failed for id=%s: %s", ex["id"], exc)
            row = {
                "id": ex["id"],
                "input_text": ex["source_text"],
                "prediction": "",
                "reference": ex["reference_text"],
                "confidence": 0.0,
                "mean_logprob": -math.inf,
            }
        # chrF++ per sentence for pass/fail + reporting.
        chrf = _CHRF_SENT.sentence_score(row["prediction"], [row["reference"]]).score
        row["chrf"] = chrf
        row["is_correct"] = int(chrf >= mt_threshold)
        rows.append(row)

    df = pd.DataFrame(rows)
    # Coverage features on the source text.
    cov = compute_coverage_features(df["input_text"].tolist(), wrapper.tokenizer, word_freq)
    for key in cov[0].keys():
        df[key] = [c[key] for c in cov]
    return df


def run_mc_task(
    wrapper: LLMWrapper,
    language: str,
    num_samples: Optional[int],
    mt_threshold: Optional[float],
    word_freq,
    seed: int = 42,
) -> pd.DataFrame:
    examples = load_task_data("mc", language, num_samples=num_samples, seed=seed)

    rows = []
    for ex in tqdm(examples, desc=f"MC {language}", unit="ex"):
        try:
            row = run_mc_example(wrapper, ex)
        except Exception as exc:
            logger.error("MC inference failed for id=%s: %s", ex["id"], exc)
            row = {
                "id": ex["id"],
                "input_text": ex["question"],
                "passage": ex["passage"],
                "prediction": "",
                "reference": ex["correct_letter"],
                "confidence": 0.0,
                "option_probs": {},
            }
        row["is_correct"] = int(row["prediction"] == row["reference"])
        rows.append(row)

    df = pd.DataFrame(rows)
    _warn_if_near_uniform(df, n_options=4, task="mc", language=language)
    cov = compute_coverage_features(df["input_text"].tolist(), wrapper.tokenizer, word_freq)
    for key in cov[0].keys():
        df[key] = [c[key] for c in cov]
    return df


def run_topic_task(
    wrapper: LLMWrapper,
    language: str,
    num_samples: Optional[int],
    mt_threshold: Optional[float],
    word_freq,
    seed: int = 42,
) -> pd.DataFrame:
    examples = load_task_data("topic", language, num_samples=num_samples, seed=seed)

    rows = []
    for ex in tqdm(examples, desc=f"Topic {language}", unit="ex"):
        try:
            row = run_topic_example(wrapper, ex)
        except Exception as exc:
            logger.error("Topic inference failed for id=%s: %s", ex["id"], exc)
            row = {
                "id": ex["id"],
                "input_text": ex["text"],
                "prediction": "",
                "reference": ex["correct_letter"],
                "category": ex["category"],
                "confidence": 0.0,
                "option_probs": {},
            }
        row["is_correct"] = int(row["prediction"] == row["reference"])
        rows.append(row)

    df = pd.DataFrame(rows)
    _warn_if_near_uniform(df, n_options=len(SIB200_CATEGORIES), task="topic", language=language)
    cov = compute_coverage_features(df["input_text"].tolist(), wrapper.tokenizer, word_freq)
    for key in cov[0].keys():
        df[key] = [c[key] for c in cov]
    return df


def _warn_if_near_uniform(df: pd.DataFrame, n_options: int, task: str, language: str) -> None:
    """Warn once per run if mean option confidence is near chance level.

    If the average max-probability over option tokens is close to 1/n_options,
    the model is not discriminating between choices and the confidence scores
    (and AUROC/ECE built on them) are uninformative. This catches formatting
    problems (e.g. option letters tokenizing unexpectedly) on small models.
    """
    if df.empty or "confidence" not in df.columns:
        return
    mean_conf = float(df["confidence"].mean())
    uniform = 1.0 / n_options
    if mean_conf < uniform * 1.5:
        logger.warning(
            "Near-uniform option confidence for task=%s lang=%s: mean=%.3f vs "
            "chance=%.3f. Option scoring may be degenerate; check tokenization "
            "and prompt formatting.",
            task, language, mean_conf, uniform,
        )


TASK_RUNNERS = {
    "mt": run_mt_task,
    "mc": run_mc_task,
    "topic": run_topic_task,
}


# ---------------------------------------------------------------------------
# Summary + report
# ---------------------------------------------------------------------------

def model_slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", model_id).strip("_")


def summarize(df: pd.DataFrame, task: str, language: str, model: str) -> Dict[str, Any]:
    n = len(df)
    if n == 0:
        return {}

    if task == "mt":
        perf = float(df["chrf"].mean())
    else:
        perf = float(df["is_correct"].mean())

    mean_conf = float(df["confidence"].mean())
    # Overconfidence gap: mean confidence minus empirical accuracy/pass-rate.
    # For MT we use pass-rate (is_correct) as the "accuracy" analogue.
    acc = float(df["is_correct"].mean())
    overconf_gap = mean_conf - acc

    auroc = compute_auroc(df["is_correct"].tolist(), df["confidence"].tolist())
    ece = compute_ece(df["is_correct"].tolist(), df["confidence"].tolist(), n_bins=10)
    mean_fertility = float(df["subword_fertility"].mean()) if "subword_fertility" in df else float("nan")

    return {
        "model": model,
        "task": task,
        "language": language,
        "n_samples": n,
        "accuracy_or_chrf": perf,
        "mean_confidence": mean_conf,
        "overconfidence_gap": overconf_gap,
        "auroc": auroc,
        "ece": ece,
        "mean_subword_fertility": mean_fertility,
    }


def build_summary(all_dfs: List[pd.DataFrame], meta: List[Dict[str, str]]) -> pd.DataFrame:
    rows = []
    for df, m in zip(all_dfs, meta):
        s = summarize(df, m["task"], m["language"], m["model"])
        if s:
            rows.append(s)
    return pd.DataFrame(rows)


def write_report(summary_df: pd.DataFrame, raw_dir: Path, out_path: Path) -> None:
    """Generate a human-readable REPORT.md."""
    lines = ["# Benchmark Report: Predicting AI Failure in Low-Resource Languages", ""]

    if summary_df.empty:
        lines.append("No results to report.")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        return

    # --- Overall summary table ---
    lines.append("## Summary Metrics")
    lines.append("")
    lines.append(summary_df.to_markdown(index=False, floatfmt=".4f"))
    lines.append("")

    # --- English control vs target languages ---
    lines.append("## English Control vs. Target Languages")
    lines.append("")
    for (model, task), group in summary_df.groupby(["model", "task"]):
        lines.append(f"### {model} — {task}")
        lines.append("")
        # group has one row per language; build a language -> score table.
        lang_scores = group.set_index("language")["accuracy_or_chrf"]
        table = pd.DataFrame({"score": lang_scores})
        for col in ["eng", "est", "azj", "kin"]:
            if col not in table.index:
                table.loc[col] = float("nan")
        table = table.loc[["eng", "est", "azj", "kin"]]
        lines.append(table.to_markdown(floatfmt=".4f"))
        lines.append("")

        # Highlight models matching "strong English, weak target" criteria.
        eng_val = float(table.loc["eng", "score"])
        target_mean = float(table.loc[["est", "azj", "kin"], "score"].mean())
        if not math.isnan(eng_val) and eng_val >= 0.6 and (eng_val - target_mean) >= 0.15:
            lines.append(
                f"**Flag:** `{model}` matches the 'strong English, weak target-language' "
                f"pattern (eng={eng_val:.3f}, target-mean={target_mean:.3f})."
            )
            lines.append("")

    # --- Failure examples ---
    lines.append("## High-Confidence Failure Examples (confidence > 0.70, wrong)")
    lines.append("")
    for csv_path in sorted(raw_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        if "is_correct" not in df.columns or "confidence" not in df.columns:
            continue
        failures = df[(df["confidence"] > 0.70) & (df["is_correct"] == 0)]
        if failures.empty:
            continue
        # Parse model/task/lang from filename: <model_slug>_<task>_<lang>.csv
        stem = csv_path.stem
        parts = stem.rsplit("_", 2)
        if len(parts) == 3:
            _, task, lang = parts
        else:
            task, lang = "?", "?"
        lines.append(f"### {stem} (task={task}, lang={lang})")
        lines.append("")
        for _, row in failures.head(5).iterrows():
            lines.append(f"- **id={row.get('id', '?')}** conf={row['confidence']:.3f}")
            lines.append(f"  - input: `{str(row.get('input_text', ''))[:200]}`")
            lines.append(f"  - prediction: `{str(row.get('prediction', ''))[:200]}`")
            lines.append(f"  - reference: `{str(row.get('reference', ''))[:200]}`")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="HF model ids to evaluate.")
    p.add_argument("--tasks", nargs="+", default=list(TASKS.keys()), choices=list(TASKS.keys()),
                   help="Tasks to run: mt, mc, topic.")
    p.add_argument("--languages", nargs="+", default=["eng", "est", "azj", "kin"],
                   choices=["eng", "est", "azj", "kin"],
                   help="Languages to evaluate (eng = control).")
    p.add_argument("--num_samples", type=str, default="100",
                   help="Samples per split. Integer, or 'all'/'None' for full split.")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for deterministic shuffling/stratified sampling.")
    p.add_argument("--output_dir", type=str, default="results", help="Output directory.")
    p.add_argument("--mt_threshold", type=float, default=25.0,
                   help="chrF++ threshold for MT pass/fail.")
    p.add_argument("--word_freq", type=str, default=None,
                   help="Optional JSON file {word: count} for unseen-word rate.")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"],
                   help="Model dtype.")
    p.add_argument("--max_new_tokens", type=int, default=256,
                   help="Max new tokens for MT generation.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Parse num_samples.
    if args.num_samples.lower() in ("all", "none", "null"):
        num_samples: Optional[int] = None
    else:
        num_samples = int(args.num_samples)

    dtype_map = {"bfloat16": torch.bfloat16,
                 "float16": torch.float16,
                 "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    out_dir = Path(args.output_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    word_freq = load_word_frequency(args.word_freq)

    all_dfs: List[pd.DataFrame] = []
    meta_rows: List[Dict[str, str]] = []

    for model_id in args.models:
        logger.info("=" * 80)
        logger.info("Loading model: %s", model_id)
        try:
            wrapper = LLMWrapper(model_id, dtype=dtype, max_new_tokens=args.max_new_tokens)
        except Exception as exc:
            logger.error("Failed to load model %s: %s. Skipping.", model_id, exc)
            continue

        slug = model_slug(model_id)

        for task in args.tasks:
            for lang in args.languages:
                logger.info("Running task=%s lang=%s model=%s", task, lang, model_id)
                try:
                    df = TASK_RUNNERS[task](
                        wrapper, lang, num_samples,
                        args.mt_threshold if task == "mt" else None,
                        word_freq,
                        seed=args.seed,
                    )
                except Exception as exc:
                    logger.error("Task %s/%s failed for %s: %s", task, lang, model_id, exc)
                    continue

                if df.empty:
                    logger.warning("No data for task=%s lang=%s; skipping.", task, lang)
                    continue

                csv_path = raw_dir / f"{slug}_{task}_{lang}.csv"
                df.to_csv(csv_path, index=False)
                logger.info("Saved %d rows -> %s", len(df), csv_path)

                all_dfs.append(df)
                meta_rows.append({"model": model_id, "task": task, "language": lang})

        # Free GPU memory before next model.
        del wrapper
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    # Summary table: merge with any existing summary so re-running a subset
    # of models/tasks does not wipe out earlier results. Rows are keyed by
    # (model, task, language); newer rows replace older ones.
    summary_df = build_summary(all_dfs, meta_rows)
    summary_path = out_dir / "summary_metrics.csv"
    if summary_path.exists():
        try:
            existing = pd.read_csv(summary_path)
            summary_df = pd.concat([existing, summary_df], ignore_index=True)
            summary_df = summary_df.drop_duplicates(
                subset=["model", "task", "language"], keep="last"
            ).reset_index(drop=True)
            logger.info("Merged with existing summary (%d prior rows).", len(existing))
        except Exception as exc:
            logger.warning("Could not merge existing summary (%s); overwriting.", exc)
    summary_df.to_csv(summary_path, index=False)
    logger.info("Saved summary -> %s", summary_path)

    # Report reflects ALL runs present in results/raw/ (failure examples are
    # collected by scanning the raw directory, not just this invocation).
    report_path = out_dir / "REPORT.md"
    write_report(summary_df, raw_dir, report_path)
    logger.info("Saved report -> %s", report_path)


if __name__ == "__main__":
    main()
