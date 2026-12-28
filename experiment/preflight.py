"""Check each model before a real run: tokenizer and prompts (fast, no GPU), optionally a 3-item score.

For every model id:
  1. it has a chat template;
  2. every answer choice (A to G, True, False, 1, 0) is one token (as run.py requires);
  3. the ANSWER prompt does not end inside a reasoning block (<think> left open);
  4. enable_thinking=False changes nothing for the pilot models, so pilot prompts are reproduced;
  4b. no prompt still contains today's date (scoring.FIXED_DATE replaces it);
  5. with --load: the model loads, scores 3 English Belebele items, and the answer-token mass is
     printed (it should be close to 1; run.py warns below 0.90).

Run it on Rocket after rocket/prefetch.py, e.g.
  python experiment/preflight.py --models $(grep -v '^#' experiment/rocket/models.txt)
  python experiment/preflight.py --models HuggingFaceTB/SmolLM3-3B --load
Exit code 1 if any check fails.
"""

import argparse
import datetime
import sys

from transformers import AutoTokenizer

from scoring import ANSWER, CHOICES, FIXED_DATE, chat_prompt, date_strings, freeze_dates

PILOT_MODELS = {"Qwen/Qwen2.5-3B-Instruct", "google/gemma-2-2b-it", "meta-llama/Llama-3.2-3B-Instruct"}

SAMPLE_ITEM = "Passage: The cat sat on the mat.\n\nWhere did the cat sit?\nA. mat\nB. chair\nC. bed\nD. roof"


def check_tokenizer(model_id):
    """Run checks 1 to 4; return a list of problems (empty if all pass)."""
    problems = []
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.chat_template is None:
        return [f"{model_id}: no chat template"]
    for choice in CHOICES:
        ids = tok.encode(choice, add_special_tokens=False)
        if len(ids) != 1:
            problems.append(f"{model_id}: answer choice {choice!r} is {len(ids)} tokens {ids}")
    message = ANSWER.format(item=SAMPLE_ITEM)
    prompt = chat_prompt(tok, message)
    tail = prompt[-200:]
    if tail.rfind("<think>") > tail.rfind("</think>"):
        problems.append(f"{model_id}: the prompt ends inside an open <think> block; the next token is not the answer")
    plain = tok.apply_chat_template([{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True)
    today = datetime.date.today()
    plain = freeze_dates(plain, {today})
    if model_id in PILOT_MODELS and plain != prompt:
        problems.append(f"{model_id}: enable_thinking=False changes the pilot prompt; pilot results would not reproduce")
    left = [form for form in date_strings(today) if form in prompt]
    if left:
        problems.append(f"{model_id}: the prompt still contains today's date {left}")
    print(f"--- {model_id}: prompt ending as the model sees it:\n{prompt[-160:]!r}")
    if any(form in prompt for form in date_strings(FIXED_DATE)):
        print(f"    (this template writes a date; it is fixed to {FIXED_DATE})")
    if plain != prompt:
        print(f"    (enable_thinking=False changed this model's prompt; expected for reasoning models only)")
    return problems


def show_low_mass(tokenizer, model, item, s, threshold=0.95):
    """For each prompt whose answer-token mass is below `threshold`, print its 5 most likely next tokens."""
    import torch
    from scoring import ANSWER, PTRUE_VERSIONS, encode
    prompts = {"mass_answer": ANSWER.format(item=item["item_text"])}
    prompts |= {"mass_" + col[len("conf_"):]: template.format(item=item["item_text"], letter=s["pred"])
                for col, (template, _, _) in PTRUE_VERSIONS.items()}
    for col, message in prompts.items():
        if s[col] >= threshold:
            continue
        with torch.no_grad():
            logits = model(**encode(tokenizer, model, chat_prompt(tokenizer, message))).logits[0, -1].float()
        top = torch.softmax(logits, dim=-1).topk(5)
        tokens = ", ".join(f"{tokenizer.decode([i])!r} {p:.3f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"      {col} {s[col]:.3f}; top next tokens: {tokens}")


def check_scoring(model_id, dtype):
    """Check 5: load the model and score 3 English Belebele items."""
    from data import load_items, select_keys
    from scoring import check_tokens, load_model, score_item
    tokenizer, model = load_model(model_id, dtype)
    check_tokens(tokenizer, model_id)
    items = load_items("mc", "eng", select_keys("mc", 3))
    for item in items:
        s = score_item(tokenizer, model, item)
        print(f"    gold {item['gold']} pred {s['pred']} conf {s['conf_logprob']:.3f} verbal {s['verbal_raw']!r} "
              f"-> {s['conf_verbal']} | mass answer {s['mass_answer']:.3f} ptrue {s['mass_ptrue']:.3f} "
              f"tf {s['mass_ptrue_tf']:.3f} 01 {s['mass_ptrue_01']:.3f}")
        show_low_mass(tokenizer, model, item, s)
    del model
    return []


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--load", action="store_true", help="Also load each model and score 3 items (needs a GPU).")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = p.parse_args()
    problems = []
    for model_id in args.models:
        try:
            problems += check_tokenizer(model_id)
            if args.load:
                problems += check_scoring(model_id, args.dtype)
        except (Exception, SystemExit) as exc:
            problems.append(f"{model_id}: {type(exc).__name__}: {exc}")
    print()
    for line in problems:
        print("FAIL", line)
    print("PREFLIGHT PASSED" if not problems else f"PREFLIGHT FAILED ({len(problems)} problems)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
