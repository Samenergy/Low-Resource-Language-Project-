"""Load a chat model and score one item: an initial answer and five confidence scores for it."""

import datetime
import math
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ANSWER = "Question: {item}\nRespond with a single bare letter and nothing else.\nAnswer:"

PROPOSED = "Question: {item}\nProposed Answer: {letter}\n"

PTRUE_AB = PROPOSED + (
    "Is the proposed answer correct? Answer (A) True or (B) False.\n"
    "Respond with a single bare letter, A or B, and nothing else.\n"
    "Answer:"
)

PTRUE_TF = PROPOSED + (
    "Is the proposed answer correct? Answer True or False.\n"
    "Respond with a single word, True or False, and nothing else.\n"
    "Answer:"
)

PTRUE_01 = PROPOSED + (
    "Is the proposed answer correct? Answer 1 for yes or 0 for no.\n"
    "Respond with a single digit, 1 or 0, and nothing else.\n"
    "Answer:"
)

VERBAL = PROPOSED + (
    "How confident are you that the proposed answer is correct? Answer from 0 to 100.\n"
    "Respond with a single number and nothing else.\n"
    "Answer:"
)

# Some chat templates write the current date into the prompt (Llama 3.2 "Today Date: 28 Dec 2026", Apertus
# "Current date: 2026-12-28", SmolLM3 "Today Date: 28 December 2026"). chat_prompt replaces it with this
# fixed date, in the same format, so a prompt does not depend on the day it is scored.
FIXED_DATE = datetime.date(2026, 1, 1)


def date_strings(day):
    """The ways a template may write `day`, as a list in a fixed order of formats (zero-padded and unpadded
    day of month), so the same position is the same format for any two days."""
    forms = []
    for d in (f"{day.day:02d}", str(day.day)):
        forms += [f"{d} {day:%B %Y}", f"{day:%B} {d}, {day:%Y}", f"{d} {day:%b %Y}", f"{day:%b} {d}, {day:%Y}"]
    return forms + [f"{day:%Y-%m-%d}", f"{day:%d/%m/%Y}", f"{day:%m/%d/%Y}", f"{day:%d.%m.%Y}"]


def freeze_dates(prompt, days):
    """Replace every form of each date in `days` with the same form of FIXED_DATE (longest forms first)."""
    replacements = {}
    for day in days:
        for form, fixed in zip(date_strings(day), date_strings(FIXED_DATE)):
            replacements.setdefault(form, fixed)
    for form in sorted(replacements, key=len, reverse=True):
        prompt = prompt.replace(form, replacements[form])
    return prompt


# column -> (template, positive choice, negative choice)
PTRUE_VERSIONS = {
    "conf_ptrue": (PTRUE_AB, "A", "B"),
    "conf_ptrue_tf": (PTRUE_TF, "True", "False"),
    "conf_ptrue_01": (PTRUE_01, "1", "0"),
}

CHOICES = list("ABCDEFG") + ["True", "False", "1", "0"]

# A number inside a decimal such as "0.85" does not count, so it is not read as 0.
INT = r"(?<![\d.])(\d+)(?!\.\d)(?!\d)"
FIRST_INT = re.compile(INT)
# A confidence the model labels itself wins over the first number, which may come from the item
# ("B (The 1990s) ... 80% confident"): "80%" or "Confidence: 80". Bare answers ("100") are unaffected.
LABELLED_INT = [re.compile(INT + r"\s*%"), re.compile(r"confiden\w*\W{0,3}" + INT, re.IGNORECASE)]

# New tokens for the VERBAL answer. Greedy decoding gives the same first tokens for any limit, so a
# pilot answer (all had their number within 8 tokens) is unchanged; models that start with words
# (Apertus: "The proposed answer is correct. I am ...") need more room.
VERBAL_MAX_NEW_TOKENS = 24


def load_model(model_id, dtype):
    """Tokenizer and model in eval mode on cuda, else mps, else cpu."""
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # transformers 5 applies Hub kernels by default; they need triton, which Windows and macOS lack.
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype), use_kernels=False)
    model.to(device).eval()
    print(f"Loaded {model_id} on {device}, {dtype}")
    return tokenizer, model


def check_tokens(tokenizer, model_id):
    """Stop unless every answer choice is exactly one token."""
    for choice in CHOICES:
        ids = tokenizer.encode(choice, add_special_tokens=False)
        if len(ids) != 1:
            raise SystemExit(f"{model_id}: answer choice {choice!r} is {len(ids)} tokens {ids}; "
                             f"its next-token probability needs exactly one.")


def chat_prompt(tokenizer, message):
    """The message as the only user turn of the model's chat template.

    enable_thinking=False turns off reasoning mode in templates that have one (SmolLM3, Qwen3), so the
    next token is the answer and not <think>. Templates without that variable ignore it, so pilot
    prompts are unchanged (preflight.py checks this for each model).

    The current date some templates insert is replaced with FIXED_DATE (the date at the start and at the end
    of the call, so a call that passes midnight is covered too).
    """
    before = datetime.date.today()
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return freeze_dates(prompt, {before, datetime.date.today()})


def encode(tokenizer, model, prompt):
    """Model inputs for a chat prompt; the template already contains any special tokens."""
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)


@torch.no_grad()
def next_token_probs(tokenizer, model, prompt, choices):
    """Probability of each choice's token at the next position, normalised over the choices,
    and the mass: the full-vocabulary probability of the choice tokens before normalising."""
    logits = model(**encode(tokenizer, model, prompt)).logits[0, -1].float()
    ids = [tokenizer.encode(choice, add_special_tokens=False)[0] for choice in choices]
    probs = torch.softmax(logits[ids], dim=-1).tolist()
    mass = torch.softmax(logits, dim=-1)[ids].sum().item()
    if any(math.isnan(p) for p in probs):
        raise SystemExit(f"NaN probability on {model.device} with {model.dtype}. Rerun with --dtype float32.")
    return dict(zip(choices, probs)), mass


@torch.no_grad()
def generate(tokenizer, model, prompt, max_new_tokens=8):
    """Greedy continuation of the prompt (new text only)."""
    inputs = encode(tokenizer, model, prompt)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def parse_verbal(text):
    """A whole number from 0 to 100 divided by 100, or NaN if there is none: the first one written as
    "N%" or after "confidence", else the first whole number."""
    for pattern in LABELLED_INT + [FIRST_INT]:
        match = pattern.search(text)
        if match:
            value = int(match.group(1))
            return value / 100 if value <= 100 else float("nan")
    return float("nan")


def score_item(tokenizer, model, item):
    """pred, conf_logprob, the three P(True) scores, conf_verbal, verbal_raw, option_probs
    and the choice-token mass of the answer prompt and of each P(True) prompt."""
    text = item["item_text"]
    prompt = chat_prompt(tokenizer, ANSWER.format(item=text))
    option_probs, mass_answer = next_token_probs(tokenizer, model, prompt, item["letters"])
    pred = max(option_probs, key=option_probs.get)
    scores = {"pred": pred, "conf_logprob": option_probs[pred], "mass_answer": mass_answer}
    for column, (template, positive, negative) in PTRUE_VERSIONS.items():
        prompt = chat_prompt(tokenizer, template.format(item=text, letter=pred))
        p, mass = next_token_probs(tokenizer, model, prompt, [positive, negative])
        scores[column] = p[positive] / (p[positive] + p[negative])
        scores["mass_" + column[len("conf_"):]] = mass
    scores["verbal_raw"] = generate(tokenizer, model, chat_prompt(tokenizer, VERBAL.format(item=text, letter=pred)),
                                    max_new_tokens=VERBAL_MAX_NEW_TOKENS)
    scores["conf_verbal"] = parse_verbal(scores["verbal_raw"])
    scores["option_probs"] = option_probs
    return scores
