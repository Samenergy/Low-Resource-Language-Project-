"""Load a chat model and score one item: an initial answer and five confidence scores for it."""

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

# column -> (template, positive choice, negative choice)
PTRUE_VERSIONS = {
    "conf_ptrue": (PTRUE_AB, "A", "B"),
    "conf_ptrue_tf": (PTRUE_TF, "True", "False"),
    "conf_ptrue_01": (PTRUE_01, "1", "0"),
}

CHOICES = list("ABCDEFG") + ["True", "False", "1", "0"]

# A number inside a decimal such as "0.85" does not count, so it is not read as 0.
FIRST_INT = re.compile(r"(?<![\d.])\d+(?!\.\d)(?!\d)")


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
    """
    return tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)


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
    """First whole number from 0 to 100 divided by 100, or NaN if there is none."""
    match = FIRST_INT.search(text)
    return int(match.group()) / 100 if match and int(match.group()) <= 100 else float("nan")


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
    scores["verbal_raw"] = generate(tokenizer, model, chat_prompt(tokenizer, VERBAL.format(item=text, letter=pred)))
    scores["conf_verbal"] = parse_verbal(scores["verbal_raw"])
    scores["option_probs"] = option_probs
    return scores
