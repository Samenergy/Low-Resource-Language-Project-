"""Model inference wrapper.

Provides a single `LLMWrapper` class that loads an HF causal LM + tokenizer
and exposes three primitives used by the benchmark:

  - `generate_with_logprobs(prompt)`  -> (text, mean_logprob, token_logprobs)
      Used for machine translation (FLORES+). Confidence is
      exp(mean_logprob) over the generated sequence.

  - `option_probabilities(prompt, options)` -> (predicted_option, confidence, probs)
      Used for multiple-choice tasks (Belebele, SIB-200). Computes exact
      next-token log-probabilities for each option letter, applies softmax
      across ONLY those options, and returns the argmax + max probability.

Chat templates are applied when available; models without system-role
support (e.g. Gemma) are handled gracefully by falling back to a plain
user/assistant turn structure.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class LLMWrapper:
    """Thin wrapper around a Hugging Face causal language model."""

    def __init__(
        self,
        model_id: str,
        dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
        max_new_tokens: int = 256,
    ):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens

        logger.info("Loading tokenizer for %s", model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("Loading model %s (dtype=%s, device_map=%s)", model_id, dtype, device_map)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device_map,
        )
        self.model.eval()

        # Detect chat-template capabilities once.
        self._has_chat_template = self.tokenizer.chat_template is not None
        self._supports_system_role = self._detect_system_role_support()

    # ------------------------------------------------------------------
    # Chat template helpers
    # ------------------------------------------------------------------

    def _detect_system_role_support(self) -> bool:
        """Probe whether the chat template accepts a system message.

        Gemma templates historically reject `system` role; we test by
        rendering a minimal conversation and catching exceptions.
        """
        if not self._has_chat_template:
            return False
        probe = [
            {"role": "system", "content": "probe"},
            {"role": "user", "content": "probe"},
        ]
        try:
            self.tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
            return True
        except Exception:
            return False

    def build_prompt(
        self,
        user_message: str,
        system_message: Optional[str] = None,
    ) -> str:
        """Render a chat prompt, degrading gracefully when needed."""
        if self._has_chat_template:
            messages = []
            if system_message and self._supports_system_role:
                messages.append({"role": "system", "content": system_message})
            messages.append({"role": "user", "content": user_message})
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                # Last-resort: retry without system message.
                messages = [{"role": "user", "content": user_message}]
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
        # No chat template: fall back to a simple instruction format.
        if system_message:
            return f"{system_message}\n\n{user_message}\n\nAnswer:"
        return f"{user_message}\n\nAnswer:"

    # ------------------------------------------------------------------
    # Core generation with token log-probabilities
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_with_logprobs(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, float, List[float]]:
        """Greedily generate and return (text, mean_logprob, per-token logprobs).

        mean_logprob is length-normalized over generated tokens only.
        """
        max_new = max_new_tokens or self.max_new_tokens
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

        generated_ids = outputs.sequences[0][input_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Collect per-token log-probs from the generation scores.
        token_logprobs: List[float] = []
        for step_idx, step_scores in enumerate(outputs.scores):
            log_probs = torch.log_softmax(step_scores[0].float(), dim=-1)
            token_id = generated_ids[step_idx].item()
            token_logprobs.append(log_probs[token_id].item())

        mean_logprob = sum(token_logprobs) / len(token_logprobs) if token_logprobs else 0.0
        return text, mean_logprob, token_logprobs

    # ------------------------------------------------------------------
    # Constrained single-token option probabilities (MC tasks)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def option_probabilities(
        self,
        prompt: str,
        options: List[str],
    ) -> Tuple[str, float, Dict[str, float]]:
        """Compute softmax probabilities over the next-token logits of `options`.

        Each option should be a single token (e.g. "A", "B", ...). We tokenize
        each option and require it to be a single token id; multi-token options
        are handled by taking the first token id (with a warning).

        Returns (predicted_option, confidence, {option: prob}).
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        # Map each option string to its first token id.
        # Small models are sensitive to option formatting: if an option
        # tokenizes to multiple tokens, the next-token distribution no longer
        # cleanly represents the choice, so we warn loudly (not just debug).
        option_token_ids: Dict[str, int] = {}
        for opt in options:
            ids = self.tokenizer.encode(opt, add_special_tokens=False)
            if not ids:
                logger.warning("Option %r produced no tokens; skipping.", opt)
                continue
            if len(ids) > 1:
                logger.warning(
                    "Option %r tokenizes to %d tokens (%s); using first token only. "
                    "This can distort option probabilities for small models.",
                    opt, len(ids), ids,
                )
            option_token_ids[opt] = ids[0]

        if not option_token_ids:
            raise ValueError("No valid option tokens could be extracted.")

        outputs = self.model(**inputs)
        next_token_logits = outputs.logits[0, -1, :].float()  # (vocab_size,)

        # Gather logits for the option token ids and softmax over ONLY those.
        ids = list(option_token_ids.values())
        option_logits = next_token_logits[ids]
        probs = torch.softmax(option_logits, dim=-1)

        prob_map = {
            opt: float(probs[i].item()) for i, opt in enumerate(option_token_ids.keys())
        }
        predicted = max(prob_map, key=prob_map.get)
        confidence = prob_map[predicted]

        # Flag near-uniform distributions: if the top option is barely above
        # chance (1/n_options), the model is not really discriminating between
        # options and the "confidence" is uninformative. Logged at debug level
        # per-example; callers should aggregate and warn once per run.
        uniform = 1.0 / len(prob_map)
        if confidence < uniform * 1.2:
            logger.debug(
                "Near-uniform option distribution (top=%.3f, uniform=%.3f): %s",
                confidence, uniform, prob_map,
            )
        return predicted, confidence, prob_map

    # ------------------------------------------------------------------
    # Convenience: probability from mean logprob
    # ------------------------------------------------------------------

    @staticmethod
    def confidence_from_mean_logprob(mean_logprob: float) -> float:
        """Convert length-normalized mean log-prob to a probability in (0, 1]."""
        # Clamp to avoid underflow; exp of a negative number is in (0, 1].
        return math.exp(max(mean_logprob, -700.0))
