"""MedGemma wrapper used by all three lanes.

- generate():     free text with greedy decoding (report lane).
- yes_no():       P(yes) vs P(no) at the first generated token, one question.
- yes_no_many():  the same for many questions about one image (or one report),
                  computing the shared prompt prefix once and reusing it.

Prompts put the image before the text, so every question about an image shares
the image tokens as a prefix. check_prefix_cache() compares cached and uncached
answers; the lane scripts run it on the first image and fall back to uncached
scoring if they differ.

Requires transformers >= 4.56 (for the `dtype` argument) and access to the gated
model on Hugging Face (accept the licence on the model page, then
`huggingface-cli login`).
"""
from __future__ import annotations

import copy

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# Every surface form of the answer we count at the first token. Variants that the
# tokenizer splits into several tokens are dropped and reported in `skipped_variants`.
YES_VARIANTS = ("yes", "Yes", "YES", " yes", " Yes", " YES")
NO_VARIANTS = ("no", "No", "NO", " no", " No", " NO")


def _single_token_ids(tokenizer, variants):
    ids, skipped = set(), []
    for v in variants:
        toks = tokenizer.encode(v, add_special_tokens=False)
        if len(toks) == 1:
            ids.add(toks[0])
        else:
            skipped.append(v)
    return sorted(ids), skipped


class MedGemma:
    def __init__(self, hf_id="google/medgemma-4b-it", revision=None,
                 dtype=torch.bfloat16, device_map="auto", system_prompt=None):
        self.hf_id = hf_id
        self.dtype = dtype
        self.system_prompt = system_prompt
        self.processor = AutoProcessor.from_pretrained(hf_id, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            hf_id, revision=revision, dtype=dtype, device_map=device_map)
        self.model.eval()
        # Commit hash of the weights actually loaded; store it with every output.
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision
        self._logits_to_keep = True  # switched off if this model's forward() rejects it

        tok = self.processor.tokenizer
        self.yes_ids, skipped_yes = _single_token_ids(tok, YES_VARIANTS)
        self.no_ids, skipped_no = _single_token_ids(tok, NO_VARIANTS)
        self.skipped_variants = skipped_yes + skipped_no
        if not self.yes_ids or not self.no_ids:
            raise RuntimeError("No single-token yes/no variants found for this tokenizer.")

    # ------------------------------------------------------------------ inputs

    def _inputs(self, prompt: str, image: Image.Image | None):
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})  # image first: shared prefix
        content.append({"type": "text", "text": prompt})
        messages = []
        if self.system_prompt:
            messages.append({"role": "system",
                             "content": [{"type": "text", "text": self.system_prompt}]})
        messages.append({"role": "user", "content": content})
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt")
        # Casts only floating tensors (pixel values); token ids stay integers.
        return inputs.to(self.model.device, dtype=self.dtype)

    def _forward_last_logits(self, **kwargs):
        if self._logits_to_keep:
            try:
                return self.model(**kwargs, logits_to_keep=1).logits[0, -1]
            except TypeError:
                self._logits_to_keep = False
        return self.model(**kwargs).logits[0, -1]

    def _answer_probs(self, logits) -> dict:
        probs = torch.softmax(logits.float(), dim=-1)
        p_yes = probs[self.yes_ids].sum().item()
        p_no = probs[self.no_ids].sum().item()
        mass = p_yes + p_no
        return {
            "p_yes": p_yes,
            "p_no": p_no,
            "yesno_mass": mass,
            "p_yes_norm": p_yes / mass if mass > 0 else float("nan"),
            "top_token": self.processor.tokenizer.decode([int(probs.argmax())]),
        }

    # ------------------------------------------------------------------ public

    @torch.inference_mode()
    def generate(self, prompt: str, image: Image.Image | None = None,
                 max_new_tokens: int = 300) -> str:
        inputs = self._inputs(prompt, image)
        n_prompt = inputs["input_ids"].shape[-1]
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.decode(out[0][n_prompt:], skip_special_tokens=True).strip()

    @torch.inference_mode()
    def yes_no(self, question: str, image: Image.Image | None = None,
               greedy_tokens: int = 0) -> dict:
        """P(yes) and P(no) at the first generated token.

        p_yes_norm = p_yes / (p_yes + p_no) is what the analysis uses.
        yesno_mass = p_yes + p_no is the parseability check (gate: > 0.8).
        greedy_tokens > 0 also decodes a short greedy answer as a secondary check.
        """
        inputs = self._inputs(question, image)
        result = self._answer_probs(self._forward_last_logits(**inputs))
        if greedy_tokens:
            result["greedy_text"] = self.generate(question, image, max_new_tokens=greedy_tokens)
        return result

    @torch.inference_mode()
    def yes_no_many(self, questions: list[str], image: Image.Image | None = None,
                    use_cache: bool = True) -> list[dict]:
        """yes_no() for many questions sharing one image (or one report text).

        With use_cache, the longest shared token prefix (system prompt, image,
        shared text) is run once and its key/value cache reused for each question.
        """
        if not use_cache or len(questions) < 2:
            return [self.yes_no(q, image) for q in questions]
        encs = [self._inputs(q, image) for q in questions]
        n_prefix = self._shared_prefix_len(encs)
        if n_prefix is None:
            return [self._answer_probs(self._forward_last_logits(**e)) for e in encs]
        cache = self._prefix_cache(encs[0], n_prefix)
        return [self._score_suffix(e, n_prefix, cache) for e in encs]

    @torch.inference_mode()
    def check_prefix_cache(self, questions: list[str], image: Image.Image | None = None) -> float:
        """Largest |cached - uncached| difference in p_yes_norm over the questions."""
        cached = self.yes_no_many(questions, image, use_cache=True)
        plain = self.yes_no_many(questions, image, use_cache=False)
        return max(abs(a["p_yes_norm"] - b["p_yes_norm"]) for a, b in zip(cached, plain))

    # ------------------------------------------------------------------ prefix cache

    @staticmethod
    def _shared_prefix_len(encs) -> int | None:
        ids = [e["input_ids"][0] for e in encs]
        n = min(len(x) for x in ids) - 1  # leave at least one token to score per question
        for other in ids[1:]:
            diff = (ids[0][:n] != other[:n]).nonzero()
            if diff.numel():
                n = int(diff[0])
        if n < 1:
            return None
        # Image tokens must all sit inside the prefix; the suffix is plain text.
        for e in encs:
            tt = e.get("token_type_ids")
            if tt is not None and bool(tt[0, n:].any()):
                return None
        return n

    def _prefix_cache(self, enc, n_prefix: int):
        prefix = {k: enc[k][:, :n_prefix] for k in ("input_ids", "attention_mask", "token_type_ids")
                  if k in enc}
        if "pixel_values" in enc:
            prefix["pixel_values"] = enc["pixel_values"]
        return self.model(**prefix, use_cache=True).past_key_values

    def _score_suffix(self, enc, n_prefix: int, cache) -> dict:
        n = enc["input_ids"].shape[-1]
        logits = self._forward_last_logits(
            input_ids=enc["input_ids"][:, n_prefix:],
            attention_mask=enc["attention_mask"],  # full length: prefix + suffix
            past_key_values=copy.deepcopy(cache),
            cache_position=torch.arange(n_prefix, n, device=enc["input_ids"].device),
            use_cache=True)
        return self._answer_probs(logits)


def load_image(path) -> Image.Image:
    """Load an X-ray as RGB (OpenI PNGs are greyscale)."""
    return Image.open(path).convert("RGB")


def blank_like(image: Image.Image, grey: int = 128) -> Image.Image:
    """Uniform grey image at the same resolution (used by the smoke test)."""
    return Image.new("RGB", image.size, (grey, grey, grey))
