"""MedGemma wrapper used by all three lanes.

- generate():  free text with greedy decoding (report lane).
- yes_no():    probability of yes vs no at the first generated token
               (question lane with an image, report-reading lane without one).

Requires transformers >= 4.56 (for the `dtype` argument) and access to the gated model on Hugging Face
(accept the licence on the model page, then `huggingface-cli login`).
"""
from __future__ import annotations

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# Every surface form of the answer we count at the first token. Variants that the
# tokenizer splits into several tokens are dropped and reported in `skipped`.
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

        tok = self.processor.tokenizer
        self.yes_ids, skipped_yes = _single_token_ids(tok, YES_VARIANTS)
        self.no_ids, skipped_no = _single_token_ids(tok, NO_VARIANTS)
        self.skipped_variants = skipped_yes + skipped_no
        if not self.yes_ids or not self.no_ids:
            raise RuntimeError("No single-token yes/no variants found for this tokenizer.")

    def _inputs(self, prompt: str, image: Image.Image | None):
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.append({"type": "image", "image": image})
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
        yesno_mass = p_yes + p_no is the parseability check (pilot gate: > 0.8).
        greedy_tokens > 0 also decodes a short greedy answer as a secondary check.
        """
        inputs = self._inputs(question, image)
        logits = self.model(**inputs).logits[0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        p_yes = probs[self.yes_ids].sum().item()
        p_no = probs[self.no_ids].sum().item()
        mass = p_yes + p_no
        result = {
            "p_yes": p_yes,
            "p_no": p_no,
            "yesno_mass": mass,
            "p_yes_norm": p_yes / mass if mass > 0 else float("nan"),
            "top_token": self.processor.tokenizer.decode([int(probs.argmax())]),
        }
        if greedy_tokens:
            result["greedy_text"] = self.generate(question, image, max_new_tokens=greedy_tokens)
        return result


def load_image(path) -> Image.Image:
    """Load an X-ray as RGB (OpenI PNGs are greyscale)."""
    return Image.open(path).convert("RGB")


def blank_like(image: Image.Image, grey: int = 128) -> Image.Image:
    """Uniform grey image at the same resolution (blank-image baseline)."""
    return Image.new("RGB", image.size, (grey, grey, grey))
