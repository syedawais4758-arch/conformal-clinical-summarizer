"""Summary generators whose output the safety layer audits.

- HFSummarizer: any Hugging Face chat model (default Qwen/Qwen2.5-0.5B-Instruct),
  run locally with the tokenizer's chat template. Small instruct models
  hallucinate often on clinical text, which is the point: they exercise the filter.
- ClaudeSummarizer: Anthropic API, when credentials are present.
"""
from __future__ import annotations

import os

import torch

SYSTEM = (
    "You are a clinical documentation assistant. Summarize the note in 4-8 short declarative "
    "sentences covering active problems, medications with dose and frequency, allergies, key labs "
    "and pertinent positives/negatives. Use only facts stated in the note."
)


class HFSummarizer:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def summarize(self, note: str, max_new_tokens: int = 220, temperature: float = 0.0) -> str:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": note}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(self.device)
        gen = self.model.generate(
            **ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None, top_p=None, top_k=None,
            pad_token_id=self.tok.eos_token_id,
        )
        return self.tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class ClaudeSummarizer:
    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model

    def summarize(self, note: str, max_new_tokens: int = 2000, temperature: float = 0.0) -> str:
        resp = self.client.messages.create(
            model=self.model, max_tokens=max_new_tokens, system=SYSTEM,
            output_config={"effort": "low"}, messages=[{"role": "user", "content": note}],
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("model declined to summarize")
        return "".join(b.text for b in resp.content if b.type == "text").strip()


def build_summarizer(kind: str | None = None):
    kind = kind or os.getenv("SUMMARIZER", "hf")
    if kind == "claude":
        return ClaudeSummarizer(os.getenv("CLAUDE_MODEL", "claude-opus-5-5"))
    return HFSummarizer(os.getenv("SUMMARIZER_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
