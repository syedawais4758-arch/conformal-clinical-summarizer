"""NLI cross-encoder that scores how well the source note supports each claim.

Base model: a Hugging Face NLI cross-encoder (default `cross-encoder/nli-deberta-v3-xsmall`),
optionally with a LoRA adapter fine-tuned on clinical hard negatives (see train.py).

A note is longer than one premise, so it is split into windows (sections /
sentence groups). A claim's support score is max over windows of P(entailment):
a claim needs only one supporting passage, but must not be contradicted.
score = max_w P(entail | w, claim) * (1 - max_w P(contradiction | w, claim))
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def split_windows(note: str, max_chars: int = 600) -> list[str]:
    """Section-aware windows; long sections fall back to sentence packing."""
    windows: list[str] = []
    for section in re.split(r"\n\s*\n", note.strip()):
        section = section.strip()
        if not section:
            continue
        if len(section) <= max_chars:
            windows.append(section)
            continue
        buf = ""
        for sent in re.split(r"(?<=[.;\n])\s+", section):
            if len(buf) + len(sent) > max_chars and buf:
                windows.append(buf.strip())
                buf = ""
            buf += " " + sent
        if buf.strip():
            windows.append(buf.strip())
    return windows


@dataclass
class ClaimScore:
    claim: str
    entailment: float
    contradiction: float
    score: float
    best_window: str


class NLIVerifier:
    def __init__(self, base_model: str, adapter_dir: str | None = None, device: str | None = None, batch_size: int = 32):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        model = AutoModelForSequenceClassification.from_pretrained(base_model)
        if adapter_dir and Path(adapter_dir).exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
        self.model = model.to(self.device).eval()
        label2id = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.ent_idx = label2id["entailment"]
        self.con_idx = label2id["contradiction"]
        self.batch_size = batch_size

    @torch.inference_mode()
    def _probs(self, premises: list[str], hypotheses: list[str]) -> torch.Tensor:
        out = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tokenizer(
                premises[i : i + self.batch_size], hypotheses[i : i + self.batch_size],
                truncation="only_first", max_length=384, padding=True, return_tensors="pt",
            ).to(self.device)
            out.append(self.model(**enc).logits.float().softmax(-1).cpu())
        return torch.cat(out) if out else torch.empty(0, 3)

    def score(self, source: str, claims: list[str]) -> list[ClaimScore]:
        windows = split_windows(source)
        if not claims or not windows:
            return []
        prem = [w for _ in claims for w in windows]
        hyp = [c for c in claims for _ in windows]
        probs = self._probs(prem, hyp).view(len(claims), len(windows), -1)
        ent, con = probs[..., self.ent_idx], probs[..., self.con_idx]
        results = []
        for i, c in enumerate(claims):
            e_max, j = ent[i].max(0)
            c_max = con[i].max()
            results.append(ClaimScore(
                claim=c, entailment=float(e_max), contradiction=float(c_max),
                score=float(e_max * (1 - c_max)), best_window=windows[int(j)],
            ))
        return results
