"""LoRA fine-tuning of an NLI cross-encoder on clinical hard negatives.

General-domain NLI models are weak exactly where clinical summaries fail: a dose
of 500 vs 1000 mg, "denies" vs "reports", left vs right. We adapt the base
model with PEFT/LoRA on synthetic (note, claim) pairs whose negatives are those
corruptions, and report per-error-type detection before/after.

    python -m app.train --base cross-encoder/nli-deberta-v3-xsmall --out artifacts/nli-lora
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from ..data.synth import make_dataset
from .verifier import NLIVerifier, split_windows

STOP = set(["the", "a", "an", "of", "to", "is", "was", "with", "has", "have", "patient", "takes", "include", "includes", "current", "medications", "history", "at"])


def _evidence_window(windows: list[str], claim: str) -> int:
    toks = {t for t in re.findall(r"[a-z0-9.]+", claim.lower()) if t not in STOP}
    overlap = [len(toks & set(re.findall(r"[a-z0-9.]+", w.lower()))) for w in windows]
    return int(np.argmax(overlap))


def build_pairs(examples, rng: random.Random, label2id: dict[str, int]):
    """(premise, hypothesis, label) at window level - the same granularity the verifier scores at inference."""
    pairs = []
    for ex in examples:
        windows = split_windows(ex.note)
        for c in ex.claims:
            j = _evidence_window(windows, c.text)
            pairs.append((windows[j], c.text, label2id[c.nli]))
            if c.label == 1:  # an unrelated section neither entails nor contradicts
                others = [w for k, w in enumerate(windows) if k != j and not w.startswith("ASSESSMENT")]
                if others:
                    pairs.append((rng.choice(others), c.text, label2id["neutral"]))
    rng.shuffle(pairs)
    return pairs


def evaluate(verifier: NLIVerifier, examples) -> dict:
    y, s, types = [], [], []
    for ex in examples:
        scores = verifier.score(ex.note, [c.text for c in ex.claims])
        for c, sc in zip(ex.claims, scores):
            y.append(c.label)
            s.append(sc.score)
            types.append(c.error_type or "supported")
    y, s = np.array(y), np.array(s)
    per_type = defaultdict(list)
    for t, sc in zip(types, s):
        per_type[t].append(sc < 0.5)  # flagged as unsupported at the default operating point
    return {
        "auroc": float(roc_auc_score(y, s)),
        "flag_rate_by_type": {t: float(np.mean(v)) for t, v in sorted(per_type.items())},
        "n_claims": int(len(y)),
    }


def train(base: str, out: str, n_train: int = 1200, n_eval: int = 150, epochs: int = 2,
          lr: float = 3e-4, batch_size: int = 16, rank: int = 16, seed: int = 13) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base)
    label2id = {k.lower(): v for k, v in model.config.label2id.items()}

    train_ex = make_dataset(n_train, seed=seed)
    eval_ex = make_dataset(n_eval, seed=seed + 1000)

    baseline = NLIVerifier(base)
    before = evaluate(baseline, eval_ex)
    del baseline

    lora = LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
        target_modules=["query_proj", "key_proj", "value_proj", "dense"],
        modules_to_save=["classifier"], task_type="SEQ_CLS",
    )
    model = get_peft_model(model, lora).to(device)
    trainable, total = model.get_nb_trainable_parameters()

    pairs = build_pairs(train_ex, rng, label2id)

    def collate(batch):
        p, h, y = zip(*batch)
        enc = tok(list(p), list(h), truncation="only_first", max_length=256, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(y)
        return enc

    loader = DataLoader(pairs, batch_size=batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steps = epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    model.train()
    t0, losses = time.time(), []
    for epoch in range(epochs):
        for step, batch in enumerate(loader):
            # bf16 autocast only on GPU: on CPUs without AVX512-BF16/AMX it is ~20x slower than fp32
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {np.mean(losses[-50:]):.4f}", flush=True)

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    after = evaluate(NLIVerifier(base, adapter_dir=str(out_dir)), eval_ex)
    report = {
        "base_model": base, "lora_rank": rank, "trainable_params": trainable, "total_params": total,
        "train_pairs": len(pairs), "epochs": epochs, "train_seconds": round(time.time() - t0, 1),
        "final_loss": float(np.mean(losses[-50:])), "before": before, "after": after,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    _log_mlflow(report)
    return report


def _log_mlflow(report: dict) -> None:
    try:
        import mlflow
    except ImportError:
        return
    with mlflow.start_run(run_name="nli-lora"):
        mlflow.log_params({k: report[k] for k in ("base_model", "lora_rank", "epochs", "train_pairs")})
        mlflow.log_metrics({"auroc_before": report["before"]["auroc"], "auroc_after": report["after"]["auroc"],
                            "final_loss": report["final_loss"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="cross-encoder/nli-deberta-v3-xsmall")
    ap.add_argument("--out", default="artifacts/nli-lora")
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--rank", type=int, default=16)
    a = ap.parse_args()
    print(json.dumps(train(a.base, a.out, n_train=a.n_train, epochs=a.epochs, rank=a.rank), indent=2))
