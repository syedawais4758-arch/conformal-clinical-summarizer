"""Safety layer: decompose -> categorize -> verify -> conformal filter -> omission check -> drift."""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from .claims.categorize import categorize
from .claims.decompose import decompose
from .conformal.core import Calibration, calibrate, validity_experiment
from .conformal.mondrian import MondrianCalibration, group_risk, mondrian_crc
from .data.synth import make_dataset
from .models.verifier import ClaimScore
from .monitoring import metrics as M
from .monitoring.drift import ExchangeabilityMonitor


class Scorer(Protocol):
    def score(self, source: str, claims: list[str]) -> list[ClaimScore]: ...


_SALIENT_SECTIONS = {"MEDICATIONS": "The patient takes {}.", "ALLERGIES": "The patient is allergic to {}."}


def salient_facts(note: str) -> list[str]:
    """Facts a summary must not drop: active medications and allergies."""
    facts = []
    for block in re.split(r"\n\s*\n", note):
        head, _, body = block.partition("\n")
        tmpl = _SALIENT_SECTIONS.get(head.strip().rstrip(":").upper())
        if not tmpl:
            continue
        if body.lstrip().startswith(("-", "•")):
            items = [ln.lstrip("-• ").strip() for ln in body.splitlines()]
        else:
            items = [x.strip() for x in body.rstrip(".").split(",")]
        facts += [tmpl.format(i.rstrip(".")) for i in items if i]
    return facts


class SafetyLayer:
    def __init__(self, scorer: Scorer, calibration: Calibration | None = None,
                 mondrian: MondrianCalibration | None = None, monitor: ExchangeabilityMonitor | None = None):
        self.scorer = scorer
        self.calibration = calibration
        self.mondrian = mondrian
        self.monitor = monitor

    def threshold(self, category: str) -> float:
        if self.mondrian:
            return self.mondrian.threshold(category)
        return self.calibration.lam if self.calibration else 0.5

    # ---------------------------------------------------------------- inference
    def verify(self, source: str, summary: str, check_omissions: bool = True) -> dict:
        t0 = time.perf_counter()
        claims = decompose(summary)
        cats = [categorize(c) for c in claims]
        scored = self.scorer.score(source, claims)
        rows, kept = [], []
        for s, cat in zip(scored, cats):
            lam = self.threshold(cat)
            keep = s.score >= lam
            rows.append({**asdict(s), "category": cat, "threshold": lam, "kept": keep})
            M.CLAIMS_SCORED.labels(cat).inc()
            M.SUPPORT_SCORE.observe(s.score)
            if keep:
                kept.append(s.claim)
            else:
                M.CLAIMS_FLAGGED.labels(cat).inc()
            if self.monitor:
                st = self.monitor.update(s.score)
                M.DRIFT_LOG_MARTINGALE.set(st.log_martingale)
                M.DRIFT_ALARM.set(int(st.alarm))
        out = {
            "guarantee": self.guarantee_text(),
            "claims": rows,
            "safe_summary": " ".join(kept),
            "n_claims": len(rows),
            "n_flagged": len(rows) - len(kept),
        }
        if check_omissions:
            facts = salient_facts(source)
            cover = self.scorer.score(summary, facts) if facts and summary.strip() else []
            out["omissions"] = [c.claim for c in cover if c.entailment < 0.5]
            M.OMISSIONS.inc(len(out["omissions"]))
        if self.monitor:
            out["drift"] = asdict(self.monitor.state())
        M.VERIFY_LATENCY.observe(time.perf_counter() - t0)
        return out

    def guarantee_text(self) -> str | None:
        c = self.calibration
        if not c or not c.feasible:
            return None
        if self.mondrian:
            return f"Per-category E[hallucinated kept / claims] <= {c.alpha} (Mondrian CRC, n={c.n_calibration})"
        if c.method == "crc":
            return f"E[hallucinated claims kept / claims] <= {c.alpha} (CRC, n={c.n_calibration})"
        return f"P(FDR of kept claims <= {c.alpha}) >= {1 - c.delta} (LTT, n={c.n_calibration})"

    # -------------------------------------------------------------- calibration
    def score_examples(self, examples):
        scores, labels, groups = [], [], []
        for ex in examples:
            texts = [c.text for c in ex.claims]
            res = self.scorer.score(ex.note, texts)
            scores.append(np.array([r.score for r in res]))
            labels.append(np.array([c.label for c in ex.claims]))
            groups.append([categorize(t) for t in texts])
        return scores, labels, groups

    def calibrate_from_scores(self, scores, labels, groups, alpha: float, method: str = "crc",
                              delta: float = 0.1, group_conditional: bool = True) -> dict:
        self.calibration = calibrate(scores, labels, alpha, method, delta)
        self.mondrian = mondrian_crc(scores, labels, groups, alpha) if group_conditional and method == "crc" else None
        flat = np.concatenate(scores)
        self.monitor = ExchangeabilityMonitor(flat)
        report = {
            "calibration": self.calibration.to_dict(),
            "mondrian": self.mondrian.to_dict() if self.mondrian else None,
            "validity": validity_experiment(scores, labels, alpha, method, delta, trials=200),
        }
        return report

    def calibrate_synthetic(self, n: int, alpha: float, method: str = "crc", delta: float = 0.1,
                            seed: int = 7, group_conditional: bool = True) -> dict:
        s, y, g = self.score_examples(make_dataset(n, seed=seed))
        report = self.calibrate_from_scores(s, y, g, alpha, method, delta, group_conditional)
        if self.mondrian:  # held-out per-group check on fresh data
            s2, y2, g2 = self.score_examples(make_dataset(n, seed=seed + 1))
            report["mondrian_test_group_risk"] = group_risk(s2, y2, g2, self.mondrian)
        return report

    # -------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        if not self.calibration:
            return
        bundle = {
            "calibration": self.calibration.to_dict(),
            "mondrian": self.mondrian.to_dict() if self.mondrian else None,
            "reference_scores": self.monitor.ref.tolist() if self.monitor else [],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(bundle))

    @classmethod
    def load(cls, scorer: Scorer, path: str | Path) -> SafetyLayer:
        p = Path(path)
        if not p.exists():
            return cls(scorer)
        b = json.loads(p.read_text())
        mon = ExchangeabilityMonitor(np.array(b["reference_scores"])) if b.get("reference_scores") else None
        mond = MondrianCalibration(**b["mondrian"]) if b.get("mondrian") else None
        return cls(scorer, Calibration(**b["calibration"]), mond, mon)
