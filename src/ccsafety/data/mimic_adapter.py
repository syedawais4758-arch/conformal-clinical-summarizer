"""Adapters for real clinical data (bring your own credentialed access).

MIMIC-IV-Note (PhysioNet, credentialed) ships `discharge.csv.gz` with columns
note_id, subject_id, hadm_id, note_type, note_seq, charttime, storetime, text.
This repo never redistributes it; point MIMIC_NOTE_PATH at your local copy.

Calibration on real data needs claim-level labels. The expected JSONL format
(one summary per line) is produced by clinician annotation:

    {"note_id": "...", "summary": "...",
     "claims": [{"text": "...", "label": 1, "category": "medication"}, ...]}
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def iter_discharge_notes(path: str | Path, limit: int | None = None) -> Iterator[dict]:
    import pandas as pd

    for chunk in pd.read_csv(path, chunksize=5000, usecols=["note_id", "subject_id", "hadm_id", "text"]):
        for row in chunk.itertuples(index=False):
            yield {"note_id": row.note_id, "subject_id": row.subject_id, "hadm_id": row.hadm_id, "text": row.text}
            if limit is not None:
                limit -= 1
                if limit <= 0:
                    return


def load_annotations(path: str | Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for r in rows:
        for c in r["claims"]:
            if c["label"] not in (0, 1):
                raise ValueError(f"{r.get('note_id')}: claim label must be 0/1")
    return rows


def split_by_patient(rows: list[dict], frac: float = 0.5, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Calibration/test split by subject - notes of one patient are not exchangeable with each other."""
    subjects = sorted({r.get("subject_id", r["note_id"]) for r in rows})
    rng = np.random.default_rng(seed)
    cal_subjects = set(rng.choice(subjects, int(frac * len(subjects)), replace=False).tolist())
    cal = [r for r in rows if r.get("subject_id", r["note_id"]) in cal_subjects]
    test = [r for r in rows if r.get("subject_id", r["note_id"]) not in cal_subjects]
    return cal, test
