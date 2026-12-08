"""Claim category tagging for group-conditional (Mondrian) calibration.

Marginal guarantees can hide a bad sub-population: if medication claims are
hallucinated far more often than symptom claims, one global threshold
over-filters symptoms and under-filters medications. Tagging each claim with a
clinical category lets us calibrate a threshold per category.
"""
from __future__ import annotations

import re

CATEGORIES = ("medication", "lab", "allergy", "finding", "history", "other")

_DOSE = re.compile(r"\b\d+(\.\d+)?\s*(mg|mcg|g|units|ml)\b", re.I)
_LAB = re.compile(r"\b(hba1c|creatinine|potassium|sodium|hemoglobin|ldl|tsh|egfr|bnp|troponin|wbc|platelets?)\b", re.I)


def categorize(claim: str) -> str:
    c = claim.lower()
    if "allerg" in c:
        return "allergy"
    if _DOSE.search(c) or re.search(r"\b(takes|prescribed|medications?)\b", c):
        return "medication"
    if _LAB.search(c):
        return "lab"
    if re.search(r"\b(reports|denies|presents?|complains)\b", c):
        return "finding"
    if "history of" in c or "diagnosed" in c:
        return "history"
    return "other"
