"""Atomic claim decomposition.

The conformal guarantee is per claim, so a summary must be broken into units
that are each true or false on their own. Coordinated lists are the main
failure ("on metformin 500 mg and lisinopril 10 mg" hides two facts), so we
split sentences, then split coordinations that carry their own clinical head.
"""
from __future__ import annotations

import re

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_LIST_HEAD = re.compile(
    r"^(?P<head>.*?\b(?:takes|taking|on|include[s]?|prescribed|history of|allergic to|reports|denies)\b)\s+(?P<rest>.+)$",
    re.I,
)
_SPLIT = re.compile(r",\s*(?:and\s+)?|\s+and\s+|;\s*")
_DOSE = re.compile(r"\d")


def decompose(summary: str) -> list[str]:
    claims: list[str] = []
    for sent in _SENT.split(summary.strip()):
        sent = sent.strip().rstrip(".")
        if not sent:
            continue
        m = _LIST_HEAD.match(sent)
        parts = _SPLIT.split(m.group("rest")) if m else [sent]
        # Only split when each part looks like a standalone item (medications carry a dose,
        # findings / allergies are short noun phrases); otherwise keep the sentence whole.
        if m and len(parts) > 1 and all(_DOSE.search(p) or len(p.split()) <= 6 for p in parts):
            claims += [f"{m.group('head')} {p.strip()}." for p in parts if p.strip()]
        else:
            claims.append(sent + ".")
    return claims
