"""Group-conditional (Mondrian) conformal risk control.

Run CRC separately inside each claim category g, with the loss restricted to
claims of that group:

    L_i^g(λ) = (# unsupported claims of group g kept) / max(1, # claims of group g in summary i)

Summaries without any claim of group g contribute loss 0 for that group and are
excluded from its calibration count, so the guarantee E[L^g] <= α holds for
every group simultaneously (exchangeability within group). Groups with too few
calibration summaries fall back to the global threshold - reported, not hidden.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .core import GRID, crc

MIN_GROUP_N = 30


@dataclass
class MondrianCalibration:
    alpha: float
    global_lam: float
    group_lam: dict[str, float] = field(default_factory=dict)
    group_n: dict[str, int] = field(default_factory=dict)
    fallback_groups: list[str] = field(default_factory=list)

    def threshold(self, group: str) -> float:
        return self.group_lam.get(group, self.global_lam)

    def to_dict(self) -> dict:
        return asdict(self)


def mondrian_crc(scores: list[np.ndarray], labels: list[np.ndarray], groups: list[list[str]], alpha: float) -> MondrianCalibration:
    glob = crc(scores, labels, alpha)
    out = MondrianCalibration(alpha=alpha, global_lam=glob.lam)
    all_groups = sorted({g for gs in groups for g in gs})
    for g in all_groups:
        g_scores, g_labels = [], []
        for s, y, gs in zip(scores, labels, groups):
            mask = np.array([x == g for x in gs], dtype=bool)
            if mask.any():
                g_scores.append(s[mask])
                g_labels.append(y[mask])
        out.group_n[g] = len(g_scores)
        if len(g_scores) < MIN_GROUP_N:
            out.fallback_groups.append(g)
            continue
        c = crc(g_scores, g_labels, alpha)
        out.group_lam[g] = c.lam if c.feasible else float(GRID[-1]) + 1e-9
    return out


def group_risk(scores, labels, groups, calib: MondrianCalibration) -> dict[str, float]:
    """Realized per-group loss on a test set (for validity checks)."""
    acc: dict[str, list[float]] = {}
    for s, y, gs in zip(scores, labels, groups):
        for g in set(gs):
            mask = np.array([x == g for x in gs], dtype=bool)
            keep = s[mask] >= calib.threshold(g)
            acc.setdefault(g, []).append(np.sum(keep & (y[mask] == 0)) / mask.sum())
    return {g: float(np.mean(v)) for g, v in sorted(acc.items())}
