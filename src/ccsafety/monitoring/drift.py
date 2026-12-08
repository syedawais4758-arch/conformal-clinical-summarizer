"""Exchangeability monitoring with conformal test martingales.

Conformal guarantees assume production claims are exchangeable with the
calibration set. A new note template, a new summarizer version or a new
hospital can silently break that. We monitor the stream of verifier scores:

1. Each new score s_t gets a smoothed conformal p-value against the calibration
   scores, in both tails: p⁺ (is s_t unusually high?) and p⁻ (unusually low?).
2. Under exchangeability each p-sequence is i.i.d. U(0,1), so the
   simple-mixture power martingale  M_t = ∫ Π_{i<=t} ε p_i^(ε-1) dε  is a test
   martingale.
3. Ville's inequality: P(sup_t M_t >= 2/δ) <= δ/2 per tail, so alarming when
   either tail crosses 2/δ has false-alarm probability <= δ over the whole stream.

A KS test and PSI are reported alongside as familiar operational signals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import ks_2samp

_EPS = np.linspace(0.01, 0.99, 99)  # grid for the mixture over ε


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / max(1, len(actual)) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


@dataclass
class DriftState:
    n_seen: int
    log_martingale_up: float
    log_martingale_down: float
    log_martingale: float
    alarm: bool
    direction: str | None
    threshold: float
    ks_pvalue: float | None
    psi: float | None


class _PowerMartingale:
    def __init__(self):
        self.log_w = np.zeros_like(_EPS)

    def update(self, p: float) -> float:
        self.log_w += np.log(_EPS) + (_EPS - 1) * math.log(max(p, 1e-12))
        return self.value

    @property
    def value(self) -> float:
        return float(np.logaddexp.reduce(self.log_w) - math.log(len(_EPS)))

    def reset(self) -> None:
        self.log_w[:] = 0


class ExchangeabilityMonitor:
    def __init__(self, calibration_scores: np.ndarray, delta: float = 0.01, seed: int = 0):
        self.ref = np.sort(np.asarray(calibration_scores, dtype=float))
        self.delta = delta
        self.rng = np.random.default_rng(seed)
        self.up, self.down = _PowerMartingale(), _PowerMartingale()
        self.window: list[float] = []
        self.n = 0
        self.alarm = False
        self.direction: str | None = None

    @property
    def log_threshold(self) -> float:
        return math.log(2 / self.delta)

    def p_values(self, s: float) -> tuple[float, float]:
        n = len(self.ref)
        lo = np.searchsorted(self.ref, s, side="left")
        hi = np.searchsorted(self.ref, s, side="right")
        u = self.rng.uniform()
        p_high = (n - hi + u * (hi - lo + 1)) / (n + 1)   # small when s is unusually high
        p_low = (lo + u * (hi - lo + 1)) / (n + 1)        # small when s is unusually low
        return float(p_high), float(p_low)

    def update(self, score: float) -> DriftState:
        p_high, p_low = self.p_values(score)
        up, down = self.up.update(p_high), self.down.update(p_low)
        self.n += 1
        self.window = (self.window + [score])[-500:]
        if not self.alarm and max(up, down) >= self.log_threshold:
            self.alarm = True
            self.direction = "up" if up >= down else "down"
        return self.state()

    def state(self) -> DriftState:
        win = np.array(self.window)
        up, down = self.up.value, self.down.value
        return DriftState(
            n_seen=self.n, log_martingale_up=up, log_martingale_down=down, log_martingale=max(up, down),
            alarm=self.alarm, direction=self.direction, threshold=self.log_threshold,
            ks_pvalue=float(ks_2samp(self.ref, win).pvalue) if len(win) >= 20 else None,
            psi=psi(self.ref, win) if len(win) >= 20 else None,
        )

    def reset(self) -> None:
        self.up.reset()
        self.down.reset()
        self.window.clear()
        self.n = 0
        self.alarm = False
        self.direction = None
