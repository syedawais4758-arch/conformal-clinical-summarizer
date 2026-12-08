"""Distribution-free risk control for claim filtering.

Each summary i has claims with verifier scores s_ij and labels y_ij (1 = supported).
A threshold λ keeps claims with s_ij >= λ. We pick λ on a calibration set so a
risk is controlled on new summaries, whatever the verifier's calibration:

CRC  (Conformal Risk Control, Angelopoulos et al. 2022) - expectation guarantee
     loss L_i(λ) = (# unsupported claims kept) / (# claims)      monotone in λ
     λ̂ = min{λ : n/(n+1) · R̂(λ) + 1/(n+1) <= α}        ⇒  E[L_test(λ̂)] <= α

LTT  (Learn-then-Test, Angelopoulos et al. 2021) - high-probability guarantee
     risk = false discovery proportion of kept claims (not monotone in λ)
     Hoeffding–Bentkus p-values + fixed-sequence testing from strict to lenient
     ⇒  P( FDR_test(λ̂) <= α ) >= 1 - δ

Implementation: per-summary loss curves over the whole λ grid are computed once
with a sparse (summary × claim) incidence matrix, so calibration and the
repeated-split validity experiment are matrix ops, not Python loops.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import sparse
from scipy.stats import binom

GRID = np.linspace(0.0, 1.0, 1001)


@dataclass
class Calibration:
    method: str
    alpha: float
    delta: float | None
    lam: float
    n_calibration: int
    calib_risk: float
    calib_supported_retained: float
    feasible: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Curves:
    """Per-summary counts at every grid threshold, shape (n_summaries, len(GRID))."""
    bad: np.ndarray        # unsupported claims kept
    kept: np.ndarray       # claims kept
    good: np.ndarray       # supported claims kept
    n_claims: np.ndarray   # (n,)
    n_pos: np.ndarray      # (n,)

    def subset(self, idx: np.ndarray) -> Curves:
        return Curves(self.bad[idx], self.kept[idx], self.good[idx], self.n_claims[idx], self.n_pos[idx])

    @property
    def crc_loss(self) -> np.ndarray:        # (n, G)
        return self.bad / np.maximum(1, self.n_claims)[:, None]

    @property
    def fdp(self) -> np.ndarray:             # (n, G)
        return self.bad / np.maximum(1, self.kept)

    @property
    def power(self) -> np.ndarray:           # (n, G)
        return self.good / np.maximum(1, self.n_pos)[:, None]


def curves(scores: list[np.ndarray], labels: list[np.ndarray]) -> Curves:
    lens = np.array([len(s) for s in scores])
    flat_s = np.concatenate(scores) if len(scores) else np.empty(0)
    flat_y = np.concatenate(labels).astype(int) if len(labels) else np.empty(0, int)
    rows = np.repeat(np.arange(len(scores)), lens)
    inc = sparse.csr_matrix((np.ones(len(flat_s)), (rows, np.arange(len(flat_s)))), shape=(len(scores), len(flat_s)))
    keep = (flat_s[:, None] >= GRID[None, :]).astype(np.float32)          # (claims, G)
    kept = np.asarray(inc @ keep)
    bad = np.asarray(inc @ (keep * (flat_y == 0)[:, None]))
    return Curves(bad, kept, kept - bad, lens, np.asarray(inc @ (flat_y == 1)).ravel())


def _crc_index(c: Curves, alpha: float) -> int | None:
    n = len(c.n_claims)
    ok = n / (n + 1) * c.crc_loss.mean(0) + 1 / (n + 1) <= alpha
    return int(np.argmax(ok)) if ok.any() else None


def crc(scores, labels, alpha: float, _c: Curves | None = None) -> Calibration:
    c = _c or curves(scores, labels)
    n = len(c.n_claims)
    k = _crc_index(c, alpha)
    if k is None:
        return Calibration("crc", alpha, None, 1.0 + 1e-9, n, 0.0, 0.0, False)
    return Calibration("crc", alpha, None, float(GRID[k]), n, float(c.crc_loss[:, k].mean()),
                       float(c.power[:, k].mean()), True)


def hb_pvalue(risk_hat: float, n: int, alpha: float) -> float:
    """Hoeffding–Bentkus p-value for H0: risk > alpha (loss in [0, 1])."""
    def h1(a: float, b: float) -> float:
        a = min(max(a, 1e-12), 1 - 1e-12)
        return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))

    hoeffding = math.exp(-n * h1(risk_hat, alpha)) if risk_hat < alpha else 1.0
    bentkus = math.e * binom.cdf(math.ceil(n * risk_hat), n, alpha)
    return float(min(1.0, hoeffding, bentkus))


def hb_pvalues(risk: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """Vectorized hb_pvalue over a risk curve."""
    a = np.clip(risk, 1e-12, 1 - 1e-12)
    h1 = a * np.log(a / alpha) + (1 - a) * np.log((1 - a) / (1 - alpha))
    hoeffding = np.where(risk < alpha, np.exp(-n * h1), 1.0)
    bentkus = math.e * binom.cdf(np.ceil(n * risk), n, alpha)
    return np.minimum(1.0, np.minimum(hoeffding, bentkus))


def _ltt_index(c: Curves, alpha: float, delta: float) -> int | None:
    """Fixed-sequence testing from the strictest λ; stop at the first non-rejection."""
    p = hb_pvalues(c.fdp.mean(0), len(c.n_claims), alpha)[::-1]
    fails = np.flatnonzero(p > delta)
    n_rejected = fails[0] if len(fails) else len(p)
    return None if n_rejected == 0 else len(GRID) - n_rejected


def ltt(scores, labels, alpha: float, delta: float = 0.1, _c: Curves | None = None) -> Calibration:
    c = _c or curves(scores, labels)
    n = len(c.n_claims)
    k = _ltt_index(c, alpha, delta)
    if k is None:
        return Calibration("ltt", alpha, delta, 1.0 + 1e-9, n, 0.0, 0.0, False)
    return Calibration("ltt", alpha, delta, float(GRID[k]), n, float(c.fdp[:, k].mean()),
                       float(c.power[:, k].mean()), True)


def calibrate(scores, labels, alpha: float, method: str = "crc", delta: float = 0.1) -> Calibration:
    if method == "crc":
        return crc(scores, labels, alpha)
    if method == "ltt":
        return ltt(scores, labels, alpha, delta)
    raise ValueError(f"unknown method {method}")


def validity_experiment(scores, labels, alpha: float, method: str = "crc", delta: float = 0.1,
                        trials: int = 200, calib_frac: float = 0.5, seed: int = 0) -> dict:
    """Re-split calibration/test many times; report realized test risk.

    CRC: mean realized loss should be <= α.  LTT: violation rate should be <= δ.
    """
    c = curves(scores, labels)
    rng = np.random.default_rng(seed)
    n = len(scores)
    risks, powers = [], []
    for _ in range(trials):
        idx = rng.permutation(n)
        k = int(calib_frac * n)
        cal, test = c.subset(idx[:k]), c.subset(idx[k:])
        j = _crc_index(cal, alpha) if method == "crc" else _ltt_index(cal, alpha, delta)
        if j is None:  # abstain: keep nothing -> zero risk, zero power
            risks.append(0.0); powers.append(0.0)
            continue
        risks.append(float((test.crc_loss if method == "crc" else test.fdp)[:, j].mean()))
        powers.append(float(test.power[:, j].mean()))
    risks = np.array(risks)
    return {
        "method": method, "alpha": alpha, "delta": delta if method == "ltt" else None, "trials": trials,
        "mean_test_risk": float(risks.mean()), "violation_rate": float(np.mean(risks > alpha)),
        "mean_supported_retained": float(np.mean(powers)),
    }
