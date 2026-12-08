import numpy as np

from ccsafety.conformal.mondrian import MIN_GROUP_N, group_risk, mondrian_crc


def _grouped(n, seed):
    rng = np.random.default_rng(seed)
    S, Y, G = [], [], []
    for _ in range(n):
        k = rng.integers(4, 9)
        g = rng.choice(["medication", "finding"], size=k).tolist()
        # medications are hallucinated far more often - the case marginal CRC hides
        p = np.array([0.45 if x == "medication" else 0.9 for x in g])
        y = (rng.uniform(size=k) < p).astype(int)
        s = np.where(y == 1, rng.beta(5, 2, size=k), rng.beta(2, 4, size=k))
        S.append(s); Y.append(y); G.append(g)
    return S, Y, G


def test_per_group_thresholds_differ_and_control_risk():
    S, Y, G = _grouped(800, 0)
    cal = mondrian_crc(S, Y, G, alpha=0.05)
    assert cal.group_lam["medication"] > cal.group_lam["finding"]
    S2, Y2, G2 = _grouped(800, 1)
    risks = group_risk(S2, Y2, G2, cal)
    assert all(r <= 0.05 + 0.01 for r in risks.values())


def test_small_group_falls_back_to_global():
    S, Y, G = _grouped(200, 2)
    G = [[("rare" if i == 0 and j == 0 else x) for j, x in enumerate(g)] for i, g in enumerate(G)]
    cal = mondrian_crc(S, Y, G, 0.1)
    assert "rare" in cal.fallback_groups and cal.group_n["rare"] < MIN_GROUP_N
    assert cal.threshold("rare") == cal.global_lam
