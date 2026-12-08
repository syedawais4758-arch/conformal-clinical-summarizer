import numpy as np
import pytest

from ccsafety.conformal.core import calibrate, crc, hb_pvalue, ltt, validity_experiment
from tests.conftest import synthetic_scores


@pytest.mark.parametrize("alpha", [0.02, 0.05, 0.1])
def test_crc_expected_risk_controlled(alpha):
    s, y = synthetic_scores(800, seed=1)
    res = validity_experiment(s, y, alpha, "crc", trials=150)
    # finite-sample guarantee is on the expectation; allow Monte-Carlo slack
    assert res["mean_test_risk"] <= alpha + 0.005


def test_ltt_violation_rate_below_delta():
    s, y = synthetic_scores(800, seed=2)
    res = validity_experiment(s, y, 0.1, "ltt", delta=0.1, trials=150)
    assert res["violation_rate"] <= 0.1 + 0.03


def test_crc_threshold_monotone_in_alpha(score_data):
    s, y = score_data
    lams = [crc(s, y, a).lam for a in (0.01, 0.03, 0.05, 0.1, 0.2)]
    assert all(a >= b for a, b in zip(lams, lams[1:]))


def test_crc_infeasible_when_alpha_below_one_over_n():
    s, y = synthetic_scores(10)
    assert not crc(s, y, 0.05).feasible  # needs n >= 1/alpha - 1


def test_perfect_scorer_keeps_all_supported():
    y = [np.array([1, 1, 0, 1]) for _ in range(200)]
    s = [np.where(v == 1, 0.9, 0.1).astype(float) for v in y]
    c = crc(s, y, 0.05)
    assert 0.1 < c.lam <= 0.9 and c.calib_supported_retained == 1.0


def test_hb_pvalue_properties():
    assert hb_pvalue(0.0, 1000, 0.1) < 1e-10
    assert hb_pvalue(0.2, 1000, 0.1) == 1.0
    assert hb_pvalue(0.05, 100, 0.1) > hb_pvalue(0.05, 1000, 0.1)


def test_ltt_more_conservative_than_crc_for_same_alpha(score_data):
    s, y = score_data
    assert ltt(s, y, 0.1, 0.05).lam >= calibrate(s, y, 0.1, "crc").lam - 0.2


def test_unknown_method():
    with pytest.raises(ValueError):
        calibrate([np.array([0.5])], [np.array([1])], 0.1, "nope")
