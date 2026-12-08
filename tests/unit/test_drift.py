import numpy as np

from ccsafety.monitoring.drift import ExchangeabilityMonitor, psi


def test_no_alarm_under_exchangeability():
    rng = np.random.default_rng(0)
    false_alarms = 0
    for seed in range(20):
        mon = ExchangeabilityMonitor(rng.beta(4, 2, 2000), delta=0.05, seed=seed)
        for s in rng.beta(4, 2, 500):
            mon.update(float(s))
        false_alarms += mon.alarm
    assert false_alarms <= 3  # Ville: P(false alarm) <= delta


def test_alarm_on_shift():
    rng = np.random.default_rng(1)
    mon = ExchangeabilityMonitor(rng.beta(4, 2, 2000), delta=0.01)
    for s in rng.beta(2, 4, 300):  # summarizer regression -> lower support scores
        mon.update(float(s))
    st = mon.state()
    assert st.alarm and st.direction == "down" and st.ks_pvalue < 1e-3 and st.psi > 0.2


def test_reset_clears_state():
    mon = ExchangeabilityMonitor(np.linspace(0, 1, 100))
    for _ in range(50):
        mon.update(0.0)
    mon.reset()
    assert mon.n == 0 and not mon.alarm


def test_psi_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-3
