# ADR-0005: Monitor exchangeability with conformal test martingales

**Status:** Accepted

## Context
New note templates, a new summarizer version or a new site can break exchangeability, and with it
the guarantee. PSI/KS thresholds are ad hoc and have no false-alarm control under continuous monitoring.

## Decision
Two simple-mixture power martingales on conformal p-values of the live verifier scores (upper and
lower tail). By Ville's inequality the probability of ever raising a false alarm is ≤ δ for the whole
stream, however long monitoring runs. Alarm → Prometheus alert `ExchangeabilityViolated` → recalibrate.
PSI and KS are exported alongside for operators.
