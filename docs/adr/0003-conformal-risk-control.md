# ADR-0003: Conformal risk control instead of a hand-tuned threshold

**Status:** Accepted

## Context
Any verifier threshold trades hallucinations kept against true facts dropped. A threshold tuned
by eye on a dev set carries no statement about production behaviour.

## Decision
Calibrate λ with:
- **CRC** (default): E[hallucinated claims kept / claims] ≤ α, finite-sample, distribution-free.
- **LTT**: P(FDR of kept claims ≤ α) ≥ 1-δ, for deployments needing high-probability control.
- **Mondrian CRC**: the CRC guarantee per claim category (medication, lab, allergy, finding, history),
  so a high-risk category cannot hide behind an easy one.

## Consequences
+ The guarantee holds regardless of how well-calibrated the verifier's probabilities are; a better
  verifier buys *recall* (supported claims retained), never validity.
+ Validity is checked empirically on every calibration (`validity_experiment`, 200 re-splits).
- Guarantees assume exchangeability between calibration and production → ADR-0005.
- α must satisfy n ≥ 1/α - 1 calibration summaries; infeasible α returns HTTP 422, never a silent fallback.
