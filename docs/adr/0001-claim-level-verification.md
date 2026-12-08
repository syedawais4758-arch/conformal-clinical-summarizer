# ADR-0001: Verify at the atomic-claim level, not the summary level

**Status:** Accepted

## Context
A summary-level faithfulness score (one number per summary) cannot tell a clinician *which*
sentence is wrong, and a single fabricated dose inside an otherwise faithful summary barely moves
it. Clinical harm is concentrated in individual facts: dose, frequency, laterality, negation, allergy.

## Decision
Decompose every summary into atomic claims (`claims/decompose.py`), score each claim against the
source, and filter or flag per claim. Coordinated lists ("metformin 500 mg and lisinopril 10 mg")
are split when each part carries its own clinical head.

## Consequences
+ Risk guarantees are about the quantity that matters (hallucinated facts that reach the reader).
+ Output is actionable: a clinician sees the flagged claim and the evidence window.
- Decomposition errors propagate; a merged claim can hide a hallucination. Mitigated with tests
  for coordination splitting and an LLM-based decomposer as an extension point.
