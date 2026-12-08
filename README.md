# conformal-clinical-summarizer

**A statistically guaranteed safety layer for LLM clinical summaries.**
An LLM summary of a clinical note is split into atomic claims. Each claim is scored by a DeBERTa-v3 NLI cross-encoder, LoRA-fine-tuned on clinical hard negatives. A claim is kept only if its score clears a threshold calibrated with **conformal risk control**:

> **E[fraction of unsupported claims that survive] ≤ α**

This holds in finite samples, for any summarizer, with no distributional assumptions beyond exchangeability. A **conformal test martingale** watches live traffic and alarms when exchangeability breaks, that is, when the guarantee stops applying.

```
 note ─► summarizer (Qwen2.5 local │ Claude) ─► summary
                                                │ decompose into atomic claims, tag category
                                                ▼
         section-windowed premises ─► NLI verifier (DeBERTa-v3 + LoRA adapter, hash-pinned)
                                                │ s = max P(entail) × (1 − max P(contradict))
                                                ▼
     keep claims with s ≥ λ̂     λ̂ from:  CRC (E[loss] ≤ α)
                                          LTT + Hoeffding–Bentkus (P(FDR ≤ α) ≥ 1−δ)
                                          Mondrian CRC (per category: medication, lab, allergy, ...)
                                                ▼
     ExchangeabilityMonitor: two-sided conformal power martingale, alarm at 2/δ (Ville)
```

## Why this is not "just add a hallucination classifier"

- **A classifier's threshold is a guess. λ̂ comes with a guarantee.** The validity experiment re-splits calibration and test data hundreds of times and reports the empirical risk distribution against α. See [docs/conformal-theory.md](docs/conformal-theory.md).
- **Marginal guarantees can hide a bad subgroup.** Mondrian CRC gives the bound separately for medication, lab, allergy, finding and history claims.
- **The adapter and the calibration are coupled.** Recalibration is required whenever the verifier changes. The registry stores both under one hash and refuses to promote an adapter without its calibration ([ADR 0004](docs/adr/0004-adapter-calibration-coupling.md)).
- **Guarantees expire under drift.** The monitor is anytime-valid: it can be checked after every request with no multiple-testing penalty, and it reports the direction of the shift.

## Failure taxonomy (synthetic training and calibration data)

| Error | Example |
|---|---|
| dose_change | metformin 500 mg → 1000 mg |
| negation_flip | denies chest pain → reports chest pain |
| laterality_swap | left knee → right knee |
| fabricated_med | a medication not in the note |
| lab_value | HbA1c 7.2% → 9.1% |
| allergy_swap | penicillin → sulfa |
| frequency_change | twice daily → once daily |

## Results

Produced by `make pipeline`:
- LoRA fine-tune of `cross-encoder/nli-deberta-v3-xsmall`: 1 epoch on CPU, 21 minutes.
- Registered as `v0001` (adapter SHA-256 pinned).
- Calibrated on 400 held-out synthetic summaries (3,200 claims) and promoted.
- Report: `artifacts/pipeline_report.json`.

**1. Fine-tuning the verifier (LoRA r=16: 1.34M trainable of 72.2M parameters, 1.9%)**

| | AUROC (supported vs unsupported) | **Correct claims falsely flagged** | Hallucinations caught, by type |
|---|---|---|---|
| Base NLI cross-encoder | 0.960 | **63.5%** | 98–100% |
| + LoRA on clinical hard negatives | 1.000 | **0.0%** | allergy_swap 97.9%, all other types 100% |

The base model already catches errors. Its problem is that it also rejects nearly two-thirds of *correct* clinical claims. The likely cause is that a general-domain NLI model reads clinical paraphrase against templated note sections as "neutral" rather than "entailed". Fine-tuning on window-level clinical pairs removes the false alarms entirely.

**2. Conformal risk control (α = 0.05)**

| | Unsupported-claim rate kept | Supported claims kept |
|---|---|---|
| No filter | 0.277 | 100% |
| **Calibrated filter** (λ̂ = 0.001) | **0.044** on calibration | **100%** |
| Validity: 200 random calibration/test re-splits | mean test risk **0.042** ≤ α | 100% |

The guarantee is on the *expected* risk. The test risk exceeded α in 5.5% of the 200 re-splits, which is the expected behaviour of a bound on the mean, not a violation.

**3. Mondrian (per-category) calibration, checked on a fresh held-out set**

| Category | Claims | λ̂ | Held-out risk |
|---|---|---|---|
| medication | 393 | 0.001 | 0.004 |
| finding | 367 | 0.001 | 0.000 |
| history | 327 | 0.001 | 0.000 |
| lab | 224 | 0.001 | 0.000 |
| **allergy** | 263 | **0.130** | **0.067** |

Allergy claims are where the verifier is weakest (allergy_swap is the only error type below 100%). Mondrian calibration finds this and raises that category's threshold 130×, which a single global threshold would never do.

The held-out allergy risk on one fresh draw is 0.067, above α. That is possible under an expectation guarantee with a group of 263 claims. It is also the signal to collect more allergy calibration data or tighten that category's α. The point of per-group reporting is that this is visible rather than averaged away.

**Caveat.** This is in-distribution synthetic data, and AUROC 1.000 says the task is easier than real notes. The claims being made are about the *method*: calibrated, auditable thresholds with finite-sample guarantees and drift monitoring. The point estimates are not expected to transfer. `data/mimic_adapter.py` is the path to MIMIC-IV-Note.

## Quickstart

```bash
make dev
make pipeline        # LoRA train -> register -> calibrate -> promote
make serve           # FastAPI on :8000
make up              # API + MLflow + Prometheus + Grafana
```

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/verify` | Summary + source note → kept/dropped claims with scores, λ̂ and α |
| POST | `/v1/summarize` | Generate (Qwen2.5 or Claude), then verify |
| POST | `/v1/calibrate` · GET `/v1/calibration` | Recalibrate (CRC / LTT / Mondrian), inspect the current calibration |
| GET | `/v1/drift` · POST `/v1/drift/reset` | Martingale value, alarm, shift direction |
| GET | `/v1/registry` | Adapter and calibration versions |
| GET | `/metrics` | Prometheus |

## Engineering

- `pytest -q -m "not model"` runs 32 tests with a lexical stub scorer. `RUN_MODEL_TESTS=1` adds the real cross-encoder.
- The conformal core is vectorised: a (summaries × λ-grid) sparse incidence matrix, so a 1001-point grid calibrates in milliseconds.
- `MIMIC adapter`: plug in MIMIC-IV-Note with credentialed access.
- ADRs: [docs/adr/](docs/adr/)
  1. claim-level verification
  2. NLI cross-encoder with LoRA
  3. conformal risk control
  4. adapter–calibration coupling
  5. exchangeability monitoring

Stack: Python 3.12, PyTorch, Hugging Face Transformers + PEFT (LoRA), FastAPI, MLflow, Prometheus/Grafana, Anthropic SDK (optional).

*Synthetic notes. Not for clinical use.*
