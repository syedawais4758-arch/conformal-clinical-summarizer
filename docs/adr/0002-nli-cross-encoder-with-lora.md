# ADR-0002: LoRA-adapted NLI cross-encoder as the verifier

**Status:** Accepted

## Options considered
| Option | Latency/claim (CPU) | Clinical hard-negative sensitivity | Cost |
|---|---|---|---|
| LLM-as-judge (frontier API) | 1-5 s | high | per-token, PHI leaves boundary |
| General NLI cross-encoder (zero-shot) | ~5 ms | weak on dose / laterality | free |
| **NLI cross-encoder + LoRA on clinical hard negatives** | ~5 ms | high | one-off fine-tune |

## Decision
Start from `cross-encoder/nli-deberta-v3-xsmall` (22M params, swappable for base/large or a
biomedical encoder) and train LoRA adapters (r=16 on q/k/v/dense) on synthetic pairs whose
negatives are the clinically dangerous edits. Only ~3% of parameters are trained.

## Consequences
+ Runs inside the hospital boundary on CPU; no PHI to third parties.
+ Adapters are small, versioned and hash-pinned in the registry (ADR-0004).
- Synthetic negatives cover a fixed error taxonomy; real annotated data (MIMIC adapter) is needed
  before clinical use.
