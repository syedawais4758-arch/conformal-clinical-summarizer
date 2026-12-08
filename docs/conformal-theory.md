# Theory notes

## Setup
Summary i has claims j = 1..mᵢ with verifier score sᵢⱼ ∈ [0,1] and label yᵢⱼ ∈ {0,1}
(1 = supported by the source). Keeping claims with sᵢⱼ ≥ λ gives

- CRC loss  Lᵢ(λ) = Σⱼ 1[sᵢⱼ ≥ λ, yᵢⱼ = 0] / mᵢ     (non-increasing in λ, bounded by 1)
- FDP       Fᵢ(λ) = Σⱼ 1[sᵢⱼ ≥ λ, yᵢⱼ = 0] / max(1, Σⱼ 1[sᵢⱼ ≥ λ])   (not monotone)

## Conformal Risk Control (Angelopoulos, Bates, Fisch, Lei, Schuster 2022)
λ̂ = inf{ λ : n/(n+1) · R̂ₙ(λ) + 1/(n+1) ≤ α }.
If (L₁..Lₙ₊₁) are exchangeable and non-increasing in λ, then E[Lₙ₊₁(λ̂)] ≤ α.

## Learn-then-Test (Angelopoulos, Bates, Candès, Jordan, Lei 2021)
For each λ test H₀(λ): FDR(λ) > α with the Hoeffding–Bentkus p-value
p(λ) = min( exp(-n·h₁(R̂ ∧ α, α)), e·P(Bin(n, α) ≤ ⌈nR̂⌉) ).
Fixed-sequence testing from the strictest λ controls the family-wise error, so every rejected λ
satisfies FDR ≤ α simultaneously with probability ≥ 1-δ; we return the most permissive one.

## Mondrian CRC
Run CRC within each category g using Lᵢᵍ(λ) restricted to claims of g; summaries without g
claims are excluded from g's calibration count. Gives E[Lᵍ] ≤ α for every g.

## Test martingale for exchangeability (Vovk; Fedorova et al. 2012)
Smoothed conformal p-values pₜ of live scores against the calibration scores are i.i.d. U(0,1)
under exchangeability. Mₜ = ∫₀¹ Πᵢ ε pᵢ^(ε-1) dε is a non-negative martingale with M₀ = 1, so
P(supₜ Mₜ ≥ c) ≤ 1/c. Two tails with c = 2/δ give overall false-alarm probability ≤ δ.

## Implementation note
All grid-level quantities are computed once as (summary × λ-grid) count matrices via a sparse
incidence product, so calibration, LTT p-value scans and 200-split validity experiments are
vectorized matrix operations.
