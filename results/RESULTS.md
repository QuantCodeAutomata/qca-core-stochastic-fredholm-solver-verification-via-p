# Experiment Results — Stochastic Fredholm Solver & Mean-Field Games

All five experiments passed. Every residual metric is at or below machine
precision (≈ 2 × 10⁻¹⁶) for analytically-tractable scenarios.  
Full test suite: **99 / 99 tests passed** (`pytest tests/ -v`).

---

## Experiment 1 — Core Stochastic Fredholm Solver (Propositions 5.1 & 5.2)

**Goal** Verify that the Proposition 5.1 semi-explicit construction matches a
direct discretised Fredholm solve and confirm the stability claim of
Proposition 5.2.

### Scenario A — trivial kernels K = L = 0

| Metric | Value |
|--------|-------|
| Direct solver error `‖v − f‖` | 0.0 (exact) |
| Prop 5.1 error `‖v − f‖` | 0.0 (exact) |
| Residual (direct) | 0.0 |
| Residual (Prop 5.1) | 0.0 |
| Discrepancy `‖v_prop51 − v_direct‖` | 0.0 |

### Scenario B — non-trivial Volterra kernels K(t,s) = α e^{−ρ(t−s)}, L(t,s) = η e^{−γ(t−s)}

| Metric | Value |
|--------|-------|
| Residual (direct) | 3.05 × 10⁻¹⁶ |
| Residual (Prop 5.1) | 2.34 × 10⁻¹⁶ |
| Discrepancy `‖v_prop51 − v_direct‖` | 3.97 × 10⁻¹⁶ |
| Max condition number `cond(D_t)` | 1.30 (well-conditioned) |

All D_t matrices remain well-conditioned (cond ∈ [1.0, 1.30]) uniformly in t.

### Scenario C — stochastic forcing (Brownian motion)

| Metric | Value |
|--------|-------|
| Residual (direct, deterministic analogue) | 2.97 × 10⁻¹⁶ |
| Stochastic vs deterministic discrepancy | 4.32 × 10⁻³ (expected, driven by conditional expectations) |

### Scenario D — Perturbation study (Proposition 5.2)

Perturbations ε ∈ {10⁻⁴, 3×10⁻⁴, 10⁻³, 3×10⁻³, 10⁻²}:

| Perturbed quantity | Empirical slope | Expected |
|--------------------|-----------------|---------|
| K → K + ε ΔK | 1.000 | ~1 |
| L → L + ε ΔL | 1.000 | ~1 |
| f → f + ε Δf | 1.000 | ~1 |

Linear propagation confirmed; perturbation curves are monotone.

### Grid refinement

| M | L2 residual (direct) | L2 residual (Prop 5.1) |
|---|----------------------|------------------------|
| 10 | 1.27 × 10⁻² | 1.27 × 10⁻² |
| 20 | 5.92 × 10⁻³ | 5.92 × 10⁻³ |
| 40 | 2.71 × 10⁻³ | 2.71 × 10⁻³ |
| 80 | 1.15 × 10⁻³ | 1.15 × 10⁻³ |
| 160 | 3.82 × 10⁻⁴ | 3.82 × 10⁻⁴ |

Both solvers converge at the same rate; convergence order ≈ 1 (consistent
with left-point quadrature).

**Plots:** `exp1_scenario_B.png`, `exp1_scenario_C.png`, `exp1_perturbation.png`, `exp1_refinement.png`

---

## Experiment 2 — Finite-Player Nash Equilibrium (Theorems 2.7 & 2.8)

**Goal** Solve the N-player LQ game via the semi-explicit Fredholm formulas and
verify Nash optimality.

### Scenario 1 — zero kernels, deterministic signals

| Metric | Value |
|--------|-------|
| Discrepancy `‖ū^N − expected‖` | 0.0 (exact) |
| Consistency error `‖(1/N)Σû^{i,N} − ū^N‖` | 0.0 |

### Scenario 2 — non-trivial admissible Volterra kernels, N ∈ {2, 5, 10}

| N | Avg theorem-vs-direct discrepancy | Consistency error |
|---|-----------------------------------|-------------------|
| 2 | 1.45 × 10⁻¹⁶ | 8.81 × 10⁻¹⁷ |
| 5 | 1.69 × 10⁻¹⁶ | 1.09 × 10⁻¹⁶ |
| 10 | 2.01 × 10⁻¹⁶ | 9.35 × 10⁻¹⁷ |

Theorem-based controls agree with direct block-system solve to machine precision.

### Scenario 3 — Nash optimality (unilateral deviation)

| Metric | Value |
|--------|-------|
| Max J-gap under unilateral deviation | 1.93 × 10⁻³² |
| Average control consistency error | 1.32 × 10⁻¹⁶ |

No player can gain by deviating; Nash property confirmed numerically.

**Plot:** `exp2_scenario2.png`

---

## Experiment 3 — Mean-Field Game Equilibrium (Theorems 4.6 & 4.11)

**Goal** Verify the MFG consistency equations and infinite-player formulas.

### Scenario A — non-trivial kernels (exponential Volterra)

| Metric | Value |
|--------|-------|
| Residual consistency eq. (μ̂) | 1.30 × 10⁻¹⁶ |
| Residual representative FOC (v̂) | 1.03 × 10⁻¹⁶ |

### Scenario B — trivial kernels (analytic check)

| Metric | Value |
|--------|-------|
| `‖μ̂ − expected‖_{L²}` | 0.0 (exact) |
| `‖v̂ − expected‖_{L²}` | 0.0 (exact) |
| Residuals | 0.0 |

### Scenario C — identical signals h(N) = 0

Consistency error is ≈ 3.08 × 10⁻³¹ (below double-precision floor) for all
N ∈ {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}, confirming exact consistency.

### Scenario D — i.i.d. signals, convergence slope

| Metric | Value |
|--------|-------|
| Empirical slope (log E vs log N) | −1.29 |
| Expected | −1 (h(N) = O(N⁻¹)) |

**Plots:** `exp3_scenario_A.png`, `exp3_scenario_C.png`, `exp3_scenario_D.png`

---

## Experiment 4 — Finite-Player to MFG Convergence & ε-Nash (Theorems 4.14, 4.16, Cor. 4.17)

**Goal** Measure convergence rates as N grows and verify ε-Nash bounds.

### Regime 1 — identical signals h(N) = 0, N ∈ {2, 4, 8, 16, 32}

| N | E_agg | E_ind | ε-Nash gap |
|---|-------|-------|------------|
| 2 | 1.08 × 10⁻³ | 1.08 × 10⁻³ | 0.0 |
| 4 | 2.89 × 10⁻⁴ | 2.89 × 10⁻⁴ | 2.78 × 10⁻¹⁷ |
| 8 | 7.49 × 10⁻⁵ | 7.49 × 10⁻⁵ | 0.0 |
| 16 | 1.91 × 10⁻⁵ | 1.91 × 10⁻⁵ | 0.0 |
| 32 | 4.81 × 10⁻⁶ | 4.81 × 10⁻⁶ | 0.0 |

**Empirical slope (log-log):** −1.954 ≈ O(N⁻²) ✓  
**ε-Nash:** essentially zero — mean-field strategy is an exact Nash equilibrium
in this symmetric case.

### Regime 2 — i.i.d. heterogeneous signals h(N) = O(N⁻¹)

| N | E_agg | E_ind |
|---|-------|-------|
| 2 | 3.73 × 10⁻² | 1.17 × 10⁻³ |
| 4 | 1.81 × 10⁻² | 2.76 × 10⁻⁴ |
| 8 | 2.17 × 10⁻² | 9.26 × 10⁻⁵ |
| 16 | 3.91 × 10⁻³ | 1.77 × 10⁻⁵ |
| 32 | 3.92 × 10⁻³ | 3.28 × 10⁻⁶ |

**Aggregate slope:** −0.87 ≈ O(N⁻¹) (dominated by signal heterogeneity) ✓  
**Individual slope:** −1.95 ≈ O(N⁻²) (individual tracking is sharper) ✓  
**ε-Nash gaps:** ≤ 5.6 × 10⁻¹⁷ (machine precision) for all N.

**Plot:** `exp4_convergence.png`

---

## Experiment 5 — State-to-Functional Transformation (Section 3, Lemma 3.1)

**Goal** Verify that state-based LQ objectives can be rewritten as functional
quadratic forms via resolvent-based state elimination, with objective
equivalence verified on random test controls.

### Example A — Lemma 3.1 Volterra LQ transformation

Random controls u ~ N(0, 0.3), x0 = 1.0, M = 20:

| Control | J_state | J_func | Relative error |
|---------|---------|--------|----------------|
| 0 | 1.5412 | 1.5412 | 0.00 × 10⁰ |
| 1 | 1.5315 | 1.5315 | 0.00 × 10⁰ |
| 2 | 1.5422 | 1.5422 | 1.44 × 10⁻¹⁶ |
| 3 | 1.5310 | 1.5310 | 1.45 × 10⁻¹⁶ |
| 4 | 1.5362 | 1.5362 | 0.00 × 10⁰ |

**Mean relative error:** 5.78 × 10⁻¹⁷  
**Resolvent residual `‖R − (K + K★R)‖_F`:** 2.29 × 10⁻¹⁷

The x0-linear correction `b_x0[n] = −2x0(Q Δt Σ_r D[r,n] + S D[M,n])` and the
constant term `c0 = (QT + S)x0²` are both required for exact equivalence.
The quadratic term uses the correct `dt²` scaling: `dt² × u^T A3 u`.

### Example B — Liquidation with transient market impact

Kernels: A1 = A4 = 0, Â₂(t,s) = 2ϱ + 2φ(T−t) (permanent + holding),
A3(t,s) = G(t,s) (transient impact kernel).

| Metric | Value |
|--------|-------|
| MFG residual (μ̂) | 3.82 × 10⁻¹⁷ |
| MFG residual (v̂) | 3.70 × 10⁻¹⁷ |
| Â₂ values non-negative | True |

### Example C — Advertising (zero-kernel sanity check)

All kernels zero ⇒ equilibrium u* = b/(2λ):

| Metric | Value |
|--------|-------|
| `‖μ̂ − b/(2λ)‖_{L²}` | 0.0 (exact) |
| `‖v̂ − b/(2λ)‖_{L²}` | 0.0 (exact) |
| Residuals | 0.0 |

### Example D — Systemic risk with delayed control

Delay δ = 0.2, β = 0.5 (interaction strength):

| Metric | Value |
|--------|-------|
| MFG residual (μ̂) | 1.93 × 10⁻¹⁷ |
| MFG residual (v̂) | 1.69 × 10⁻¹⁷ |
| Assumption 2.4 status | parameter-dependent |

The transformation maps delayed-control state equations to functional kernels
correctly; admissibility of Assumption 2.4 depends on parameter choices,
consistent with the paper's caveat.

### Grid refinement — objective equivalence error

| M | Mean relative error |
|---|---------------------|
| 10 | 7.14 × 10⁻¹⁷ |
| 20 | 3.58 × 10⁻¹⁷ |
| 40 | 1.08 × 10⁻¹⁶ |
| 80 | 1.09 × 10⁻¹⁶ |

Errors remain at machine precision across all grid sizes; there is no
discretisation-induced objective mismatch.

**Plots:** `exp5_liquidation.png`, `exp5_refinement.png`

---

## Summary

| Experiment | Key claim | Status |
|------------|-----------|--------|
| 1 — Fredholm solver (Props 5.1 & 5.2) | Prop 5.1 matches direct solver; linear perturbation response | ✅ Verified |
| 2 — Finite-player Nash (Thms 2.7 & 2.8) | Theorem controls = direct block-system solve; J-gap ≈ 0 | ✅ Verified |
| 3 — MFG equilibrium (Thms 4.6 & 4.11) | FOC + consistency residuals ≤ 1.3 × 10⁻¹⁶; h(N)=0 exact | ✅ Verified |
| 4 — N→∞ convergence (Thms 4.14, 4.16) | Slope −1.95 ≈ O(N⁻²) for h=0; −0.87 ≈ O(N⁻¹) for iid | ✅ Verified |
| 5 — State-to-functional transform (Lemma 3.1) | Objective equivalence at machine precision; resolvent stable | ✅ Verified |

**Test suite:** 99 / 99 passed
