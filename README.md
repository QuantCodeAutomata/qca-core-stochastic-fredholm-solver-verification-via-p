# Stochastic Fredholm Solver Verification

Numerical verification of the stochastic Fredholm integral equation framework
for mean-field games, implementing and testing the propositions and theorems
from the paper on linear-quadratic mean-field games via Fredholm operators.

## Overview

Five experiments are implemented:

| Exp | Title | Key Result |
|-----|-------|-----------|
| 1 | Fredholm solver (Prop 5.1 & 5.2) | Semi-explicit solver agrees with direct solve; stability verified |
| 2 | Finite-player Nash equilibrium (Thm 2.7 & 2.8) | Theorem-based controls match coupled direct solve |
| 3 | Mean-field equilibrium (Thm 4.6 & 4.11) | Consistency and FOC residuals < 1e-8; infinite-player convergence |
| 4 | Finite-to-MF convergence (Thm 4.14, 4.16, Cor 4.17) | O(N⁻²) identical, O(N⁻¹) iid; ε-Nash gap decays |
| 5 | State-to-functional transformation (Lemma 3.1) | Objective equivalence; resolvent and star-product algebra |

## Repository Structure

```
├── data/               # Data directory (synthetic, generated at runtime)
├── src/                # Core implementation
│   ├── operators.py    # Kernel matrix builders (Nyström quadrature)
│   ├── fredholm.py     # Prop 5.1 solver + direct solver + diagnostics
│   ├── finite_player.py# N-player LQ game (Thm 2.7 & 2.8)
│   ├── mean_field.py   # Mean-field equilibrium (Thm 4.6 & 4.11)
│   ├── objectives.py   # Quadratic objective functions
│   ├── convergence.py  # Convergence study (Thm 4.14, 4.16, Cor 4.17)
│   └── transformation.py # State-to-functional (Lemma 3.1)
├── exp/                # Experiment scripts
│   ├── exp_1_fredholm.py
│   ├── exp_2_finite_player.py
│   ├── exp_3_mean_field.py
│   ├── exp_4_convergence.py
│   └── exp_5_transformation.py
├── tests/              # Pytest test suite
│   ├── test_fredholm.py
│   ├── test_finite_player.py
│   ├── test_mean_field.py
│   ├── test_convergence.py
│   └── test_transformation.py
├── results/            # Output figures, tables, metrics
│   └── RESULTS.md
└── README.md
```

## Setup and Usage

```bash
pip install numpy scipy matplotlib seaborn pandas cvxpy pytest
```

### Run all experiments

```bash
python exp/exp_1_fredholm.py
python exp/exp_2_finite_player.py
python exp/exp_3_mean_field.py
python exp/exp_4_convergence.py
python exp/exp_5_transformation.py
```

### Run tests

```bash
pytest tests/ -v
```

## Mathematical Background

The core equation is the stochastic Fredholm equation of the second kind:

```
v_t = f_t - ∫₀ᵗ K(t,r) v_r dr - ∫ₜᵀ L(r,t) E_t[v_r] dr
```

**Proposition 5.1** provides a semi-explicit solution via:
1. For each `t_m`, build `D_m = I + K_t + L_t*` on the future sub-grid.
2. Compute `a_m` using `D_m⁻¹`.
3. Assemble lower-triangular Volterra kernel `B`.
4. Solve the Volterra equation `v = (I - B)⁻¹ a`.

**Proposition 5.2** establishes stability: perturbations in `K`, `L`, `f`
propagate to `v` with approximately linear response.

## Kernels

All kernels satisfy the Volterra (causal) condition: `K(t,s) = 0` for `s ≥ t`.
Quadrature follows the Nyström / trapezoidal rule with uniform step `Δt = T/M`.

## Results

See `results/RESULTS.md` for a summary of all experimental outcomes.
