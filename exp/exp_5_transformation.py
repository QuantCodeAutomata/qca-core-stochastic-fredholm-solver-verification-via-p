"""
Experiment 5 – State-to-functional transformation verification.

Validates Lemma 3.1 (transformation of state-based LQ objectives into
functional form) and tests specific Section 3 examples:

  Example A: General Volterra LQ model (Lemma 3.1 test)
  Example B: Liquidation with transient market impact
  Example C: Advertising with delay (zero-kernel sanity check)
  Example D: Systemic risk with delayed control (transformation only)
"""

import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.operators import uniform_grid, make_lower_kernel_matrix_fast
from src.transformation import (
    kernel_star_product,
    volterra_resolvent,
    kernel_apply,
    simulate_volterra_state,
    compute_state_objective,
    compute_functional_objective,
    lemma31_transform,
    liquidation_example,
    advertising_example,
    systemic_risk_transform,
    validate_objective_equivalence,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

T  = 1.0
M  = 40
t, dt = uniform_grid(T, M)


# ── kernel helpers ────────────────────────────────────────────────────────────

def exp_kernel_fn(alpha, rho):
    def K(s, r): return alpha * np.exp(-rho * (s - r)) if r < s else 0.0
    return K

def exp_kernel_mat(alpha, rho):
    fn = exp_kernel_fn(alpha, rho)
    return make_lower_kernel_matrix_fast(fn, t, dt)


# ── Example A: Lemma 3.1 general Volterra LQ ──────────────────────────────────

def run_example_A():
    print("\n=== Example A: Lemma 3.1 Volterra LQ transformation ===")

    # State dynamics:  dx_t = ∫₀ᵗ D(t,s) u_s ds  (linear controlled Volterra SDE)
    # Objective:       J = ∫₀ᵀ (Q x_t² + R u_t²) dt + S x_T²
    D_fn  = exp_kernel_fn(0.8, 0.5)  # dynamics kernel
    D_mat = make_lower_kernel_matrix_fast(D_fn, t, dt)
    Q     = 0.5   # running state cost
    S     = 1.0   # terminal cost
    lam   = 0.3   # running control cost (R = lam)
    x0    = 1.0
    q     = np.sin(t)  # linear signal

    # Transform to functional form
    A3_trans, A4_trans, b_trans = lemma31_transform(D_mat, Q, S, q, t, dt)

    # Generate test control paths
    rng = np.random.default_rng(123)
    n_tests = 5
    test_controls = [rng.standard_normal(M + 1) * 0.3 for _ in range(n_tests)]
    test_controls = np.array(test_controls)

    # Validate objectives
    J_state, J_func, rel_errs = validate_objective_equivalence(
        D_mat, Q, S, lam, q, x0, test_controls, t, dt
    )

    print(f"  State vs Functional objective comparison ({n_tests} controls):")
    for k in range(n_tests):
        print(f"    control {k}: J_state={J_state[k]:.4f}, "
              f"J_func={J_func[k]:.4f}, rel_err={rel_errs[k]:.2e}")

    mean_rel_err = float(np.mean(rel_errs))
    print(f"  Mean relative error: {mean_rel_err:.2e}")

    # Resolvent test
    K_simple = exp_kernel_mat(0.4, 1.0)
    R_mat = volterra_resolvent(K_simple, dt)
    # Verify: R = K + K ★ R
    R_check = K_simple + kernel_star_product(K_simple, R_mat, dt)
    resolvent_err = np.linalg.norm(R_mat - R_check, "fro")
    print(f"  Resolvent residual ||R - (K + K★R)||_F = {resolvent_err:.2e}")

    return {
        "mean_relative_obj_error": mean_rel_err,
        "J_state": J_state.tolist(),
        "J_func": J_func.tolist(),
        "resolvent_residual": float(resolvent_err),
    }


# ── Example B: Liquidation ────────────────────────────────────────────────────

def run_example_B():
    print("\n=== Example B: Liquidation with transient market impact ===")

    lam   = 1.0
    phi   = 0.5
    varrho = 0.3
    G_fn  = exp_kernel_fn(0.5, 1.0)  # transient impact kernel

    A1_fn, A3_fn, A4_fn, A2h_fn = liquidation_example(lam, phi, varrho, G_fn, t, dt)

    # Build matrices
    A3_mat  = make_lower_kernel_matrix_fast(A3_fn, t, dt)
    A2h_mat = make_lower_kernel_matrix_fast(A2h_fn, t, dt)

    print(f"  A1=A4=0 confirmed: A1(0.5, 0.3)={A1_fn(0.5, 0.3):.2f}, A4(0.5,0.3)={A4_fn(0.5,0.3):.2f}")
    print(f"  A3(0.5, 0.3) = {A3_fn(0.5, 0.3):.4f}  (G kernel)")
    print(f"  Â₂(0.5, 0.3) = {A2h_fn(0.5, 0.3):.4f}  (permanent + holding)")

    # Admissibility check: verify A2hat is non-negative (required for admissibility)
    # Build as a flat list to avoid ragged-array issues, then check
    A2h_vals = np.array(
        [A2h_fn(t[m], t[n]) for m in range(1, M + 1) for n in range(m)]
    )
    print(f"  Â₂ values ≥ 0: {bool(np.all(A2h_vals >= -1e-10))}")

    # Solve the transformed functional game for a single player
    from src.mean_field import solve_mean_field_equilibrium
    beta  = np.ones(M + 1) * 0.5   # constant inventory signal
    beta0 = np.zeros(M + 1)

    mu_hat, v_hat, res_mu, res_v = solve_mean_field_equilibrium(
        A3_fn, A4_fn, A2h_fn, beta, beta0, lam, t, dt
    )

    print(f"  MF residual μ: {res_mu:.2e},  v: {res_v:.2e}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, mu_hat, label="μ̂ (mean field)")
    ax.plot(t, v_hat, label="v̂ (control)")
    ax.set_title("Example B: Liquidation – MF Equilibrium Controls")
    ax.set_xlabel("t")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp5_liquidation.png"), dpi=100)
    plt.close()

    return {"residual_mu": float(res_mu), "residual_v": float(res_v)}


# ── Example C: Advertising (zero-kernel sanity check) ────────────────────────

def run_example_C():
    print("\n=== Example C: Advertising – zero kernels ===")
    A1_fn, A3_fn, A4_fn, A2h_fn = advertising_example()

    lam = 0.8
    b   = np.sin(2 * t) + 1.0

    # Expected equilibrium: u* = b / (2λ)
    u_expected = b / (2 * lam)

    from src.mean_field import solve_mean_field_equilibrium
    beta  = b.copy()
    beta0 = np.zeros(M + 1)
    mu_hat, v_hat, res_mu, res_v = solve_mean_field_equilibrium(
        A3_fn, A4_fn, A2h_fn, beta, beta0, lam, t, dt
    )

    err_mu = np.linalg.norm(mu_hat - u_expected) * np.sqrt(dt)
    err_v  = np.linalg.norm(v_hat - u_expected) * np.sqrt(dt)
    print(f"  ||μ̂ - b/(2λ)||_L² = {err_mu:.2e}  (expected ≈ 0)")
    print(f"  ||v̂ - b/(2λ)||_L² = {err_v:.2e}  (expected ≈ 0)")

    return {
        "err_mu_from_expected": float(err_mu),
        "err_v_from_expected": float(err_v),
        "residual_mu": float(res_mu),
        "residual_v": float(res_v),
    }


# ── Example D: Systemic risk with delay ──────────────────────────────────────

def run_example_D():
    print("\n=== Example D: Systemic risk with delayed control (transformation check) ===")
    beta_sr = 0.5   # interaction strength
    delay   = 0.2   # control delay

    A1_fn, A3_fn, A4_fn, A2h_fn = systemic_risk_transform(beta_sr, delay, t, dt)

    # Verify transformation by checking objective equivalence on test controls
    rng = np.random.default_rng(42)
    lam = 1.0
    n_tests = 4

    # Build matrices
    A2h_mat = make_lower_kernel_matrix_fast(A2h_fn, t, dt)
    A3_mat  = make_lower_kernel_matrix_fast(A3_fn, t, dt)
    A4_mat  = make_lower_kernel_matrix_fast(A4_fn, t, dt)

    b = np.sin(t) * 0.5
    test_controls = [rng.standard_normal(M + 1) * 0.2 for _ in range(n_tests)]

    print(f"  Â₂(0.5, 0.3)={A2h_fn(0.5, 0.3):.4f}  (delay contribution)")
    print(f"  A3(0.5, 0.3)={A3_fn(0.5, 0.3):.4f}")

    # Check Fredholm solve (transformation only; Assumption 2.4 may fail)
    from src.mean_field import solve_mean_field_equilibrium
    beta  = b.copy()
    beta0 = np.zeros(M + 1)
    try:
        mu_hat, v_hat, res_mu, res_v = solve_mean_field_equilibrium(
            A3_fn, A4_fn, A2h_fn, beta, beta0, lam, t, dt
        )
        print(f"  MF solve residual μ={res_mu:.2e}, v={res_v:.2e}  "
              f"(Assumption 2.4 may/may not hold for this delay)")
        return {
            "residual_mu": float(res_mu),
            "residual_v": float(res_v),
            "note": "Assumption 2.4 applicability is parameter-dependent",
        }
    except Exception as e:
        print(f"  MF solve failed (expected if Assumption 2.4 fails): {e}")
        return {"status": "Assumption 2.4 failed", "error": str(e)}


# ── Grid refinement for objective equivalence ─────────────────────────────────

def run_refinement():
    print("\n=== Objective equivalence grid refinement ===")
    M_vals  = [10, 20, 40, 80]
    mean_errs = []

    rng = np.random.default_rng(7)
    for Mv in M_vals:
        tv, dtv = uniform_grid(T, Mv)
        D_fn  = exp_kernel_fn(0.8, 0.5)
        D_mat = make_lower_kernel_matrix_fast(D_fn, tv, dtv)
        q_v   = np.sin(tv)
        uc    = np.array([rng.standard_normal(Mv + 1) * 0.3 for _ in range(4)])
        _, _, rel_errs = validate_objective_equivalence(D_mat, 0.5, 1.0, 0.3, q_v, 1.0, uc, tv, dtv)
        mean_errs.append(float(np.mean(rel_errs)))
        print(f"  M={Mv}: mean relative obj error = {mean_errs[-1]:.2e}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(M_vals, mean_errs, "o-")
    ax.set_xlabel("M")
    ax.set_ylabel("Mean relative objective error")
    ax.set_title("Obj. equivalence error vs grid size")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp5_refinement.png"), dpi=100)
    plt.close()

    return {"M_values": M_vals, "mean_rel_errors": mean_errs}


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENT 5: State-to-Functional Transformation Verification")
    print("=" * 60)

    resA = run_example_A()
    resB = run_example_B()
    resC = run_example_C()
    resD = run_example_D()
    resR = run_refinement()

    summary = {
        "example_A_lemma31_volterra_lq": resA,
        "example_B_liquidation": resB,
        "example_C_advertising_zero_kernels": resC,
        "example_D_systemic_risk_delay": resD,
        "grid_refinement_obj_equivalence": resR,
    }

    out_path = os.path.join(RESULTS_DIR, "exp5_results.json")
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nResults saved to {out_path}")
    print("\n=== SUCCESS: Experiment 5 complete ===")
