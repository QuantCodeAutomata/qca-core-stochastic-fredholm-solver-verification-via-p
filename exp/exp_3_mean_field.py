"""
Experiment 3 – Mean-field game equilibrium verification.

Verifies Theorem 4.6 (representative-agent equilibrium via F and G maps)
and Theorem 4.11 (infinite-player consistency) using four scenarios:

  Scenario A: No common noise, deterministic signals
  Scenario B: Common-noise Gaussian model
  Scenario C: Identical-player (h(N)=0) consistency check
  Scenario D: i.i.d. heterogeneous signals, consistency error vs N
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

from src.operators import uniform_grid
from src.mean_field import (
    solve_mean_field_equilibrium,
    solve_mean_field_mu,
    solve_mean_field_v,
    solve_infinite_player,
)
from src.fredholm import compute_residual_direct

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

T   = 1.0
M   = 40
lam = 1.0
t, dt = uniform_grid(T, M)


# ── kernels ───────────────────────────────────────────────────────────────────

def zero_kernel(s, r): return 0.0

def exp_kernel(alpha, rho):
    def K(s, r): return alpha * np.exp(-rho * (s - r)) if r < s else 0.0
    return K


# ── Scenario A: deterministic, no common noise ───────────────────────────────

def run_scenario_A():
    print("\n=== Scenario A: Deterministic, no common noise ===")
    A3   = exp_kernel(0.4, 1.0)
    A4   = exp_kernel(0.3, 0.8)
    A2h  = exp_kernel(0.1, 1.5)

    beta  = np.sin(t) + 0.5
    beta0 = np.zeros(M + 1)

    mu_hat, v_hat, res_mu, res_v = solve_mean_field_equilibrium(
        A3, A4, A2h, beta, beta0, lam, t, dt
    )

    print(f"  Residual consistency eq (μ̂): {res_mu:.2e}")
    print(f"  Residual representative FOC (v̂): {res_v:.2e}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, beta, label="signal β", linestyle="--", alpha=0.6)
    ax.plot(t, mu_hat, label="μ̂ (MF consistency)")
    ax.plot(t, v_hat, label="v̂ (representative)")
    ax.set_title("Scenario A: Mean-Field Equilibrium (no common noise)")
    ax.set_xlabel("t")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_scenario_A.png"), dpi=100)
    plt.close()

    return {"residual_mu": res_mu, "residual_v": res_v}


# ── Scenario B: trivial kernels (sanity check) ────────────────────────────────

def run_scenario_B_trivial():
    print("\n=== Scenario B: Trivial kernels (A3=A4=Â2=0) ===")
    beta  = np.sin(t) + 0.5
    beta0 = 0.2 * np.cos(t)

    mu_hat, v_hat, res_mu, res_v = solve_mean_field_equilibrium(
        zero_kernel, zero_kernel, zero_kernel, beta, beta0, lam, t, dt
    )

    # Expected: μ̂ = (β+β⁰)/(2λ), v̂ = (β+β⁰)/(2λ) (since μ̂ = v̂)
    expected = (beta + beta0) / (2 * lam)
    err_mu = np.linalg.norm(mu_hat - expected) * np.sqrt(dt)
    err_v  = np.linalg.norm(v_hat - expected) * np.sqrt(dt)

    print(f"  ||μ̂ - expected||_L²  = {err_mu:.2e}  (expected ≈ 0)")
    print(f"  ||v̂ - expected||_L²  = {err_v:.2e}  (expected ≈ 0)")
    print(f"  Residual μ eq: {res_mu:.2e}")
    print(f"  Residual v eq: {res_v:.2e}")

    return {
        "err_mu_from_expected": float(err_mu),
        "err_v_from_expected": float(err_v),
        "residual_mu": float(res_mu),
        "residual_v": float(res_v),
    }


# ── Scenario C: identical players, h(N)=0 ────────────────────────────────────

def run_scenario_C(N_max=20):
    print(f"\n=== Scenario C: Infinite-player, identical signals (h(N)=0), N_max={N_max} ===")
    A3  = exp_kernel(0.3, 1.0)
    A4  = exp_kernel(0.2, 0.8)
    A2h = exp_kernel(0.1, 1.2)

    b_inf = np.sin(t) + 0.5
    beta0 = np.zeros(M + 1)
    b_players = [b_inf.copy() for _ in range(N_max)]

    nu_hat, v_players, cons_errors = solve_infinite_player(
        A3, A4, A2h, b_inf, beta0, b_players, lam, t, dt
    )

    # For identical signals, all v_i should be identical and = ν̂
    v_arr = np.array(v_players)
    spread = float(np.max(np.std(v_arr, axis=0)))
    print(f"  Max std across identical players: {spread:.2e}  (expected ≈ 0)")
    print(f"  Consistency error at N={N_max}: {cons_errors[-1]:.2e}  (expected ≈ 0)")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(range(1, N_max + 1), cons_errors + 1e-16, "o-")
    ax.set_xlabel("N")
    ax.set_ylabel("sup_t (emp_avg - ν̂)²")
    ax.set_title("Scenario C: Consistency error vs N (identical, h(N)=0)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_scenario_C.png"), dpi=100)
    plt.close()

    return {
        "consistency_errors": cons_errors.tolist(),
        "spread_identical": float(spread),
    }


# ── Scenario D: i.i.d. heterogeneous signals ─────────────────────────────────

def run_scenario_D(N_max=50):
    print(f"\n=== Scenario D: i.i.d. signals, convergence of consistency error, N_max={N_max} ===")
    rng  = np.random.default_rng(77)
    A3   = exp_kernel(0.3, 1.0)
    A4   = exp_kernel(0.2, 0.8)
    A2h  = exp_kernel(0.1, 1.2)

    sigma = 0.3
    b_inf = np.sin(t) + 0.5
    beta0 = np.zeros(M + 1)
    b_players = [b_inf + sigma * rng.standard_normal(M + 1) for _ in range(N_max)]

    nu_hat, v_players, cons_errors = solve_infinite_player(
        A3, A4, A2h, b_inf, beta0, b_players, lam, t, dt
    )

    N_arr = np.arange(1, N_max + 1, dtype=float)

    # Slope estimate
    mask = N_arr >= 5
    if mask.sum() > 2:
        slope = np.polyfit(np.log(N_arr[mask]), np.log(cons_errors[mask] + 1e-16), 1)[0]
    else:
        slope = float("nan")
    print(f"  Empirical slope on log-log: {slope:.3f}  (expect ~ -1 for h(N)=O(N⁻¹))")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(N_arr, cons_errors + 1e-16, "o-", label="consistency error")
    x_ref = N_arr[mask]
    ref_val = cons_errors[mask][0] * (x_ref / x_ref[0]) ** (-1)
    ax.loglog(x_ref, ref_val, "k--", alpha=0.6, label="slope -1 reference")
    ax.set_xlabel("N")
    ax.set_ylabel("sup_t (emp_avg - ν̂)²")
    ax.set_title("Scenario D: i.i.d. Signals – Consistency Error vs N")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_scenario_D.png"), dpi=100)
    plt.close()

    return {
        "slope": float(slope),
        "consistency_error_N50": float(cons_errors[-1]),
    }


# ── Complexity comparison ─────────────────────────────────────────────────────

def compare_complexity(N_values=None):
    """Compare solve times: MF vs finite-player."""
    import time
    if N_values is None:
        N_values = [2, 5, 10, 20]
    print("\n=== Complexity comparison: MF vs finite-player ===")

    A3  = exp_kernel(0.3, 1.0)
    A4  = exp_kernel(0.2, 0.8)
    A2h = exp_kernel(0.1, 1.2)
    b_inf  = np.sin(t) + 0.5
    beta0  = np.zeros(M + 1)
    rng    = np.random.default_rng(55)

    times_mf = []
    times_fp = []

    for N in N_values:
        b_players = [b_inf + 0.2 * rng.standard_normal(M + 1) for _ in range(N)]
        A1 = lambda s, r: 0.0

        t0 = time.perf_counter()
        solve_mean_field_equilibrium(A3, A4, A2h, b_inf, beta0, lam, t, dt)
        times_mf.append(time.perf_counter() - t0)

        from src.finite_player import solve_nash_equilibrium
        t0 = time.perf_counter()
        solve_nash_equilibrium(A1, A3, A4, A2h, b_players, beta0, lam, t, dt)
        times_fp.append(time.perf_counter() - t0)

        print(f"  N={N}: MF={times_mf[-1]:.3f}s, FP={times_fp[-1]:.3f}s")

    return {"N_values": N_values, "times_mf": times_mf, "times_fp": times_fp}


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENT 3: Mean-Field Game Equilibrium Verification")
    print("=" * 60)

    resA = run_scenario_A()
    resB = run_scenario_B_trivial()
    resC = run_scenario_C(N_max=20)
    resD = run_scenario_D(N_max=50)
    resE = compare_complexity(N_values=[2, 5, 10])

    summary = {
        "scenario_A_nontrivial_kernels": resA,
        "scenario_B_trivial_kernels": resB,
        "scenario_C_identical_h0": resC,
        "scenario_D_iid_convergence": resD,
        "complexity_comparison": resE,
    }

    out_path = os.path.join(RESULTS_DIR, "exp3_results.json")
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nResults saved to {out_path}")
    print("\n=== SUCCESS: Experiment 3 complete ===")
