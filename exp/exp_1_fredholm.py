"""
Experiment 1 – Core stochastic Fredholm solver verification.

Verifies Proposition 5.1 (semi-explicit solution) and Proposition 5.2
(stability under perturbations) using four synthetic scenarios:

  Scenario A: K=L=0  →  v=f exactly
  Scenario B: nontrivial Volterra kernels, deterministic f
  Scenario C: stochastic forcing with closed-form E_t[f_r]
  Scenario D: perturbation sweep over eps grid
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
from src.fredholm import (
    solve_fredholm_direct,
    solve_fredholm_prop51,
    compute_residual_direct,
    compute_volterra_residual,
    perturbation_study,
    grid_refinement_study,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── parameters ────────────────────────────────────────────────────────────────

T      = 1.0
M      = 50       # grid points
alpha  = 0.5      # K kernel amplitude
rho    = 1.0      # K kernel decay
eta    = 0.3      # L kernel amplitude
gamma  = 0.8      # L kernel decay
c_const = 0.5

t, dt = uniform_grid(T, M)


# ── kernel definitions ────────────────────────────────────────────────────────

def K_zero(s, r):   return 0.0
def L_zero(s, r):   return 0.0

def K_B(s, r):
    return alpha * np.exp(-rho * (s - r)) if r < s else 0.0

def L_B(s, r):
    # L(r, t) = eta * exp(-gamma * (r - t)) * 1_{t < r}
    # Called as L(r, t) → L(s, r) where s is future time, r is current time
    return eta * np.exp(-gamma * (s - r)) if r < s else 0.0


# ── Scenario A: trivial K=L=0 ─────────────────────────────────────────────────

def run_scenario_A():
    print("\n=== Scenario A: K=L=0 (v should equal f exactly) ===")
    f = np.sin(np.pi * t) + c_const

    v_dir = solve_fredholm_direct(K_zero, L_zero, f, t, dt)
    v_p51, a51, B51, conds = solve_fredholm_prop51(K_zero, L_zero, f, t, dt)

    err_dir   = np.max(np.abs(v_dir - f))
    err_p51   = np.max(np.abs(v_p51 - f))
    res_dir   = np.linalg.norm(compute_residual_direct(v_dir, f, K_zero, L_zero, t, dt)) * np.sqrt(dt)
    res_p51   = np.linalg.norm(compute_residual_direct(v_p51, f, K_zero, L_zero, t, dt)) * np.sqrt(dt)
    disc      = np.linalg.norm(v_dir - v_p51) * np.sqrt(dt)

    print(f"  L∞(v_dir - f)  = {err_dir:.2e}  (expected ≈ 0)")
    print(f"  L∞(v_p51 - f)  = {err_p51:.2e}  (expected ≈ 0)")
    print(f"  Residual direct   = {res_dir:.2e}")
    print(f"  Residual prop51   = {res_p51:.2e}")
    print(f"  Discrepancy       = {disc:.2e}")

    return {
        "err_direct": float(err_dir),
        "err_prop51": float(err_p51),
        "residual_direct": float(res_dir),
        "residual_prop51": float(res_p51),
        "discrepancy": float(disc),
    }


# ── Scenario B: nontrivial Volterra kernels ────────────────────────────────────

def run_scenario_B():
    print("\n=== Scenario B: nontrivial Volterra kernels ===")
    f = np.sin(t) + c_const

    v_dir = solve_fredholm_direct(K_B, L_B, f, t, dt)
    v_p51, a51, B51, conds = solve_fredholm_prop51(K_B, L_B, f, t, dt)

    res_dir = np.linalg.norm(compute_residual_direct(v_dir, f, K_B, L_B, t, dt)) * np.sqrt(dt)
    res_p51 = np.linalg.norm(compute_residual_direct(v_p51, f, K_B, L_B, t, dt)) * np.sqrt(dt)
    disc    = np.linalg.norm(v_dir - v_p51) * np.sqrt(dt)
    cond_max = float(np.max(conds[:-1]))  # last has size 0

    print(f"  Residual direct   = {res_dir:.2e}")
    print(f"  Residual prop51   = {res_p51:.2e}")
    print(f"  Discrepancy       = {disc:.2e}")
    print(f"  Max cond(D_t)     = {cond_max:.2e}")

    # Plot solutions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(t, f, label="f (forcing)", linestyle="--")
    axes[0].plot(t, v_dir, label="v direct", alpha=0.8)
    axes[0].plot(t, v_p51, label="v prop51", linestyle=":", linewidth=2)
    axes[0].set_title("Scenario B: Solutions")
    axes[0].set_xlabel("t")
    axes[0].legend()

    axes[1].semilogy(t[:-1], conds[:-1], marker="o", markersize=3)
    axes[1].set_title("Condition numbers cond(D_t)")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("cond(D_t)")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_scenario_B.png"), dpi=100)
    plt.close()
    print("  Saved: results/exp1_scenario_B.png")

    return {
        "residual_direct": float(res_dir),
        "residual_prop51": float(res_p51),
        "discrepancy": float(disc),
        "max_cond_Dt": cond_max,
        "cond_nums": conds.tolist(),
    }


# ── Scenario C: stochastic forcing ───────────────────────────────────────────

def run_scenario_C():
    """Stochastic f_t = m(t) + sigma_f * W_t with E_t[f_r] = m(r) + sigma_f * W_t for r >= t.

    Since E_t[f_r] = m(r) + sigma_f * W_t (Brownian motion), and we want a
    deterministic benchmark, we use a single sample path and compute the
    conditional-expectation matrix analytically.

    For simplicity, we take sigma_f=0 so f is deterministic and compare
    with a scalar W_t path in the conditional expectation.
    """
    print("\n=== Scenario C: stochastic forcing (Brownian) ===")
    np.random.seed(2024)
    sigma_f = 0.2
    m = lambda s: np.sin(s) + c_const  # deterministic part

    # Sample a Brownian path
    dW = np.random.randn(M) * np.sqrt(dt)
    W  = np.concatenate([[0.0], np.cumsum(dW)])

    # Forcing on sample path
    f = np.vectorize(m)(t) + sigma_f * W

    # E_t[f_r] = m(r) + sigma_f * W_t  for r >= t
    # Build E_f_matrix[m_idx, n_idx] = m(t[n_idx]) + sigma_f * W[m_idx]
    E_f_mat = np.outer(sigma_f * W, np.ones(M + 1)) + np.vectorize(m)(t)[np.newaxis, :]
    # Only for n >= m:
    for m_idx in range(M + 1):
        for n_idx in range(m_idx):
            E_f_mat[m_idx, n_idx] = f[n_idx]  # past: already known

    # For the deterministic (unconditional) comparison, use direct solver
    v_dir = solve_fredholm_direct(K_B, L_B, f, t, dt)

    # Prop 5.1 with conditional expectations
    v_p51_stoch, a51, B51, conds = solve_fredholm_prop51(K_B, L_B, f, t, dt, E_f_matrix=E_f_mat)

    # Prop 5.1 without conditional expectations (deterministic baseline)
    v_p51_det, *_ = solve_fredholm_prop51(K_B, L_B, f, t, dt)

    disc_stoch_det = np.linalg.norm(v_p51_stoch - v_p51_det) * np.sqrt(dt)
    res_dir = np.linalg.norm(compute_residual_direct(v_dir, f, K_B, L_B, t, dt)) * np.sqrt(dt)

    print(f"  Residual direct       = {res_dir:.2e}")
    print(f"  ||v_stoch - v_det||   = {disc_stoch_det:.2e}  (effect of conditional E)")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, f, label="f(t)", linestyle="--", alpha=0.6)
    ax.plot(t, v_dir, label="v direct")
    ax.plot(t, v_p51_stoch, label="v prop51 (stoch E_t)", linestyle=":")
    ax.set_title("Scenario C: Stochastic Forcing")
    ax.set_xlabel("t")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_scenario_C.png"), dpi=100)
    plt.close()
    print("  Saved: results/exp1_scenario_C.png")

    return {
        "residual_direct": float(res_dir),
        "disc_stoch_vs_det": float(disc_stoch_det),
    }


# ── Scenario D: perturbation study ────────────────────────────────────────────

def run_scenario_D():
    print("\n=== Scenario D: Perturbation study (Proposition 5.2) ===")
    f = np.sin(t) + c_const

    # Perturbation directions
    def dK(s, r):
        return 0.1 * np.exp(-2 * (s - r)) if r < s else 0.0

    def dL(s, r):
        return 0.05 * np.exp(-(s - r)) if r < s else 0.0

    df = 0.1 * np.cos(2 * np.pi * t)

    eps_values = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2])

    results = perturbation_study(K_B, L_B, f, t, dt, dK, dL, df, eps_values)

    print(f"  Slope v vs K: {results['slope_v_vs_K']:.3f}  (expect ~1)")
    print(f"  Slope v vs L: {results['slope_v_vs_L']:.3f}  (expect ~1)")
    print(f"  Slope v vs f: {results['slope_v_vs_f']:.3f}  (expect ~1)")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    labels = [("delta_K", "ΔK"), ("delta_L", "ΔL"), ("delta_f", "Δf")]
    for ax, (key, label) in zip(axes, labels):
        dx = results[key]
        dy = results["delta_v"]
        mask = (dx > 0) & (dy > 0)
        if mask.sum() > 1:
            ax.loglog(dx[mask], dy[mask], "o-")
            # reference slope-1 line
            x_ref = np.array([dx[mask].min(), dx[mask].max()])
            ax.loglog(x_ref, dy[mask].min() / dx[mask].min() * x_ref, "k--", alpha=0.5, label="slope 1")
        ax.set_xlabel(f"||{label}||")
        ax.set_ylabel("||Δv||")
        ax.set_title(f"||Δv|| vs ||{label}||")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_perturbation.png"), dpi=100)
    plt.close()
    print("  Saved: results/exp1_perturbation.png")

    return results


# ── Grid refinement ────────────────────────────────────────────────────────────

def run_grid_refinement():
    print("\n=== Grid refinement study ===")
    M_vals = [10, 20, 40, 80, 160]

    # For Scenario B, exact solution unknown; use M=320 as reference
    t_ref, dt_ref = uniform_grid(T, 320)
    f_ref = np.sin(t_ref) + c_const
    v_ref_full = solve_fredholm_direct(K_B, L_B, f_ref, t_ref, dt_ref)

    # Interpolate to coarse grids and compare
    L2_dir, L2_p51, Linf_dir, Linf_p51 = [], [], [], []

    for Mv in M_vals:
        tv, dtv = uniform_grid(T, Mv)
        fv = np.sin(tv) + c_const
        v_dir = solve_fredholm_direct(K_B, L_B, fv, tv, dtv)
        v_p51, *_ = solve_fredholm_prop51(K_B, L_B, fv, tv, dtv)
        # Reference at same points
        v_ref = np.interp(tv, t_ref, v_ref_full)
        L2_dir.append(np.linalg.norm(v_dir - v_ref) * np.sqrt(dtv))
        L2_p51.append(np.linalg.norm(v_p51 - v_ref) * np.sqrt(dtv))
        Linf_dir.append(np.max(np.abs(v_dir - v_ref)))
        Linf_p51.append(np.max(np.abs(v_p51 - v_ref)))

    L2_dir  = np.array(L2_dir)
    L2_p51  = np.array(L2_p51)
    M_arr   = np.array(M_vals, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(M_arr, L2_dir,  "o-", label="direct L²")
    ax.loglog(M_arr, L2_p51, "s--", label="prop51 L²")
    ax.set_xlabel("M (grid size)")
    ax.set_ylabel("L² error vs reference")
    ax.set_title("Grid refinement convergence")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_refinement.png"), dpi=100)
    plt.close()
    print("  Saved: results/exp1_refinement.png")

    df_ref = pd.DataFrame({
        "M": M_vals,
        "L2_direct": L2_dir,
        "L2_prop51": L2_p51,
        "Linf_direct": Linf_dir,
        "Linf_prop51": Linf_p51,
    })
    print(df_ref.to_string(index=False))
    return {"M_values": M_vals, "L2_direct": L2_dir.tolist(), "L2_prop51": L2_p51.tolist()}


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENT 1: Fredholm Solver Verification")
    print("=" * 60)

    res_A = run_scenario_A()
    res_B = run_scenario_B()
    res_C = run_scenario_C()
    res_D = run_scenario_D()
    res_R = run_grid_refinement()

    # ── summary table ──────────────────────────────────────────────────────────
    summary = {
        "scenario_A": res_A,
        "scenario_B": res_B,
        "scenario_C": res_C,
        "scenario_D": {
            "slope_v_vs_K": res_D["slope_v_vs_K"],
            "slope_v_vs_L": res_D["slope_v_vs_L"],
            "slope_v_vs_f": res_D["slope_v_vs_f"],
        },
        "grid_refinement": res_R,
    }

    out_path = os.path.join(RESULTS_DIR, "exp1_results.json")
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nResults saved to {out_path}")

    print("\n=== SUCCESS: Experiment 1 complete ===")
