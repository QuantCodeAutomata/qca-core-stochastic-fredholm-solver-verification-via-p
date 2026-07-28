"""
Experiment 2 – Finite-player Nash equilibrium verification.

Verifies Theorems 2.7 (averaged control) and 2.8 (individual control)
for the N-player LQ game using three scenarios:

  Scenario 1: All kernels zero  →  trivial scaled-signal controls
  Scenario 2: Nontrivial exponential Volterra kernels
  Scenario 3: Liquidation-inspired kernels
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
from src.finite_player import (
    solve_nash_equilibrium,
    solve_coupled_direct,
    build_game_kernels,
)
from src.fredholm import compute_residual_direct

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── grid ──────────────────────────────────────────────────────────────────────
T   = 1.0
M   = 40
lam = 1.0
t, dt = uniform_grid(T, M)


# ── scenario helpers ─────────────────────────────────────────────────────────

def zero_kernel(s, r): return 0.0


def exp_kernel(alpha, rho):
    def K(s, r):
        return alpha * np.exp(-rho * (s - r)) if r < s else 0.0
    return K


def make_signals(N, rng, heterogeneous=False):
    if heterogeneous:
        return [np.sin(t + i * 0.3) + 0.2 * rng.standard_normal(M + 1) for i in range(N)]
    return [np.sin(t + i * 0.3) for i in range(N)]


# ── Scenario 1: zero kernels ──────────────────────────────────────────────────

def run_scenario_1(N=4):
    print(f"\n=== Scenario 1: All-zero kernels, N={N} ===")
    rng = np.random.default_rng(0)
    b_players = make_signals(N, rng)
    b0 = np.zeros(M + 1)

    u_bar, u_players, cons_err = solve_nash_equilibrium(
        zero_kernel, zero_kernel, zero_kernel, zero_kernel,
        b_players, b0, lam, t, dt
    )

    # Expected: u^i = b^i / (2λ), ū = b̄ / (2λ)
    b_bar = np.mean(b_players, axis=0)
    u_bar_expected = b_bar / (2 * lam)

    disc = np.linalg.norm(u_bar - u_bar_expected) * np.sqrt(dt)
    print(f"  ||ū - b̄/(2λ)||_L²    = {disc:.2e}  (expected ≈ 0)")
    print(f"  Consistency error     = {cons_err:.2e}")

    for i, (u_i, b_i) in enumerate(zip(u_players, b_players)):
        u_i_exp = b_i / (2 * lam)
        err_i = np.linalg.norm(u_i - u_i_exp) * np.sqrt(dt)
        print(f"  Player {i}: ||u^i - b^i/(2λ)||_L² = {err_i:.2e}")

    return {
        "disc_avg_from_expected": float(disc),
        "consistency_error": float(cons_err),
    }


# ── Scenario 2: nontrivial kernels ────────────────────────────────────────────

def run_scenario_2(N_values=None):
    if N_values is None:
        N_values = [2, 5, 10]
    print(f"\n=== Scenario 2: Nontrivial exponential kernels ===")
    rng = np.random.default_rng(42)

    A1  = exp_kernel(0.3, 1.5)
    A3  = exp_kernel(0.4, 1.0)
    A4  = exp_kernel(0.2, 0.8)
    A2h = exp_kernel(0.1, 2.0)

    results = []
    for N in N_values:
        b_players = make_signals(N, rng, heterogeneous=True)
        b0        = 0.1 * np.sin(2 * t)

        # Theorem-based solution
        u_bar, u_players, cons_err = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, b0, lam, t, dt
        )

        # Direct coupled solve
        u_direct = solve_coupled_direct(
            A1, A3, A4, A2h, b_players, b0, lam, N, t, dt
        )

        # Discrepancy between theorem and direct
        diffs = [np.linalg.norm(u_players[i] - u_direct[i]) * np.sqrt(dt)
                 for i in range(N)]
        avg_diff = float(np.mean(diffs))
        max_diff = float(np.max(diffs))

        # Check average control consistency
        u_dir_bar = np.mean(u_direct, axis=0)
        bar_disc  = float(np.linalg.norm(u_dir_bar - u_bar) * np.sqrt(dt))

        print(f"  N={N}: avg||u^i_thm - u^i_dir|| = {avg_diff:.2e},"
              f" max = {max_diff:.2e}, ū consistency = {bar_disc:.2e}")

        results.append({
            "N": N,
            "avg_discrepancy": avg_diff,
            "max_discrepancy": max_diff,
            "bar_consistency": bar_disc,
            "consistency_error": float(cons_err),
        })

    # Plot for N=5
    N = 5
    b_players = make_signals(N, rng, heterogeneous=True)
    b0 = 0.1 * np.sin(2 * t)
    u_bar, u_players, _ = solve_nash_equilibrium(A1, A3, A4, A2h, b_players, b0, lam, t, dt)
    u_direct = solve_coupled_direct(A1, A3, A4, A2h, b_players, b0, lam, N, t, dt)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for i in range(min(N, 5)):
        axes[0].plot(t, u_players[i], alpha=0.7, label=f"u^{i+1} thm")
        axes[0].plot(t, u_direct[i], linestyle=":", alpha=0.7)
    axes[0].set_title(f"Scenario 2: Individual controls (N={N})")
    axes[0].set_xlabel("t")
    axes[0].plot([], [], "k-", label="theorem")
    axes[0].plot([], [], "k:", label="direct")
    axes[0].legend(fontsize=8)

    axes[1].plot(t, u_bar, label="ū theorem")
    axes[1].plot(t, np.mean(u_direct, axis=0), linestyle="--", label="ū direct")
    axes[1].set_title(f"Scenario 2: Average control (N={N})")
    axes[1].set_xlabel("t")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp2_scenario2.png"), dpi=100)
    plt.close()
    print("  Saved: results/exp2_scenario2.png")

    return results


# ── Scenario 3: Nash deviation check ─────────────────────────────────────────

def run_nash_deviation_check(N=5):
    """Verify no profitable unilateral deviation via best-response FOC solve.

    The best-response FOC for player i (others fixed) is derived from the
    same block system as ``solve_coupled_direct``:

        diag_block  u_opt = (b_i + b0/N) - off_block · Σ_{j≠i} u_j

    where
        diag_block = 2λ I + G + G^T
        off_block  = ((A1/N + A3) + (A1^T/N + A4^T)) / N

    If the theorem-based Nash control IS the equilibrium, u_opt ≈ u_i^Nash,
    and the quadratic deviation gap ½(u_opt−u_cur)^T·diag_block·(u_opt−u_cur)
    should be ≈ 0.
    """
    print(f"\n=== Nash deviation check (N={N}) ===")

    rng = np.random.default_rng(99)
    A1  = exp_kernel(0.2, 1.0)
    A3  = exp_kernel(0.3, 0.8)
    A4  = exp_kernel(0.15, 0.6)
    A2h = exp_kernel(0.05, 1.5)

    b_players = make_signals(N, rng, heterogeneous=True)
    b0 = np.zeros(M + 1)

    u_bar, u_players, cons_err = solve_nash_equilibrium(
        A1, A3, A4, A2h, b_players, b0, lam, t, dt
    )

    from src.operators import make_lower_kernel_matrix_fast
    A1_mat  = make_lower_kernel_matrix_fast(A1, t, dt)
    A3_mat  = make_lower_kernel_matrix_fast(A3, t, dt)
    A4_mat  = make_lower_kernel_matrix_fast(A4, t, dt)
    A2h_mat = make_lower_kernel_matrix_fast(A2h, t, dt)
    A1_T    = A1_mat.T
    A4_T    = A4_mat.T

    G_mat   = A1_mat / N**2 + (A3_mat + A4_mat) / N + A2h_mat
    G_T     = G_mat.T

    # Matches the block system in solve_coupled_direct exactly
    diag_block = 2 * lam * np.eye(M + 1) + G_mat + G_T
    off_block  = ((A1_mat / N + A3_mat) + (A1_T / N + A4_T)) / N

    gaps = []
    for i_test in range(min(N, 3)):
        # Sum of controls for all other players
        sum_others = sum(u_players[j] for j in range(N) if j != i_test)

        rhs   = (b_players[i_test] + b0 / N) - off_block @ sum_others
        u_opt = np.linalg.solve(diag_block, rhs)

        # J gap: ½(u_opt−u_cur)^T diag_block (u_opt−u_cur) · dt
        diff  = u_opt - u_players[i_test]
        gap   = 0.5 * float(diff @ diag_block @ diff) * dt
        gaps.append(gap)
        ctrl_diff = float(np.linalg.norm(diff) * np.sqrt(dt))
        print(f"  Player {i_test}: control ||u_opt−u_Nash||_L² = {ctrl_diff:.2e}, "
              f"J-gap = {gap:.2e}  (should be ≈ 0)")

    return {"deviation_gaps": gaps, "consistency_error": float(cons_err)}


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENT 2: Finite-Player Nash Equilibrium Verification")
    print("=" * 60)

    res1 = run_scenario_1(N=4)
    res2 = run_scenario_2(N_values=[2, 5, 10])
    res3 = run_nash_deviation_check(N=5)

    summary = {
        "scenario_1_zero_kernels": res1,
        "scenario_2_nontrivial_kernels": res2,
        "scenario_3_nash_deviation": res3,
    }

    out_path = os.path.join(RESULTS_DIR, "exp2_results.json")
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nResults saved to {out_path}")
    print("\n=== SUCCESS: Experiment 2 complete ===")
