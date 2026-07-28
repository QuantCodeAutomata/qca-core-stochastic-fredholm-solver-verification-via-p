"""
Experiment 4 – Finite-player to mean-field convergence.

Quantitatively tests Theorems 4.14 and 4.16 / Corollary 4.17:
  - Regime 1: h(N)=0 (identical signals) → O(N⁻²) aggregate/individual error
  - Regime 2: h(N)=O(N⁻¹) (i.i.d. signals) → O(N⁻¹) errors

Measures:
  E_N^{agg} = sup_t (ν̂_t - (1/N)Σ û^{i,N}_t)²
  E_N^{ind} = sup_i sup_t (û^{i,N}_t - v̂^i_t)²
  ε_N       = unilateral deviation gain (via cvxpy)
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
from src.convergence import run_convergence_study

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

T   = 1.0
M   = 30   # smaller grid for speed with many N values
lam = 1.0
t, dt = uniform_grid(T, M)

N_values = [2, 4, 8, 16, 32]


# ── kernel definitions ────────────────────────────────────────────────────────

def zero_kernel(s, r): return 0.0

def exp_kernel(alpha, rho):
    def K(s, r): return alpha * np.exp(-rho * (s - r)) if r < s else 0.0
    return K


A1  = exp_kernel(0.2, 1.0)
A3  = exp_kernel(0.3, 0.8)
A4  = exp_kernel(0.15, 0.6)
A2h = exp_kernel(0.05, 1.5)


# ── Regime 1: h(N)=0 ─────────────────────────────────────────────────────────

def run_regime_1():
    print("\n=== Regime 1: h(N)=0 (identical signals) ===")
    results = run_convergence_study(
        A1, A3, A4, A2h, lam, T, t, dt,
        N_values=N_values,
        regime="identical",
        rng_seed=0,
    )
    print_convergence_table(results, "h(N)=0")
    return results


# ── Regime 2: h(N)=O(N⁻¹) ────────────────────────────────────────────────────

def run_regime_2():
    print("\n=== Regime 2: h(N)=O(N⁻¹) (i.i.d. signals) ===")
    results = run_convergence_study(
        A1, A3, A4, A2h, lam, T, t, dt,
        N_values=N_values,
        regime="iid",
        rng_seed=42,
    )
    print_convergence_table(results, "h(N)=O(N⁻¹)")
    return results


# ── helpers ───────────────────────────────────────────────────────────────────

def print_convergence_table(results, regime_label):
    df = pd.DataFrame({
        "N":         results["N_values"].astype(int),
        "E_agg":     results["E_agg"],
        "E_ind":     results["E_ind"],
        "eps_Nash":  results["eps_Nash"],
        "h_N":       results["h_N"],
    })
    print(df.to_string(index=False))
    print(f"  Slopes (log-log):  agg={results['slope_agg']:.3f},"
          f"  ind={results['slope_ind']:.3f},"
          f"  eps={results['slope_eps']:.3f}")


def plot_convergence(results_r1, results_r2):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, key, ylabel in zip(axes, ["E_agg", "E_ind", "eps_Nash"],
                                ["E_N^{agg}", "E_N^{ind}", "ε_N"]):
        N1 = results_r1["N_values"]
        N2 = results_r2["N_values"]
        y1 = results_r1[key]
        y2 = results_r2[key]

        mask1 = y1 > 0
        mask2 = y2 > 0

        if mask1.sum() > 1:
            ax.loglog(N1[mask1], y1[mask1], "o-", label="h(N)=0")
        if mask2.sum() > 1:
            ax.loglog(N2[mask2], y2[mask2], "s--", label="h(N)=O(N⁻¹)")

        # Reference lines
        N_ref = N1[mask1] if mask1.sum() > 0 else N2
        if len(N_ref) > 1:
            N_r = np.array(N_ref, dtype=float)
            c0 = (y1[mask1][0] if mask1.sum() > 0 else y2[mask2][0])
            ax.loglog(N_r, c0 * (N_r / N_r[0]) ** (-1), "k:", alpha=0.5, label="N⁻¹")
            ax.loglog(N_r, c0 * (N_r / N_r[0]) ** (-2), "k--", alpha=0.5, label="N⁻²")

        ax.set_xlabel("N")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs N")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp4_convergence.png"), dpi=100)
    plt.close()
    print("  Saved: results/exp4_convergence.png")


# ── Robustness check ──────────────────────────────────────────────────────────

def run_robustness():
    """Vary lambda and kernel amplitude; check slope stability."""
    print("\n=== Robustness check: varying lambda ===")
    results = {}
    for lam_test in [0.5, 1.0, 2.0]:
        res = run_convergence_study(
            A1, A3, A4, A2h, lam_test, T, t, dt,
            N_values=[2, 4, 8, 16],
            regime="iid",
            rng_seed=7,
        )
        print(f"  λ={lam_test}: slope_agg={res['slope_agg']:.2f}, "
              f"slope_ind={res['slope_ind']:.2f}")
        results[f"lam_{lam_test}"] = {
            "slope_agg": res["slope_agg"],
            "slope_ind": res["slope_ind"],
        }
    return results


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENT 4: Finite-Player to Mean-Field Convergence")
    print("=" * 60)

    res_r1 = run_regime_1()
    res_r2 = run_regime_2()
    plot_convergence(res_r1, res_r2)
    res_rob = run_robustness()

    summary = {
        "regime_1_identical_h0": {
            "N_values": res_r1["N_values"].tolist(),
            "E_agg": res_r1["E_agg"].tolist(),
            "E_ind": res_r1["E_ind"].tolist(),
            "eps_Nash": res_r1["eps_Nash"].tolist(),
            "slope_agg": res_r1["slope_agg"],
            "slope_ind": res_r1["slope_ind"],
            "slope_eps": res_r1["slope_eps"],
        },
        "regime_2_iid_h_N_inv": {
            "N_values": res_r2["N_values"].tolist(),
            "E_agg": res_r2["E_agg"].tolist(),
            "E_ind": res_r2["E_ind"].tolist(),
            "eps_Nash": res_r2["eps_Nash"].tolist(),
            "slope_agg": res_r2["slope_agg"],
            "slope_ind": res_r2["slope_ind"],
            "slope_eps": res_r2["slope_eps"],
        },
        "robustness": res_rob,
    }

    out_path = os.path.join(RESULTS_DIR, "exp4_results.json")
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nResults saved to {out_path}")
    print("\n=== SUCCESS: Experiment 4 complete ===")
