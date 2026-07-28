"""
Finite-player to mean-field convergence analysis.

Tests asymptotic claims of Theorems 4.14, 4.16, and Corollary 4.17:
  - E_N^{agg} = sup_t E[(ν̂_t - (1/N)Σ û^{i,N}_t)²] → 0
  - E_N^{ind} = sup_i sup_t E[(û^{i,N}_t - v̂^i_t)²] → 0
  - ε_N (Nash deviation gain) → 0 as N → ∞

Two signal regimes are tested:
  Regime 1: h(N) = 0  (identical signals) → O(N⁻²) expected
  Regime 2: h(N) = O(N⁻¹) (i.i.d. heterogeneous) → O(N⁻¹) expected
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Callable, Dict, List, Optional, Tuple

from .finite_player import solve_nash_equilibrium, solve_coupled_direct
from .mean_field import (
    solve_mean_field_equilibrium,
    solve_mean_field_mu,
    solve_mean_field_v,
    solve_infinite_player,
)
from .operators import make_lower_kernel_matrix_fast, make_upper_kernel_matrix_fast


KernelFn = Callable[[float, float], float]


# ── error metrics ─────────────────────────────────────────────────────────────

def aggregate_error(
    nu_hat: NDArray[np.float64],
    u_players: List[NDArray[np.float64]],
    dt: float,
) -> float:
    """sup_t E[(ν̂_t - (1/N)Σ û^i_t)²]."""
    u_bar_emp = np.mean(u_players, axis=0)
    return float(np.max((nu_hat - u_bar_emp) ** 2))


def individual_error(
    v_players: List[NDArray[np.float64]],
    u_players: List[NDArray[np.float64]],
    dt: float,
) -> float:
    """sup_i sup_t E[(û^{i,N}_t - v̂^i_t)²]."""
    errors = []
    for v_i, u_i in zip(v_players, u_players):
        errors.append(np.max((u_i - v_i) ** 2))
    return float(np.max(errors))


# ── epsilon-Nash gap via cvxpy direct optimisation ────────────────────────────

def epsilon_nash_gap(
    u_players: List[NDArray[np.float64]],
    b_players: List[NDArray[np.float64]],
    b0: NDArray[np.float64],
    A1: KernelFn,
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    lam: float,
    N: int,
    t: NDArray[np.float64],
    dt: float,
    player_idx: int = 0,
) -> float:
    """Compute unilateral-deviation gain for player player_idx.

    Fixes other players at u_players[j] for j ≠ player_idx, then
    minimises J^{i,N}(u; u^{-i}) over u.  Returns J(u^i) - J* ≥ 0.
    The gap should be small for a good ε-Nash equilibrium.

    J = dt·[λ||u||² + ū^T(G+G^T)ū - u^T b_i]  where ū=(u+(N-1)ū_{-i})/N.

    # Custom — analytical FOC linear solve instead of cvxpy (avoids non-PSD
    # quad_form DCP issues when G+G^T is not positive semi-definite).
    # The gradient ∂J/∂u = dt·[2λu + (2/N)(G+G^T)ū - b_i] = 0 gives a
    # lower-triangular-corrected symmetric linear system solved with
    # scipy.linalg.solve.
    """
    from scipy import linalg as sp_linalg

    M1 = len(t)
    A1_mat  = make_lower_kernel_matrix_fast(A1, t, dt)
    A3_mat  = make_lower_kernel_matrix_fast(A3, t, dt)
    A4_mat  = make_lower_kernel_matrix_fast(A4, t, dt)
    A2h_mat = make_lower_kernel_matrix_fast(A2hat, t, dt)
    G_mat   = A1_mat / N**2 + (A3_mat + A4_mat) / N + A2h_mat
    G_T     = G_mat.T
    GG      = G_mat + G_T   # G + G^T

    # off-diagonal block from solve_coupled_direct:
    #   off_block = ((A1/N + A3) + (A1^T/N + A4^T)) / N
    off_block = ((A1_mat / N + A3_mat) + (A1_mat.T / N + A4_mat.T)) / N

    # Average of other players' controls (fixed)
    i = player_idx
    others = [u_players[j] for j in range(N) if j != i]
    u_others_bar = np.mean(others, axis=0) if others else np.zeros(M1)

    # ── True per-player Hessian consistent with solve_coupled_direct ──────
    # Block FOC (others fixed at u_others_bar):
    #   (2λI + G + G^T) @ u_i + (N-1)*off_block @ u_others_bar = b_i + b_0/N
    # ⟹  H·u = rhs   with H = 2λI + GG  (GG = G+G^T)
    H   = 2.0 * lam * np.eye(M1) + GG
    rhs = b_players[i] + b0 / N - (N - 1) * off_block @ u_others_bar

    try:
        u_opt = sp_linalg.solve(H, rhs, assume_a="gen")
    except sp_linalg.LinAlgError:
        return float("nan")

    # ── J evaluated as the quadratic implied by the FOC ──────────────────
    # J(u) = dt·[(1/2) u^T H u - rhs^T u]  (others' terms are constants)
    # At optimum: H u_opt = rhs  →  J_opt = dt·[-(1/2) rhs^T u_opt]
    def _J(u: NDArray[np.float64]) -> float:
        return float(dt * (0.5 * np.dot(u, H @ u) - np.dot(rhs, u)))

    J_optimal  = _J(u_opt)
    J_current  = _J(u_players[i])

    gap = J_current - J_optimal
    return max(gap, 0.0)  # numerical noise may give tiny negative


# ── main convergence study ────────────────────────────────────────────────────

def run_convergence_study(
    A1: KernelFn,
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    lam: float,
    T: float,
    t: NDArray[np.float64],
    dt: float,
    N_values: List[int],
    regime: str = "identical",
    rng_seed: int = 42,
) -> Dict:
    """Run the full convergence experiment for one signal regime.

    Parameters
    ----------
    A1,A3,A4,A2hat : kernel functions.
    lam            : λ.
    T, t, dt       : horizon and grid.
    N_values       : sorted list of player counts to test.
    regime         : "identical" (h(N)=0) or "iid" (h(N)=O(N⁻¹)).
    rng_seed       : random seed for i.i.d. signals.

    Returns
    -------
    results : dict with keys 'N_values', 'E_agg', 'E_ind', 'eps_Nash',
              'h_N', 'slope_agg', 'slope_ind', 'slope_eps'.
    """
    rng = np.random.default_rng(rng_seed)
    M1 = len(t)

    # Base mean-field signal
    b_inf = np.sin(t) + 0.5  # deterministic b^∞
    beta0 = np.zeros(M1)     # no common noise for simplicity

    E_agg_list   = []
    E_ind_list   = []
    eps_Nash_list = []
    h_N_list     = []

    for N in N_values:
        # Generate N player signals
        if regime == "identical":
            b_players = [b_inf.copy() for _ in range(N)]
            h_N = 0.0
        elif regime == "iid":
            # b^i = b^∞ + σ * X^i,  E[X^i]=0, Var=1 ⇒ h(N) = σ²/N
            sigma = 0.3
            b_players = [b_inf + sigma * rng.standard_normal(M1) for _ in range(N)]
            # h(N) ≈ sigma² / N (sample mean MSE)
            h_N = sigma**2 / N
        else:
            raise ValueError(f"Unknown regime '{regime}'")

        h_N_list.append(h_N)

        # Finite-player equilibrium
        u_bar_fp, u_players_fp, _ = solve_nash_equilibrium(
            A1, A3, A4, A2hat, b_players, beta0, lam, t, dt
        )

        # Mean-field equilibrium (per player)
        mu_hat, _, _, _ = solve_mean_field_equilibrium(
            A3, A4, A2hat, b_inf, beta0, lam, t, dt
        )

        # Individual MF controls for each player's signal
        A3_mat      = make_lower_kernel_matrix_fast(A3, t, dt)
        A4_star_mat = make_upper_kernel_matrix_fast(A4, t, dt)
        past_mu  = A3_mat @ mu_hat
        fut_mu   = A4_star_mat @ mu_hat

        v_players_mf = []
        for b_i in b_players:
            v_i = solve_mean_field_v(A2hat, b_i, mu_hat, A3, A4, lam, t, dt)
            v_players_mf.append(v_i)

        # Error metrics
        e_agg = aggregate_error(mu_hat, u_players_fp, dt)
        e_ind = individual_error(v_players_mf, u_players_fp, dt)

        E_agg_list.append(e_agg)
        E_ind_list.append(e_ind)

        # ε-Nash gap (only for player 0, to save time)
        eps_N = epsilon_nash_gap(
            u_players_fp, b_players, beta0,
            A1, A3, A4, A2hat, lam, N, t, dt,
            player_idx=0,
        )
        eps_Nash_list.append(eps_N)

    E_agg = np.array(E_agg_list)
    E_ind = np.array(E_ind_list)
    eps_N_arr = np.array(eps_Nash_list)
    N_arr = np.array(N_values, dtype=float)

    def _slope(x, y):
        mask = (x > 0) & (y > 0)
        if mask.sum() < 2:
            return float("nan")
        return float(np.polyfit(np.log(x[mask]), np.log(y[mask]), 1)[0])

    return {
        "N_values": N_arr,
        "E_agg": E_agg,
        "E_ind": E_ind,
        "eps_Nash": eps_N_arr,
        "h_N": np.array(h_N_list),
        "slope_agg": _slope(N_arr, E_agg),
        "slope_ind": _slope(N_arr, E_ind),
        "slope_eps": _slope(N_arr, eps_N_arr),
    }
