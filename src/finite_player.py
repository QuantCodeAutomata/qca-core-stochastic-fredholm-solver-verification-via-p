"""
Finite-player linear-quadratic game solver.

Implements the averaged and individual control equations derived from the
first-order conditions of the N-player game, solved via the Fredholm
machinery (Proposition 5.1).

Paper Theorems
--------------
Theorem 2.7  →  solve_average_control()
Theorem 2.8  →  solve_player_control()
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import linalg
from typing import Callable, Dict, List, Optional, Tuple

from .operators import uniform_grid, make_lower_kernel_matrix_fast, make_upper_kernel_matrix_fast
from .fredholm import solve_fredholm_prop51, solve_fredholm_direct, compute_residual_direct


# ── kernel function type alias ────────────────────────────────────────────────

KernelFn = Callable[[float, float], float]


# ── operator construction ─────────────────────────────────────────────────────

def build_game_kernels(
    A1: KernelFn,
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    N: int,
) -> Tuple[KernelFn, KernelFn, KernelFn, KernelFn]:
    """Build composite kernels G and H used in the N-player game.

    Definitions (paper notation):
        G(t,s)  = A_1(t,s)/N² + (A_3(t,s) + A_4(t,s))/N + Â₂(t,s)
        H(t,s)  = (A_1(t,s) + A_1(s,t))/N + A_3(t,s) + A_4(s,t)   (H = (A_1+A_1^*)/N + A_3 + A_4^*)

    Parameters
    ----------
    A1, A3, A4, A2hat : kernel functions.
    N                 : number of players.

    Returns
    -------
    G, H, K_bar, L_bar : kernel functions for the averaged equation.
    """
    def G(t, s):
        return A1(t, s) / N**2 + (A3(t, s) + A4(t, s)) / N + A2hat(t, s)

    def H(t, s):
        # H = (A_1 + A_1^*)/N + A_3 + A_4^*
        # H(t,s) acts as kernel; its adjoint transpose has (t,s) ↔ (s,t) swap
        return (A1(t, s) + A1(s, t)) / N + A3(t, s) + A4(s, t)

    # Kernels for the averaged equation (eq. 6.5):
    # K_bar(t,s) = (N-1)/N * (A_1(t,s)/N + A_3(t,s)) + G(t,s)
    def K_bar(t, s):
        return ((N - 1) / N) * (A1(t, s) / N + A3(t, s)) + G(t, s)

    # L_bar(t,s) = (N-1)/N * (A_1(t,s)/N + A_4(t,s)) + G(t,s)
    def L_bar(t, s):
        return ((N - 1) / N) * (A1(t, s) / N + A4(t, s)) + G(t, s)

    return G, H, K_bar, L_bar


def build_individual_kernels(
    A1: KernelFn,
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    N: int,
) -> Tuple[KernelFn, KernelFn]:
    """Build kernels K̂, L̂ for the individual player equation (Theorem 2.8).

    K̂(t,s) = G(t,s) - (1/N)(A_1(t,s)/N + A_3(t,s))
    L̂(t,s) = G(t,s) - (1/N)(A_1(t,s)/N + A_4(t,s))
    """
    G, _, _, _ = build_game_kernels(A1, A3, A4, A2hat, N)

    def K_hat(t, s):
        return G(t, s) - (1 / N) * (A1(t, s) / N + A3(t, s))

    def L_hat(t, s):
        return G(t, s) - (1 / N) * (A1(t, s) / N + A4(t, s))

    return K_hat, L_hat


# ── averaged equation solver (Theorem 2.7) ───────────────────────────────────

def solve_average_control(
    A1: KernelFn,
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    b_bar: NDArray[np.float64],
    b0: NDArray[np.float64],
    lam: float,
    N: int,
    t: NDArray[np.float64],
    dt: float,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Solve the averaged control equation via Theorem 2.7.

    The averaged first-order condition (eq. 6.5) is:
        2λ ū_t = b̄_t + b⁰_t/N
                 - ∫₀ᵗ K̄(t,r) ū_r dr
                 - ∫ₜᵀ L̄(r,t) E_t[ū_r] dr

    After scaling by 1/(2λ), this is a Fredholm equation which Proposition 5.1
    solves.

    Parameters
    ----------
    A1, A3, A4, A2hat : kernel functions.
    b_bar             : average signal (1/N)Σ b^i, shape (M+1,).
    b0                : common signal, shape (M+1,).
    lam               : λ > 0.
    N                 : player count.
    t                 : time grid.
    dt                : quadrature weight.

    Returns
    -------
    u_bar   : averaged control  ū^N, shape (M+1,).
    a       : Proposition 5.1 forcing term a_t, shape (M+1,).
    B_mat   : Volterra kernel B, shape (M+1, M+1).
    conds   : condition numbers of D_t, shape (M+1,).
    """
    _, _, K_bar, L_bar = build_game_kernels(A1, A3, A4, A2hat, N)

    # Effective forcing:  f_t = (b̄_t + b⁰_t/N) / (2λ)
    f = (b_bar + b0 / N) / (2 * lam)

    # Effective kernels scaled by 1/(2λ):
    def K_eff(s, r):
        return K_bar(s, r) / (2 * lam)

    def L_eff(s, r):
        return L_bar(s, r) / (2 * lam)

    u_bar, a, B_mat, conds = solve_fredholm_prop51(K_eff, L_eff, f, t, dt)
    return u_bar, a, B_mat, conds


# ── individual player equation solver (Theorem 2.8) ──────────────────────────

def solve_player_control(
    A1: KernelFn,
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    b_i: NDArray[np.float64],
    b0: NDArray[np.float64],
    u_bar: NDArray[np.float64],
    lam: float,
    N: int,
    t: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Solve the individual player i control equation via Theorem 2.8.

    Given ū^N, player i's first-order condition (eq. 6.4) reduces to a
    Fredholm equation in û^{i,N}:
        2λ û^i_t = a^i_t - ∫₀ᵗ K̂(t,r) û^i_r dr - ∫ₜᵀ L̂(r,t) E_t[û^i_r] dr

    where a^i depends on b^i, b^0, and ū^N through the A-kernels.

    Parameters
    ----------
    A1, A3, A4, A2hat : kernel functions.
    b_i               : player i signal, shape (M+1,).
    b0                : common signal, shape (M+1,).
    u_bar             : pre-solved average control ū^N, shape (M+1,).
    lam               : λ > 0.
    N                 : player count.
    t                 : time grid.
    dt                : quadrature weight.

    Returns
    -------
    u_i : player i equilibrium control, shape (M+1,).
    """
    K_hat, L_hat = build_individual_kernels(A1, A3, A4, A2hat, N)
    G, H, K_bar, L_bar = build_game_kernels(A1, A3, A4, A2hat, N)

    # Build A_3 and A_4 lower-triangular matrices for signal adjustment
    M = len(t) - 1
    A3_mat = make_lower_kernel_matrix_fast(A3, t, dt)
    A4_mat_upper = make_upper_kernel_matrix_fast(A4, t, dt)

    # Individual forcing term a^i_t (eq. 2.13 / 6.4):
    # a^i_t = b^i_t + b^0_t / N
    #          - (interaction with ū^N via cross-player terms)
    # Cross-player contribution from ū^N:
    #   ∫₀ᵗ (A_1(t,r)/N + A_3(t,r)) ū_r dr
    #   + ∫ₜᵀ (A_1(r,t)/N + A_4(r,t)) E_t[ū_r] dr (anticipative)

    def A1_over_N_plus_A3(s, r):
        return A1(s, r) / N + A3(s, r)

    def A1_over_N_plus_A4(s, r):
        return A1(s, r) / N + A4(s, r)

    # Past contribution: Σ_{r<t} (A_1/N + A_3)(t,r) * ū_r * dt
    K_cross_mat = make_lower_kernel_matrix_fast(A1_over_N_plus_A3, t, dt)
    past_contrib = K_cross_mat @ u_bar  # shape (M+1,)

    # Future contribution: Σ_{r>t} (A_1/N + A_4)(r,t) * ū_r * dt
    # (E_t[ū_r] = ū_r for deterministic ū)
    L_cross_mat = make_upper_kernel_matrix_fast(A1_over_N_plus_A4, t, dt)
    fut_contrib = L_cross_mat @ u_bar  # shape (M+1,)

    # Individual forcing:  f^i = (b^i + b^0/N - past - future) / (2λ)
    f_i = (b_i + b0 / N - past_contrib - fut_contrib) / (2 * lam)

    # Individual Fredholm kernels (scaled by 1/(2λ)):
    def K_i(s, r):
        return K_hat(s, r) / (2 * lam)

    def L_i(s, r):
        return L_hat(s, r) / (2 * lam)

    u_i, *_ = solve_fredholm_prop51(K_i, L_i, f_i, t, dt)
    return u_i


# ── full Nash equilibrium profile ────────────────────────────────────────────

def solve_nash_equilibrium(
    A1: KernelFn,
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    b_players: List[NDArray[np.float64]],
    b0: NDArray[np.float64],
    lam: float,
    t: NDArray[np.float64],
    dt: float,
) -> Tuple[NDArray[np.float64], List[NDArray[np.float64]], float]:
    """Compute the full N-player Nash equilibrium profile.

    Parameters
    ----------
    A1, A3, A4, A2hat : kernel functions.
    b_players         : list of N signal arrays, each shape (M+1,).
    b0                : common signal, shape (M+1,).
    lam               : λ > 0.
    t                 : time grid.
    dt                : quadrature weight.

    Returns
    -------
    u_bar     : averaged control ū^N, shape (M+1,).
    u_players : list of N individual controls.
    consistency_error : ||ū - (1/N)Σu_i||_L2.
    """
    N = len(b_players)
    b_bar = np.mean(b_players, axis=0)

    # Step 1: Theorem 2.7 – solve for ū^N
    u_bar, *_ = solve_average_control(A1, A3, A4, A2hat, b_bar, b0, lam, N, t, dt)

    # Step 2: Theorem 2.8 – solve each player given ū^N
    u_players = []
    for b_i in b_players:
        u_i = solve_player_control(A1, A3, A4, A2hat, b_i, b0, u_bar, lam, N, t, dt)
        u_players.append(u_i)

    # Consistency check: (1/N)Σu_i ≈ ū
    u_empirical_bar = np.mean(u_players, axis=0)
    consistency_error = float(np.linalg.norm(u_empirical_bar - u_bar) * np.sqrt(dt))

    return u_bar, u_players, consistency_error


# ── direct coupled benchmark ─────────────────────────────────────────────────

def solve_coupled_direct(
    A1: KernelFn,
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    b_players: List[NDArray[np.float64]],
    b0: NDArray[np.float64],
    lam: float,
    N: int,
    t: NDArray[np.float64],
    dt: float,
) -> List[NDArray[np.float64]]:
    """Solve all N first-order conditions simultaneously as a block system.

    Stacks the N individual control vectors into one block vector of size
    N*(M+1) and solves the coupled linear system directly.  Used as ground
    truth for the Theorem-based solver.

    Parameters
    ----------
    (see solve_nash_equilibrium for shared parameters)

    Returns
    -------
    u_players : list of N control arrays.
    """
    M1 = len(t)
    from .operators import make_lower_kernel_matrix_fast, make_upper_kernel_matrix_fast

    # Build all kernel matrices once
    A1_mat  = make_lower_kernel_matrix_fast(A1, t, dt)
    A3_mat  = make_lower_kernel_matrix_fast(A3, t, dt)
    A4_mat  = make_lower_kernel_matrix_fast(A4, t, dt)
    A2h_mat = make_lower_kernel_matrix_fast(A2hat, t, dt)

    A1_T   = A1_mat.T    # A_1^* (upper)
    A4_T   = A4_mat.T    # A_4^* (upper)
    A2h_T  = A2h_mat.T   # Â₂^* (upper)

    # G and H matrices
    G_mat = A1_mat / N**2 + (A3_mat + A4_mat) / N + A2h_mat
    G_T   = G_mat.T

    # Build block system:
    # For player i:   2λ u_i + G u_i + G^T u_i
    #                 + (1/N)(A_1/N + A_3) Σ_{j≠i} u_j
    #                 + (1/N)(A_1^*/N + A_4^*) Σ_{j≠i} u_j
    #               = b_i + b_0/N

    I = np.eye(M1)
    diag_block = 2 * lam * I + G_mat + G_T          # M1 × M1
    off_block  = ((A1_mat / N + A3_mat) + (A1_T / N + A4_T)) / N  # M1 × M1

    # Full block matrix (N*M1 × N*M1)
    size = N * M1
    A_block = np.zeros((size, size))
    b_block = np.zeros(size)

    for i in range(N):
        row_start = i * M1
        row_end   = (i + 1) * M1
        A_block[row_start:row_end, row_start:row_end] = diag_block
        for j in range(N):
            if j != i:
                col_start = j * M1
                col_end   = (j + 1) * M1
                A_block[row_start:row_end, col_start:col_end] = off_block
        b_block[row_start:row_end] = b_players[i] + b0 / N

    u_flat = linalg.solve(A_block, b_block)
    u_players = [u_flat[i * M1 : (i + 1) * M1] for i in range(N)]
    return u_players


# ── residual verification ────────────────────────────────────────────────────

def compute_foc_residuals(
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
) -> Tuple[NDArray[np.float64], float, float]:
    """Compute first-order condition residuals for each player.

    Returns
    -------
    res_norms : L² residual norm for each player i, shape (N,).
    avg_foc_residual : average residual.
    consistency_error : ||(1/N)Σu_i - ū||_L2.
    """
    N_players = len(u_players)
    res_norms = np.zeros(N_players)
    u_bar = np.mean(u_players, axis=0)

    from .operators import make_lower_kernel_matrix_fast, make_upper_kernel_matrix_fast
    A1_mat  = make_lower_kernel_matrix_fast(A1, t, dt)
    A3_mat  = make_lower_kernel_matrix_fast(A3, t, dt)
    A4_mat  = make_lower_kernel_matrix_fast(A4, t, dt)
    A2h_mat = make_lower_kernel_matrix_fast(A2hat, t, dt)
    G_mat   = A1_mat / N**2 + (A3_mat + A4_mat) / N + A2h_mat

    for i, (u_i, b_i) in enumerate(zip(u_players, b_players)):
        # FOC residual:  2λ u_i - b_i - b_0/N + (G + G^T) u_i + interaction = 0
        rhs = b_i + b0 / N
        lhs = 2 * lam * u_i + (G_mat + G_mat.T) @ u_i
        # interaction with other players via ū
        lhs += ((A1_mat / N + A3_mat) + (A1_mat.T / N + A4_mat.T)) @ (u_bar - u_i / N)
        res = lhs - rhs
        res_norms[i] = float(np.linalg.norm(res) * np.sqrt(dt))

    # Averaged FOC residual
    avg_res_norm = float(np.mean(res_norms))

    # Consistency
    u_emp_bar = np.mean(u_players, axis=0)
    _, *params = solve_average_control.__wrapped__ if hasattr(solve_average_control, '__wrapped__') else (None,)
    consistency_error = float(np.linalg.norm(u_emp_bar - u_bar) * np.sqrt(dt))

    return res_norms, avg_res_norm, consistency_error
