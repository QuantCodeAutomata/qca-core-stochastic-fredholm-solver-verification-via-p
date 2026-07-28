"""
Mean-field game equilibrium solver.

Implements the representative-player mean-field equilibrium (Theorem 4.6)
and the infinite-player consistency result (Theorem 4.11).

Key equations
-------------
Representative-agent FOC (eq. 7.1):
    2λ v̂_s = b_s - ∫₀ˢ A_3(s,r) μ_r dr - ∫ˢᵀ A_4(r,s) E_s[μ_r] dr
             - ∫₀ˢ Â₂(s,r) v̂_r dr - ∫ˢᵀ Â₂(r,s) E_s[v̂_r] dr

Consistency equation (eq. 7.3):
    2λ μ̂_s = β⁰_s + E[β_s]
              - ∫₀ˢ (A_3 + Â₂)(s,r) μ̂_r dr
              - ∫ˢᵀ (Â₂ + A_4)(r,s) E_s[μ̂_r] dr

Solution maps (Theorem 4.6):
    μ̂_t = G(t, β⁰ + E[β])       (consistency solution)
    v̂_t = F(t, b - A_3(μ̂) - A_4^*(E_·μ̂))   (control given μ̂)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import linalg
from typing import Callable, List, Optional, Tuple

from .operators import (
    make_lower_kernel_matrix_fast,
    make_upper_kernel_matrix_fast,
    uniform_grid,
)
from .fredholm import solve_fredholm_prop51, solve_fredholm_direct


KernelFn = Callable[[float, float], float]


# ── consistency (G-map): Theorem 4.6 ─────────────────────────────────────────

def solve_mean_field_mu(
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    beta_bar: NDArray[np.float64],
    beta0: NDArray[np.float64],
    lam: float,
    t: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Solve the mean-field consistency equation for μ̂  (G-map).

    The forcing is  f_μ = (β⁰ + E[β]) / (2λ)  and the kernels are:
        K_μ(t,s) = (A_3 + Â₂)(t,s) / (2λ)
        L_μ(t,s) = (Â₂ + A_4)(t,s) / (2λ)

    Parameters
    ----------
    A3, A4, A2hat : kernel functions.
    beta_bar      : E[β], shape (M+1,).  For deterministic β, just β.
    beta0         : common-noise component β⁰, shape (M+1,).
    lam           : λ > 0.
    t             : time grid.
    dt            : quadrature weight.

    Returns
    -------
    mu_hat : mean-field consistency solution, shape (M+1,).
    """
    f_mu = (beta_bar + beta0) / (2 * lam)

    def K_mu(s, r):
        return (A3(s, r) + A2hat(s, r)) / (2 * lam)

    def L_mu(s, r):
        return (A2hat(s, r) + A4(s, r)) / (2 * lam)

    mu_hat, *_ = solve_fredholm_prop51(K_mu, L_mu, f_mu, t, dt)
    return mu_hat


# ── representative-agent control (F-map): Theorem 4.6 ────────────────────────

def solve_mean_field_v(
    A2hat: KernelFn,
    b: NDArray[np.float64],
    mu_hat: NDArray[np.float64],
    A3: KernelFn,
    A4: KernelFn,
    lam: float,
    t: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Solve the representative-agent control equation given μ̂  (F-map).

    The effective forcing removes the μ̂-driven interaction terms:
        f_v = (b - A_3(μ̂) - A_4^*(E_·μ̂)) / (2λ)

    and the residual Fredholm equation uses only Â₂:
        v̂_t = f_v(t) - ∫₀ᵗ Â₂(t,r)/(2λ) v̂_r dr
                      - ∫ₜᵀ Â₂(r,t)/(2λ) E_t[v̂_r] dr

    Parameters
    ----------
    A2hat  : kernel function Â₂.
    b      : agent signal, shape (M+1,).
    mu_hat : mean-field control process, shape (M+1,).
    A3, A4 : kernel functions for the forcing adjustment.
    lam    : λ > 0.
    t      : time grid.
    dt     : quadrature weight.

    Returns
    -------
    v_hat : representative-agent equilibrium control, shape (M+1,).
    """
    # Past contribution of μ̂ via A_3:  Σ_{r<t} A_3(t,r) μ̂_r dt
    A3_mat = make_lower_kernel_matrix_fast(A3, t, dt)
    past_mu = A3_mat @ mu_hat  # shape (M+1,)

    # Future contribution of μ̂ via A_4^*:  Σ_{r>t} A_4(r,t) μ̂_r dt
    # In matrix form, L_upper[m,n] = A_4(t[n], t[m]) * dt for n > m
    A4_star_mat = make_upper_kernel_matrix_fast(A4, t, dt)
    fut_mu = A4_star_mat @ mu_hat  # shape (M+1,)

    f_v = (b - past_mu - fut_mu) / (2 * lam)

    def K_v(s, r):
        return A2hat(s, r) / (2 * lam)

    def L_v(s, r):
        return A2hat(s, r) / (2 * lam)

    v_hat, *_ = solve_fredholm_prop51(K_v, L_v, f_v, t, dt)
    return v_hat


# ── full mean-field equilibrium ───────────────────────────────────────────────

def solve_mean_field_equilibrium(
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    beta: NDArray[np.float64],
    beta0: NDArray[np.float64],
    lam: float,
    t: NDArray[np.float64],
    dt: float,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Compute mean-field equilibrium (μ̂, v̂).

    1.  Solve consistency → μ̂  using G-map.
    2.  Solve representative control → v̂  using F-map.
    3.  Compute residuals of both equations.

    Parameters
    ----------
    A3, A4, A2hat : kernels.
    beta          : idiosyncratic signal β, shape (M+1,).
    beta0         : common signal β⁰, shape (M+1,).
    lam           : λ.
    t, dt         : grid.

    Returns
    -------
    mu_hat, v_hat, res_mu, res_v : solution arrays and L² residual norms.
    """
    # Solve consistency
    mu_hat = solve_mean_field_mu(A3, A4, A2hat, beta, beta0, lam, t, dt)

    # Solve representative control
    b = beta + beta0  # full signal
    v_hat = solve_mean_field_v(A2hat, b, mu_hat, A3, A4, lam, t, dt)

    # Residual of consistency equation
    from .fredholm import compute_residual_direct

    def K_mu(s, r): return (A3(s, r) + A2hat(s, r)) / (2 * lam)
    def L_mu(s, r): return (A2hat(s, r) + A4(s, r)) / (2 * lam)
    f_mu = (beta + beta0) / (2 * lam)
    res_mu_vec = compute_residual_direct(mu_hat, f_mu, K_mu, L_mu, t, dt)
    res_mu = float(np.linalg.norm(res_mu_vec) * np.sqrt(dt))

    # Residual of representative FOC
    A3_mat = make_lower_kernel_matrix_fast(A3, t, dt)
    A4_star_mat = make_upper_kernel_matrix_fast(A4, t, dt)
    f_v = (b - A3_mat @ mu_hat - A4_star_mat @ mu_hat) / (2 * lam)
    def K_v(s, r): return A2hat(s, r) / (2 * lam)
    def L_v(s, r): return A2hat(s, r) / (2 * lam)
    res_v_vec = compute_residual_direct(v_hat, f_v, K_v, L_v, t, dt)
    res_v = float(np.linalg.norm(res_v_vec) * np.sqrt(dt))

    return mu_hat, v_hat, res_mu, res_v


# ── infinite-player experiment (Theorem 4.11) ─────────────────────────────────

def solve_infinite_player(
    A3: KernelFn,
    A4: KernelFn,
    A2hat: KernelFn,
    b_inf: NDArray[np.float64],
    beta0: NDArray[np.float64],
    b_players: List[NDArray[np.float64]],
    lam: float,
    t: NDArray[np.float64],
    dt: float,
) -> Tuple[NDArray[np.float64], List[NDArray[np.float64]], NDArray[np.float64]]:
    """Infinite-player mean-field formulation (Theorem 4.11).

    Computes:
        ν̂_t  =  G(t, b^∞)
        v̂^i_t = F(t, b^i - A_3(ν̂) - A_4^*(E_·ν̂))

    Then measures empirical consistency error for increasing N.

    Parameters
    ----------
    A3, A4, A2hat  : kernels.
    b_inf          : limiting signal b^∞, shape (M+1,).
    beta0          : common signal (set to zero for idiosyncratic only).
    b_players      : list of N player-specific signals.
    lam            : λ.
    t, dt          : grid.

    Returns
    -------
    nu_hat      : mean-field limit ν̂, shape (M+1,).
    v_players   : list of N individual controls.
    consistency_errors : sup_t E[(empirical_avg - ν̂)²] for N=1,...,N_max.
    """
    # Solve for ν̂ using limiting signal b^∞
    nu_hat = solve_mean_field_mu(A3, A4, A2hat, b_inf, beta0, lam, t, dt)

    # Solve individual controls
    v_players = []
    A3_mat      = make_lower_kernel_matrix_fast(A3, t, dt)
    A4_star_mat = make_upper_kernel_matrix_fast(A4, t, dt)
    past_nu  = A3_mat @ nu_hat
    fut_nu   = A4_star_mat @ nu_hat

    for b_i in b_players:
        f_i = (b_i - past_nu - fut_nu) / (2 * lam)

        def K_v(s, r): return A2hat(s, r) / (2 * lam)
        def L_v(s, r): return A2hat(s, r) / (2 * lam)

        v_i, *_ = solve_fredholm_prop51(K_v, L_v, f_i, t, dt)
        v_players.append(v_i)

    # Consistency errors  sup_t (empirical_avg_t - ν̂_t)² for N = 1,...
    N_total = len(b_players)
    consistency_errors = np.zeros(N_total)
    v_arr = np.array(v_players)  # (N, M+1)
    for n in range(1, N_total + 1):
        empirical_avg = np.mean(v_arr[:n, :], axis=0)
        err = np.max((empirical_avg - nu_hat) ** 2)
        consistency_errors[n - 1] = err

    return nu_hat, v_players, consistency_errors
