"""
Quadratic objective functions for finite-player and mean-field games.

Each player i solves:
    J^{i,N}(u^i; u^{-i}) = E[ ∫₀ᵀ c(t, u^i_t, ū^N_t, b^i_t) dt ]

For the linear-quadratic case the cost density is quadratic in controls:

    c = λ(u^i_t)² + cross terms involving ū^N and kernels A_1,A_3,A_4,Â₂

This module computes the discretised objective value given control vectors.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Optional


def compute_player_objective(
    u_i: NDArray[np.float64],
    u_bar: NDArray[np.float64],
    b_i: NDArray[np.float64],
    A1_mat: NDArray[np.float64],
    A3_mat: NDArray[np.float64],
    A4_mat: NDArray[np.float64],
    A2hat_mat: NDArray[np.float64],
    lam: float,
    dt: float,
) -> float:
    """Evaluate the discretised player-i quadratic objective J^{i,N}.

    The first-order condition for player i (equation 6.4) arises from:
        J^{i,N} = E[ ∫ lam*(u^i_t)² dt + (cross-kernel terms) - ∫ b^i_t u^i_t dt ]

    Concretely:
        J(u_i, u_bar) = dt * [
            lam * ||u_i||² +
            u_i^T (A1/N + A3) * u_bar * dt  +  u_i^T (A4/N + A2hat) * u_bar * dt
            - u_i^T b_i
        ]

    Parameters
    ----------
    u_i       : player i control vector, shape (M+1,).
    u_bar     : average control vector, shape (M+1,).
    b_i       : player i signal vector, shape (M+1,).
    A1_mat    : kernel matrix A_1 (lower triangular), shape (M+1, M+1).
    A3_mat    : kernel matrix A_3 (lower triangular), shape (M+1, M+1).
    A4_mat    : kernel matrix A_4 (lower triangular), shape (M+1, M+1).
    A2hat_mat : kernel matrix Â₂ (lower triangular), shape (M+1, M+1).
    lam       : running cost weight λ > 0.
    dt        : quadrature weight.

    Returns
    -------
    J : scalar objective value.
    """
    M1 = len(u_i)
    # Running quadratic cost
    J = lam * float(np.dot(u_i, u_i)) * dt

    # Cross terms: u_i^T * K * u_bar * dt (K is applied as lower-triangular)
    J += float(np.dot(u_i, A3_mat @ u_bar)) * dt
    J += float(np.dot(u_i, A4_mat.T @ u_bar)) * dt  # A_4^* contribution
    J += float(np.dot(u_i, A2hat_mat @ u_bar)) * dt
    J += float(np.dot(u_i, A2hat_mat.T @ u_bar)) * dt  # Â₂^* contribution

    # Signal term
    J -= float(np.dot(u_i, b_i)) * dt

    return J


def compute_average_objective(
    u_bar: NDArray[np.float64],
    b_bar: NDArray[np.float64],
    b0: NDArray[np.float64],
    G_mat: NDArray[np.float64],
    lam: float,
    N: int,
    dt: float,
) -> float:
    """Evaluate the averaged objective  (1/N) Σ_i J^{i,N}.

    Parameters
    ----------
    u_bar : average control, shape (M+1,).
    b_bar : average signal, shape (M+1,).
    b0    : common signal, shape (M+1,).
    G_mat : G = (A_1/N² + A_3+A_4)/N + Â₂ matrix (lower triangular).
    lam   : λ.
    N     : player count.
    dt    : quadrature weight.

    Returns
    -------
    J_avg : scalar.
    """
    J = lam * float(np.dot(u_bar, u_bar)) * dt
    J += float(np.dot(u_bar, G_mat @ u_bar)) * dt
    J -= float(np.dot(u_bar, b_bar + b0 / N)) * dt
    return J
