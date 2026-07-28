"""
Discrete kernel operators for stochastic Fredholm equations.

Builds quadrature-weighted kernel matrices on a uniform time grid.
All operators follow the Nyström-style (trapezoidal / left-point) quadrature
convention described in Remark 2.12 of the paper.

Convention for the Fredholm equation:
    v_t = f_t - ∫₀ᵗ K(t,r) v_r dr - ∫ₜᵀ L(r,t) E_t[v_r] dr

The system matrix is:  A = I + K_lower + L_upper
where
    K_lower[m,n] = K(t_m, t_n) * Δt  for n < m (strictly lower-triangular)
    L_upper[m,n] = L(t_n, t_m) * Δt  for n > m (strictly upper-triangular)
"""

from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from typing import Callable, Tuple


# ── type aliases ────────────────────────────────────────────────────────────

KernelFn = Callable[[float, float], float]  # K(t, s) → scalar


# ── quadrature ───────────────────────────────────────────────────────────────

def uniform_grid(T: float, M: int) -> Tuple[NDArray[np.float64], float]:
    """Return (t_grid, dt) for a uniform grid of M+1 points on [0, T]."""
    t = np.linspace(0.0, T, M + 1)
    dt = T / M
    return t, dt


# ── kernel matrix builders ───────────────────────────────────────────────────

def make_lower_kernel_matrix(
    K: KernelFn,
    t: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Build strictly lower-triangular matrix K_lower.

    K_lower[m, n] = K(t[m], t[n]) * dt  for n < m, else 0.

    Parameters
    ----------
    K  : kernel function K(t, s), assumed zero for s >= t (Volterra).
    t  : time grid of shape (M+1,).
    dt : quadrature weight (uniform step size).

    Returns
    -------
    K_lower : (M+1, M+1) strictly lower-triangular matrix.
    """
    M1 = len(t)
    K_mat = np.zeros((M1, M1))
    for m in range(1, M1):
        for n in range(m):
            K_mat[m, n] = K(t[m], t[n]) * dt
    return K_mat


def make_upper_kernel_matrix(
    L: KernelFn,
    t: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Build strictly upper-triangular matrix L_upper for the anticipative term.

    The equation uses ∫ₜᵀ L(r,t) v_r dr, so:
    L_upper[m, n] = L(t[n], t[m]) * dt  for n > m, else 0.

    Parameters
    ----------
    L  : kernel function L(r, s) (second argument is the observation time).
    t  : time grid.
    dt : quadrature weight.

    Returns
    -------
    L_upper : (M+1, M+1) strictly upper-triangular matrix.
    """
    M1 = len(t)
    L_mat = np.zeros((M1, M1))
    for m in range(M1 - 1):
        for n in range(m + 1, M1):
            L_mat[m, n] = L(t[n], t[m]) * dt
    return L_mat


def make_fredholm_matrix(
    K: KernelFn,
    L: KernelFn,
    t: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Build the full system matrix A = I + K_lower + L_upper.

    Solving A * v = f gives the Fredholm solution directly.
    """
    M1 = len(t)
    A = np.eye(M1)
    A += make_lower_kernel_matrix(K, t, dt)
    A += make_upper_kernel_matrix(L, t, dt)
    return A


# ── D_t operator on the future sub-grid ─────────────────────────────────────

def make_D_matrix(
    K: KernelFn,
    L: KernelFn,
    t: NDArray[np.float64],
    dt: float,
    m: int,
) -> NDArray[np.float64]:
    """Build D_t matrix on the strictly-future sub-grid {t_{m+1}, …, t_M}.

    D_t = id + K_t + L_t^*  where, on the future sub-grid of size S = M - m:
        K_lower part  : K_t[k,j] = K(t[m+1+k], t[m+1+j]) * dt  for j < k
        L_upper^* part: L_upper[k,j] = L(t[m+1+j], t[m+1+k]) * dt  for j > k

    This mirrors the full Fredholm structure restricted to [t_m, T].

    Parameters
    ----------
    K, L : kernel functions.
    t    : full time grid.
    dt   : quadrature weight.
    m    : current time index; future sub-grid has size S = len(t) - 1 - m.

    Returns
    -------
    D_m : (S, S) matrix; identity if S == 0.
    """
    M = len(t) - 1
    S = M - m  # size of strictly-future sub-grid
    if S == 0:
        return np.eye(1)  # trivial – shouldn't be inverted

    D = np.eye(S)
    for k in range(S):
        for j in range(S):
            tk = t[m + 1 + k]
            tj = t[m + 1 + j]
            if j < k:
                D[k, j] += K(tk, tj) * dt          # K_t (lower)
            elif j > k:
                D[k, j] += L(tj, tk) * dt          # L_t^* (upper): L(t_j, t_k)
    return D


def condition_number(D: NDArray[np.float64]) -> float:
    """Return the 2-norm condition number of matrix D."""
    return float(np.linalg.cond(D))


# ── vectorised / batched versions ────────────────────────────────────────────

def make_lower_kernel_matrix_fast(
    K: KernelFn,
    t: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Vectorised lower-kernel matrix construction."""
    M1 = len(t)
    tm, tn = np.meshgrid(t, t, indexing="ij")  # tm[m,n]=t[m], tn[m,n]=t[n]
    mask_lower = np.tril(np.ones((M1, M1), dtype=bool), k=-1)
    K_vals = np.vectorize(K)(tm, tn)
    K_mat = np.where(mask_lower, K_vals * dt, 0.0)
    return K_mat


def make_upper_kernel_matrix_fast(
    L: KernelFn,
    t: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Vectorised upper-kernel matrix construction (L_upper[m,n]=L(t[n],t[m])*dt)."""
    M1 = len(t)
    tm, tn = np.meshgrid(t, t, indexing="ij")
    mask_upper = np.triu(np.ones((M1, M1), dtype=bool), k=1)
    L_vals = np.vectorize(L)(tn, tm)  # L(t[n], t[m])
    L_mat = np.where(mask_upper, L_vals * dt, 0.0)
    return L_mat


def make_D_matrix_fast(
    K: KernelFn,
    L: KernelFn,
    t: NDArray[np.float64],
    dt: float,
    m: int,
) -> NDArray[np.float64]:
    """Vectorised D_m matrix construction on future sub-grid."""
    M = len(t) - 1
    S = M - m
    if S == 0:
        return np.eye(1)
    t_fut = t[m + 1 : M + 1]  # shape (S,)
    tk, tj = np.meshgrid(t_fut, t_fut, indexing="ij")
    mask_lower = np.tril(np.ones((S, S), dtype=bool), k=-1)
    mask_upper = np.triu(np.ones((S, S), dtype=bool), k=1)
    K_vals = np.vectorize(K)(tk, tj)  # K(t_k, t_j)
    L_vals = np.vectorize(L)(tj, tk)  # L(t_j, t_k) = L_t^*
    D = np.eye(S)
    D += np.where(mask_lower, K_vals * dt, 0.0)
    D += np.where(mask_upper, L_vals * dt, 0.0)
    return D
