"""
State-to-functional transformation via kernel algebra and Volterra resolvents.

Validates Lemma 3.1 and Section 3 examples:
  - General Volterra LQ model
  - Liquidation with transient market impact
  - Advertising with delay (zero-kernel case)
  - Systemic risk with delayed control

Key operations
--------------
kernel_star_product(K1, K2)  : convolution  (K1 ★ K2)(t,s) = ∫₀ᵀ K1(t,r)K2(r,s)dr
volterra_resolvent(K)        : R satisfying  R = K + K ★ R = R + R ★ K
transform_state_to_functional : eliminate state from LQ objectives
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import linalg
from typing import Callable, Optional, Tuple


KernelFn = Callable[[float, float], float]


# ── kernel matrix algebra ─────────────────────────────────────────────────────

def kernel_star_product(
    K1_mat: NDArray[np.float64],
    K2_mat: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Compute kernel star-product (convolution) K1 ★ K2 on the discrete grid.

    (K1 ★ K2)[m, n] = Σ_k K1_mat[m, k] * K2_mat[k, n] * dt

    For lower-triangular Volterra kernels this is just:
        (K1 ★ K2)[m, n] = dt * (K1_mat @ K2_mat)[m, n]

    and the result is still lower-triangular.

    Parameters
    ----------
    K1_mat, K2_mat : lower-triangular kernel matrices, shape (M+1, M+1).
    dt             : quadrature weight.

    Returns
    -------
    K_star : (M+1, M+1) lower-triangular matrix.
    """
    return dt * (K1_mat @ K2_mat)


def volterra_resolvent(
    K_mat: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Compute the Volterra resolvent R satisfying R = K + K ★ R.

    Rearranges to: (I - K*dt) R = K  →  R = (I - K*dt)⁻¹ K.

    Equivalently, if K is strictly lower-triangular:
        (I - K*dt) is unit lower-triangular and the system can be solved
        by forward substitution.

    Parameters
    ----------
    K_mat : strictly lower-triangular Volterra kernel, shape (M+1, M+1).
    dt    : quadrature weight.

    Returns
    -------
    R_mat : resolvent kernel matrix, shape (M+1, M+1).
    """
    M1 = len(K_mat)
    I = np.eye(M1)
    # (I - K_mat * dt) R = K_mat  ← note the right-hand side is K, not I
    # (id - K)*R = K  →  R = (id - K)^{-1} K
    lhs = I - K_mat * dt
    R_mat = linalg.solve(lhs, K_mat)
    return R_mat


def kernel_apply(
    K_mat: NDArray[np.float64],
    v: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Apply kernel matrix K to vector v: (Kv)[m] = Σ_n K_mat[m,n]*v[n]*dt."""
    return dt * (K_mat @ v)


def kernel_adjoint_apply(
    K_mat: NDArray[np.float64],
    v: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Apply K^* (transpose) to v: (K^*v)[m] = Σ_n K_mat[n,m]*v[n]*dt."""
    return dt * (K_mat.T @ v)


# ── Volterra state simulation ─────────────────────────────────────────────────

def simulate_volterra_state(
    dynamics_kernel: NDArray[np.float64],
    control: NDArray[np.float64],
    x0: float,
    dt: float,
) -> NDArray[np.float64]:
    """Forward-simulate a Volterra state equation.

    x_t = x_0 + ∫₀ᵗ dynamics_kernel(t,s) u_s ds

    Discrete:  x[m] = x_0 + Σ_{n<m} dynamics_kernel[m,n] * u[n] * dt

    Parameters
    ----------
    dynamics_kernel : lower-triangular matrix, shape (M+1, M+1).
    control         : control vector u, shape (M+1,).
    x0              : initial state.
    dt              : quadrature weight.

    Returns
    -------
    x : state trajectory, shape (M+1,).
    """
    x = x0 + kernel_apply(dynamics_kernel, control, dt)
    return x


# ── objective equivalence test ────────────────────────────────────────────────

def compute_state_objective(
    x: NDArray[np.float64],
    u: NDArray[np.float64],
    Q_mat: NDArray[np.float64],
    R_mat: NDArray[np.float64],
    S_terminal: float,
    dt: float,
    T_idx: int,
) -> float:
    """Evaluate state-based LQ objective: ∫(x^T Q x + u^T R u)dt + S_T x_T²."""
    running = float(np.dot(x, Q_mat @ x)) * dt + float(np.dot(u, R_mat @ u)) * dt
    terminal = S_terminal * x[T_idx] ** 2
    return running + terminal


def compute_functional_objective(
    u: NDArray[np.float64],
    A2hat_mat: NDArray[np.float64],
    A3_mat: NDArray[np.float64],
    A4_mat: NDArray[np.float64],
    b: NDArray[np.float64],
    lam: float,
    dt: float,
) -> float:
    """Evaluate transformed functional objective for a single-agent case."""
    J = lam * float(np.dot(u, u)) * dt
    J += float(np.dot(u, A3_mat @ u)) * dt   # past cross-term
    J += float(np.dot(u, A4_mat.T @ u)) * dt  # future cross-term
    J += float(np.dot(u, A2hat_mat @ u)) * dt
    J -= float(np.dot(u, b)) * dt
    return J


# ── Lemma 3.1 transformation ──────────────────────────────────────────────────

def lemma31_transform(
    dynamics_kernel_mat: NDArray[np.float64],
    Q_scalar: float,
    S_scalar: float,
    q: NDArray[np.float64],
    t: NDArray[np.float64],
    dt: float,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute transformed functional kernels from Lemma 3.1.

    For a single-player state equation  x_t = x_0 + ∫₀ᵗ D(t,s) u_s ds
    and objective ∫₀ᵀ (Q x_t² + R u_t²) dt + S x_T²,
    the transformed functional coefficients are:

        Â₂(t,s) = R δ(t-s)           (local term, handled via λ = R)
        A_3(t,s) = D(T,t)^T S D(T,s) + ∫_s^T D(r,t)^T Q D(r,s) dr
        A_4(t,s) = A_3(t,s)          (symmetric for scalar case)
        signal b(t) = q(t) + terms from initial condition

    Parameters
    ----------
    dynamics_kernel_mat : D(t,s) lower-triangular matrix (representing ∫₀ᵗ D(t,s) ds).
    Q_scalar, S_scalar  : running and terminal cost weights.
    q                   : linear signal / forced term, shape (M+1,).
    t, dt               : grid.

    Returns
    -------
    A3_trans : transformed A_3 kernel matrix, shape (M+1, M+1).
    A4_trans : same as A_3 for symmetric scalar case.
    b_trans  : transformed signal, shape (M+1,).
    """
    M1 = len(t)
    D = dynamics_kernel_mat  # lower-triangular

    # A_3(t,s) = S * D[T_idx, t]^T * D[T_idx, s]  +  Q * ∫_max(t,s)^T D(r,t) D(r,s) dr
    # On the grid (scalar):
    # A_3_mat[m, n] = S * D[-1, m] * D[-1, n] + Q * Σ_{r≥max(m,n)} D[r,m]*D[r,n]*dt

    A3_trans = np.zeros((M1, M1))
    # Terminal contribution: S * D[M, m] * D[M, n]
    D_T = D[-1, :]  # row at T
    A3_trans += S_scalar * np.outer(D_T, D_T)

    # Running contribution: Q * ∫_max(t,s)^T D(r,t) D(r,s) dr
    for m in range(M1):
        for n in range(M1):
            r_start = max(m, n)
            A3_trans[m, n] += Q_scalar * np.dot(D[r_start:, m], D[r_start:, n]) * dt

    A4_trans = A3_trans.copy()

    # Transformed signal: b = q (no initial condition terms in simplified version)
    b_trans = q.copy()

    return A3_trans, A4_trans, b_trans


# ── liquidation example ───────────────────────────────────────────────────────

def liquidation_example(
    lam: float,
    phi: float,
    varrho: float,
    G_kernel: KernelFn,
    t: NDArray[np.float64],
    dt: float,
) -> Tuple[KernelFn, KernelFn, KernelFn, KernelFn]:
    """Return transformed kernel functions for the liquidation example.

    Transformed coefficients (from paper, Example liquidation):
        A_1 = A_4 = 0
        Â₂(t,s) = 2 varrho * 1_{s<t} + 2 phi * (T - t) * 1_{s<t}
        A_3(t,s) = 1_{s<t} * G(t,s)

    Parameters
    ----------
    lam, phi, varrho : model parameters.
    G_kernel         : transient impact kernel G(t,s).
    t, dt            : grid.

    Returns
    -------
    A1, A3, A4, A2hat : kernel functions.
    """
    T = t[-1]

    def A1(s, r):    return 0.0
    def A4(s, r):    return 0.0

    def A3(s, r):
        return G_kernel(s, r) if r < s else 0.0

    def A2hat(s, r):
        if r < s:
            return 2 * varrho + 2 * phi * (T - s)
        return 0.0

    return A1, A3, A4, A2hat


# ── advertising example ───────────────────────────────────────────────────────

def advertising_example() -> Tuple[KernelFn, KernelFn, KernelFn, KernelFn]:
    """Zero-kernel advertising example (all kernels = 0).

    Returns trivial kernel functions so the functional game collapses to
    a simple control problem: u^i_t = b^i_t / (2λ).
    """
    def zero(s, r): return 0.0
    return zero, zero, zero, zero


# ── systemic risk with delay ──────────────────────────────────────────────────

def systemic_risk_transform(
    beta: float,
    delay: float,
    t: NDArray[np.float64],
    dt: float,
) -> Tuple[KernelFn, KernelFn, KernelFn, KernelFn]:
    """Approximate transformation for systemic risk with delayed control.

    Models the delayed interaction as a Volterra kernel:
        K_delay(t, s) = beta * 1_{t - delay <= s < t}

    This is a simplified representation; the exact transformation
    involves a delay kernel measure which we approximate on the grid.

    Parameters
    ----------
    beta  : interaction strength.
    delay : control delay Δ.
    t     : time grid.
    dt    : quadrature weight.

    Returns
    -------
    A1, A3, A4, A2hat : kernel functions.
    """
    def A1(s, r): return 0.0

    def A2hat(s, r):
        if r < s:
            return beta if (s - r) <= delay else 0.0
        return 0.0

    def A3(s, r):
        return A2hat(s, r)  # symmetric delay contribution

    def A4(s, r):
        return A2hat(s, r)

    return A1, A3, A4, A2hat


# ── objective equivalence validation ──────────────────────────────────────────

def validate_objective_equivalence(
    dynamics_kernel_mat: NDArray[np.float64],
    Q_scalar: float,
    S_scalar: float,
    lam: float,
    q: NDArray[np.float64],
    x0: float,
    test_controls: NDArray[np.float64],
    t: NDArray[np.float64],
    dt: float,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate that the Lemma 3.1 transformed objective matches the state objective.

    The state objective is:
        J_state = Q*dt*||x||² + lam*dt*||u||² + S*x_T²
    where x_t = x0 + (D @ u)[t] * dt.

    The transformed functional form (Lemma 3.1, x0 correction included) is:
        J_func = lam*dt*||u||² + dt²*(u^T @ A3 @ u) - dt*(b_x0^T @ u) + c0
    where:
        A3[m,n]  = S*D[-1,m]*D[-1,n] + Q*dt*Σ_{r≥max(m,n)} D[r,m]*D[r,n]
        b_x0[n]  = -2*x0*(Q*dt*Σ_r D[r,n] + S*D[-1,n])   (x0 initial-state correction)
        c0       = (Q*(M+1)*dt + S)*x0²                    (x0 constant)

    Parameters
    ----------
    dynamics_kernel_mat : D(t,s) lower-triangular matrix, shape (M+1, M+1).
    Q_scalar, S_scalar  : running and terminal cost weights.
    lam                 : running cost on u.
    q                   : unused here; reserved for signal consistency tests.
    x0                  : initial state value.
    test_controls       : array of shape (K, M+1).
    t, dt               : time grid.

    Returns
    -------
    J_state_vals    : shape (K,).
    J_func_vals     : shape (K,).
    relative_errors : |J_state - J_func| / (|J_state| + eps), shape (K,).
    """
    M1 = len(t)
    D = dynamics_kernel_mat

    # Lemma 3.1 A3 matrix (pure quadratic kernel, q not needed for pure-quadratic test)
    A3_trans, _, _ = lemma31_transform(D, Q_scalar, S_scalar, np.zeros(M1), t, dt)

    # x0-dependent linear correction to the functional signal
    # b_x0[n] = -2*x0*(Q*dt*Σ_r D[r,n] + S*D[-1,n])
    b_x0 = -2.0 * x0 * (Q_scalar * dt * D.sum(axis=0) + S_scalar * D[-1, :])

    # x0 constant term: Q*T*x0² + S*x0²  (T ≈ (M+1)*dt)
    c0 = (Q_scalar * (M1 * dt) + S_scalar) * x0 ** 2

    J_state_vals: list[float] = []
    J_func_vals:  list[float] = []

    for u in test_controls:
        # State trajectory from Volterra equation
        x = x0 + D @ u * dt

        # Original state objective (pure quadratic, no linear signal term)
        J_s = Q_scalar * dt * float(np.dot(x, x)) + lam * dt * float(np.dot(u, u)) + S_scalar * x[-1] ** 2
        J_state_vals.append(J_s)

        # Transformed functional objective: correct dt² scaling + x0 correction
        # J_func = lam*dt*<u,u> + dt²*u^T@A3@u - dt*b_x0^T@u + c0
        J_f = (
            lam * dt * float(np.dot(u, u))
            + dt ** 2 * float(np.dot(u, A3_trans @ u))
            - dt * float(np.dot(b_x0, u))
            + c0
        )
        J_func_vals.append(J_f)

    J_state_arr = np.array(J_state_vals)
    J_func_arr  = np.array(J_func_vals)
    relative_errors = np.abs(J_state_arr - J_func_arr) / (np.abs(J_state_arr) + 1e-14)

    return J_state_arr, J_func_arr, relative_errors
