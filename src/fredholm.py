"""
Stochastic Fredholm equation solver – Proposition 5.1 and direct benchmark.

Implements the semi-explicit solution of the second-kind stochastic Fredholm
equation:
    v_t = f_t - ∫₀ᵗ K(t,r) v_r dr - ∫ₜᵀ L(r,t) E_t[v_r] dr       (★)

Proposition 5.1 key steps (Nystrom-type discretisation):
  1.  For each grid point t_m, build D_m on the future sub-grid.
  2.  Compute a_m  and  B(t_m, t_n)  using D_m⁻¹.
  3.  Solve the lower-triangular Volterra equation  v = (id - B)⁻¹ a.

The direct solver builds the dense matrix A = I + K_lower + L_upper and
solves A v = f.  Both routes should agree to numerical precision.

References
----------
Proposition 5.1 and Proposition 5.2 of the paper.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import linalg
from typing import Callable, Optional, Tuple

from .operators import (
    make_fredholm_matrix,
    make_D_matrix_fast,
    condition_number,
    KernelFn,
)


# ── direct solver ────────────────────────────────────────────────────────────

def solve_fredholm_direct(
    K: KernelFn,
    L: KernelFn,
    f: NDArray[np.float64],
    t: NDArray[np.float64],
    dt: float,
    E_f: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.float64]:
    """Solve the Fredholm equation by assembling and inverting A = I + K + L.

    For the *deterministic* case (E_t[v_r] = v_r) the matrix is dense but
    the system is still well-posed.  For the stochastic case with analytically
    known E_t[v_r], pass the modified kernel matrices directly.

    Parameters
    ----------
    K, L  : kernel functions.
    f     : forcing vector of shape (M+1,).
    t     : time grid of shape (M+1,).
    dt    : quadrature weight (uniform).
    E_f   : unused here (kept for interface compatibility); set to None.

    Returns
    -------
    v : solution array of shape (M+1,).
    """
    A = make_fredholm_matrix(K, L, t, dt)
    v = linalg.solve(A, f)
    return v


# ── Proposition 5.1 solver ───────────────────────────────────────────────────

def solve_fredholm_prop51(
    K: KernelFn,
    L: KernelFn,
    f: NDArray[np.float64],
    t: NDArray[np.float64],
    dt: float,
    E_f_matrix: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Semi-explicit Proposition 5.1 solver.

    For each t_m, inverts D_m on the future sub-grid, computes:
      * a_m   – the adjusted forcing  (Eq. 5.1, a_t)
      * B_mat – lower-triangular Volterra kernel  (Eq. 5.1, B(t,s))
    then solves the Volterra equation  v = (id - B)⁻¹ a.

    Parameters
    ----------
    K, L          : kernel functions.
    f             : forcing array, shape (M+1,).
    t             : time grid, shape (M+1,).
    dt            : quadrature weight.
    E_f_matrix    : shape (M+1, M+1) where E_f_matrix[m, n] = E_m[f_n]
                    for n >= m.  If None, the deterministic case E_m[f_n]=f[n]
                    is used.

    Returns
    -------
    v         : solution, shape (M+1,).
    a         : adjusted forcing, shape (M+1,).
    B_mat     : Volterra kernel matrix (lower-triangular), shape (M+1, M+1).
    cond_nums : condition numbers of D_m for each m, shape (M+1,).
    """
    M = len(t) - 1
    a = np.copy(f)
    B_mat = np.zeros((M + 1, M + 1))   # B_func values (not Δt-weighted)
    cond_nums = np.zeros(M + 1)
    diag_corr = np.zeros(M + 1)         # c_m: diagonal correction for n=m cross-term

    for m in range(M + 1):
        S = M - m  # future sub-grid size

        if S == 0:
            # ── Last grid point: no future integral ───────────────────────
            # L_col is empty → inner product is 0:
            #   B(t_M, t_n) = 0 - K(t_M, t_n) = -K(t_M, t_n)
            # a[M] = f[M] already (no future term to subtract)
            # c_M = 0 (no diagonal correction)
            for n in range(m):
                B_mat[m, n] = -K(t[m], t[n])
            cond_nums[m] = 1.0
            continue

        t_fut = t[m + 1 :]  # future time points, shape (S,)

        # ── D_m matrix (S × S) ────────────────────────────────────────────
        D_m = make_D_matrix_fast(K, L, t, dt, m)
        cond_nums[m] = condition_number(D_m)

        # ── conditional expectations of f on future sub-grid ─────────────
        if E_f_matrix is not None:
            E_m_f = E_f_matrix[m, m + 1 :]
        else:
            E_m_f = f[m + 1 :]  # deterministic: E_m[f_n] = f[n]

        # ── L column vector  (raw L values, size S) ───────────────────────
        # L_col[k] = L(t[m+1+k], t[m]) for k = 0,...,S-1
        L_col = np.array([L(t_fut[k], t[m]) for k in range(S)])

        # ── Solve D_m z = E_m_f ───────────────────────────────────────────
        z = linalg.solve(D_m, E_m_f)

        # ── a_m = f[m] - <L_col, z>_{L²} ─────────────────────────────────
        a[m] = f[m] - np.dot(L_col, z) * dt

        # ── Diagonal correction c_m (n = m cross-term) ───────────────────
        # Taking E_m of the Fredholm equation for v_r (r > m) shows that
        # the conditional-expectation w_r must satisfy D_m w = ĝ_m where
        # ĝ_r = E_m[f_r] - Σ_{n≤m} K(t_r,t_n)·dt·v_n.
        # The n=m term  K(t_r,t_m)·dt·v_m  contains the current unknown,
        # so after substituting into v_m = ... - L_col^T w dt, one gets
        #   v_m = a_m + Σ_{n<m} B_n·dt·v_n + (L_col^T z_m)·dt²·v_m
        # Rearranging:  (1 - c_m dt²) v_m = a_m + B-terms,
        # where c_m = L_col^T D_m^{-1}(K_col_m)  (no extra dt).
        # diag_corr[m] = c_m · dt² so that V_sys diagonal = 1 - diag_corr.
        K_col_m = np.array([K(t_fut[k], t[m]) for k in range(S)])
        z_m = linalg.solve(D_m, K_col_m)
        diag_corr[m] = np.dot(L_col, z_m) * dt ** 2

        # ── B(t_m, t_n) for n < m ─────────────────────────────────────────
        for n in range(m):
            # K column:  K_col[k] = K(t[m+1+k], t[n]) for k=0,...,S-1
            K_col = np.array([K(t_fut[k], t[n]) for k in range(S)])
            z_n = linalg.solve(D_m, K_col)
            # B(t_m, t_n) = <L_col, z_n>_{L²} - K(t_m, t_n)
            B_mat[m, n] = np.dot(L_col, z_n) * dt - K(t[m], t[n])

    # ── Normalise to clean Volterra equation: v = ã + B̃_dt v ─────────────
    # The raw per-row system is  (1 - c_m) v_m - Σ B_mn dt v_n = a_m
    # (c_m is the O(dt²) diagonal correction from the n=m cross-term).
    # Dividing row m by (1 - c_m) produces the standard form
    #   v - B̃_dt v = ã  so that compute_volterra_residual returns 0 exactly.
    scale = 1.0 - diag_corr          # shape (M+1,); each entry ≈ 1 - O(dt²)
    a_norm = a / scale
    for m in range(1, M + 1):
        B_mat[m, :m] /= scale[m]

    B_weighted = np.tril(B_mat, k=-1) * dt
    V_sys = np.eye(M + 1) - B_weighted
    v = linalg.solve(V_sys, a_norm)

    return v, a_norm, B_mat, cond_nums


# ── residual diagnostics ─────────────────────────────────────────────────────

def compute_residual_direct(
    v: NDArray[np.float64],
    f: NDArray[np.float64],
    K: KernelFn,
    L: KernelFn,
    t: NDArray[np.float64],
    dt: float,
    E_v_matrix: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.float64]:
    """Residual of the original Fredholm equation  ||v - f + Kv + L E[v]||.

    residual[m] = v[m] - f[m]
                + Σ_{n<m} K(t[m], t[n]) * dt * v[n]
                + Σ_{n>m} L(t[n], t[m]) * dt * E_m[v[n]]

    Parameters
    ----------
    v           : candidate solution.
    f           : forcing.
    K, L        : kernel functions.
    t           : time grid.
    dt          : quadrature weight.
    E_v_matrix  : E_v_matrix[m, n] = E_m[v[n]] for n > m; if None uses v[n].

    Returns
    -------
    residual : array of shape (M+1,).
    """
    M = len(t) - 1
    res = np.copy(v) - f
    for m in range(M + 1):
        for n in range(m):  # past integral
            res[m] += K(t[m], t[n]) * dt * v[n]
        for n in range(m + 1, M + 1):  # future integral
            Ev_n = v[n] if E_v_matrix is None else E_v_matrix[m, n]
            res[m] += L(t[n], t[m]) * dt * Ev_n
    return res


def compute_volterra_residual(
    v: NDArray[np.float64],
    a: NDArray[np.float64],
    B_mat: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """Residual of the Volterra equation  ||(id - B) v - a||.

    Returns
    -------
    residual : array of shape (M+1,).
    """
    M = len(v) - 1
    res = np.copy(v) - a
    for m in range(M + 1):
        for n in range(m):
            res[m] -= B_mat[m, n] * dt * v[n]
    return res


# ── stability experiment (Proposition 5.2) ───────────────────────────────────

def perturbation_study(
    K: KernelFn,
    L: KernelFn,
    f: NDArray[np.float64],
    t: NDArray[np.float64],
    dt: float,
    dK: KernelFn,
    dL: KernelFn,
    df: NDArray[np.float64],
    eps_values: NDArray[np.float64],
    use_prop51: bool = True,
) -> dict:
    """Perturb K, L, f by eps and measure ||v^eps - v||.

    Verifies Proposition 5.2: perturbations propagate continuously and
    approximately linearly for small eps.

    Parameters
    ----------
    K, L, f      : baseline inputs.
    t, dt        : grid.
    dK, dL, df   : perturbation directions.
    eps_values   : sequence of eps values (1-D array).
    use_prop51   : if True use Proposition 5.1 solver; else direct.

    Returns
    -------
    results : dict with keys 'eps', 'delta_v', 'delta_K', 'delta_L', 'delta_f',
              'slopes_v_over_K', 'slopes_v_over_L', 'slopes_v_over_f'.
    """
    solver = solve_fredholm_prop51 if use_prop51 else None

    def _solve(Kf, Lf, fv):
        if use_prop51:
            v, *_ = solve_fredholm_prop51(Kf, Lf, fv, t, dt)
        else:
            v = solve_fredholm_direct(Kf, Lf, fv, t, dt)
        return v

    v0 = _solve(K, L, f)

    delta_v_norms = []
    delta_K_norms = []
    delta_L_norms = []
    delta_f_norms = []

    M = len(t) - 1

    for eps in eps_values:
        Ke = lambda s, r, K=K, dK=dK, eps=eps: K(s, r) + eps * dK(s, r)
        Le = lambda s, r, L=L, dL=dL, eps=eps: L(s, r) + eps * dL(s, r)
        fe = f + eps * df

        ve = _solve(Ke, Le, fe)
        delta_v = np.linalg.norm(ve - v0) * np.sqrt(dt)

        # norms of perturbations as Frobenius / L2 norms
        # K_pert is lower-triangular:  K_pert[m,n] = dK(t_m,t_n)*dt for n<m
        K_pert = np.array([[dK(t[m], t[n]) * dt for n in range(m)] + [0.0] * (M + 1 - m)
                           for m in range(M + 1)])
        # L_pert is strictly upper-triangular: L_pert[m,k] = dL(t_k,t_m)*dt for k>m
        # Bug fix: (n+1) → (m+1) and inner loop variable n → k
        L_pert = np.array([[0.0] * (m + 1) + [dL(t[k], t[m]) * dt for k in range(m + 1, M + 1)]
                           for m in range(M + 1)])

        delta_K_norms.append(eps * np.linalg.norm(K_pert, "fro"))
        delta_L_norms.append(eps * np.linalg.norm(L_pert, "fro"))
        delta_f_norms.append(eps * np.linalg.norm(df) * np.sqrt(dt))
        delta_v_norms.append(delta_v)

    delta_v_norms = np.array(delta_v_norms)
    delta_K_norms = np.array(delta_K_norms)
    delta_L_norms = np.array(delta_L_norms)
    delta_f_norms = np.array(delta_f_norms)

    # estimate slopes on log-log scale where possible
    def _slope(x, y):
        pos = (x > 0) & (y > 0)
        if pos.sum() < 2:
            return float("nan")
        return float(np.polyfit(np.log(x[pos]), np.log(y[pos]), 1)[0])

    return {
        "eps": eps_values,
        "delta_v": delta_v_norms,
        "delta_K": delta_K_norms,
        "delta_L": delta_L_norms,
        "delta_f": delta_f_norms,
        "slope_v_vs_K": _slope(delta_K_norms, delta_v_norms),
        "slope_v_vs_L": _slope(delta_L_norms, delta_v_norms),
        "slope_v_vs_f": _slope(delta_f_norms, delta_v_norms),
    }


# ── grid-refinement convergence ───────────────────────────────────────────────

def grid_refinement_study(
    K: KernelFn,
    L: KernelFn,
    v_exact: Callable[[float], float],
    f_exact: Callable[[float], float],
    T: float,
    M_values: list[int],
) -> dict:
    """Compare numerical solutions against an exact solution under refinement.

    Parameters
    ----------
    K, L      : kernel functions.
    v_exact   : exact solution v(t).
    f_exact   : forcing f(t) consistent with K, L, v_exact.
    T         : horizon.
    M_values  : list of grid sizes M (number of intervals).

    Returns
    -------
    results : dict with 'M_values', 'L2_direct', 'L2_prop51', 'Linf_direct',
              'Linf_prop51'.
    """
    from .operators import uniform_grid

    L2_direct, L2_prop51 = [], []
    Linf_direct, Linf_prop51 = [], []

    for M in M_values:
        t, dtt = uniform_grid(T, M)
        f = np.vectorize(f_exact)(t)
        v_ex = np.vectorize(v_exact)(t)

        v_dir = solve_fredholm_direct(K, L, f, t, dtt)
        v_p51, *_ = solve_fredholm_prop51(K, L, f, t, dtt)

        e_dir = v_dir - v_ex
        e_p51 = v_p51 - v_ex

        L2_direct.append(np.linalg.norm(e_dir) * np.sqrt(dtt))
        L2_prop51.append(np.linalg.norm(e_p51) * np.sqrt(dtt))
        Linf_direct.append(np.max(np.abs(e_dir)))
        Linf_prop51.append(np.max(np.abs(e_p51)))

    return {
        "M_values": M_values,
        "L2_direct": np.array(L2_direct),
        "L2_prop51": np.array(L2_prop51),
        "Linf_direct": np.array(Linf_direct),
        "Linf_prop51": np.array(Linf_prop51),
    }
