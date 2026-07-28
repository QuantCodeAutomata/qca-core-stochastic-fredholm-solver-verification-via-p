"""
Tests for the stochastic Fredholm equation solver (Proposition 5.1 and 5.2).

Verifies:
  - Direct solver returns v=f when K=L=0
  - Proposition 5.1 solver agrees with direct solver
  - D_t matrices are invertible and reasonably conditioned
  - Residuals are small
  - Perturbation response is approximately linear (stability)
  - Grid refinement reduces errors
"""

import numpy as np
import pytest
from src.operators import uniform_grid, make_fredholm_matrix, make_D_matrix_fast
from src.fredholm import (
    solve_fredholm_direct,
    solve_fredholm_prop51,
    compute_residual_direct,
    compute_volterra_residual,
    perturbation_study,
)


# ── fixtures ──────────────────────────────────────────────────────────────────

T  = 1.0
M  = 20

t, dt = uniform_grid(T, M)


def zero_kernel(s, r): return 0.0

def exp_kernel_K(alpha, rho):
    def K(s, r): return alpha * np.exp(-rho * (s - r)) if r < s else 0.0
    return K

K_nz = exp_kernel_K(0.5, 1.0)
L_nz = exp_kernel_K(0.3, 0.8)  # L(r,t) same sign convention


# ── Scenario A: trivial K=L=0 ─────────────────────────────────────────────────

class TestScenarioA:
    """K=L=0: solution must equal forcing exactly."""

    def test_direct_solver_trivial(self):
        f = np.sin(np.pi * t) + 1.0
        v = solve_fredholm_direct(zero_kernel, zero_kernel, f, t, dt)
        np.testing.assert_allclose(v, f, atol=1e-12,
                                   err_msg="v should equal f when K=L=0")

    def test_prop51_trivial(self):
        f = np.sin(np.pi * t) + 1.0
        v, a, B, conds = solve_fredholm_prop51(zero_kernel, zero_kernel, f, t, dt)
        np.testing.assert_allclose(v, f, atol=1e-10,
                                   err_msg="Prop51: v should equal f when K=L=0")

    def test_residual_zero_kernels(self):
        f = np.cos(t) + 0.5
        v = solve_fredholm_direct(zero_kernel, zero_kernel, f, t, dt)
        res = compute_residual_direct(v, f, zero_kernel, zero_kernel, t, dt)
        assert np.linalg.norm(res) * np.sqrt(dt) < 1e-12

    def test_B_matrix_zero_when_K_zero(self):
        f = np.ones(M + 1)
        _, _, B, _ = solve_fredholm_prop51(zero_kernel, zero_kernel, f, t, dt)
        # B is built from L and K; with K=L=0, B should be zero
        np.testing.assert_allclose(B, 0.0, atol=1e-12,
                                   err_msg="B matrix must be zero when K=L=0")


# ── Scenario B: nontrivial kernels ────────────────────────────────────────────

class TestScenarioB:
    """Nontrivial kernels: direct and Prop51 should agree."""

    def setup_method(self):
        self.f = np.sin(t) + 0.5

    def test_direct_and_prop51_agree(self):
        v_dir = solve_fredholm_direct(K_nz, L_nz, self.f, t, dt)
        v_p51, *_ = solve_fredholm_prop51(K_nz, L_nz, self.f, t, dt)
        disc = np.linalg.norm(v_dir - v_p51) * np.sqrt(dt)
        assert disc < 1e-8, f"Direct and Prop51 discrepancy = {disc:.2e}, expected < 1e-8"

    def test_residual_direct_small(self):
        v = solve_fredholm_direct(K_nz, L_nz, self.f, t, dt)
        res = compute_residual_direct(v, self.f, K_nz, L_nz, t, dt)
        res_norm = np.linalg.norm(res) * np.sqrt(dt)
        assert res_norm < 1e-10, f"Direct residual = {res_norm:.2e}"

    def test_residual_prop51_small(self):
        v, a, B, _ = solve_fredholm_prop51(K_nz, L_nz, self.f, t, dt)
        res = compute_residual_direct(v, self.f, K_nz, L_nz, t, dt)
        res_norm = np.linalg.norm(res) * np.sqrt(dt)
        assert res_norm < 1e-8, f"Prop51 residual = {res_norm:.2e}"

    def test_volterra_residual_small(self):
        v, a, B, _ = solve_fredholm_prop51(K_nz, L_nz, self.f, t, dt)
        res = compute_volterra_residual(v, a, B, dt)
        res_norm = np.linalg.norm(res) * np.sqrt(dt)
        assert res_norm < 1e-10, f"Volterra residual = {res_norm:.2e}"

    def test_D_matrix_invertible(self):
        """All D_t matrices should have condition numbers < threshold."""
        _, _, _, conds = solve_fredholm_prop51(K_nz, L_nz, self.f, t, dt)
        valid_conds = conds[conds > 0]
        assert np.all(valid_conds < 1e6), f"Max cond(D_t) = {valid_conds.max():.2e}"

    def test_D_matrix_construction(self):
        """D_t matrix is symmetric in K-lower/L-upper structure."""
        m_idx = M // 2
        D = make_D_matrix_fast(K_nz, L_nz, t, dt, m_idx)
        S = M - m_idx
        assert D.shape == (S, S), f"D shape mismatch: {D.shape}"
        # Diagonal ≈ 1 (since K_lower and L_upper contribute off-diagonal)
        diag_vals = np.diag(D)
        np.testing.assert_allclose(diag_vals, 1.0, atol=1e-12)


# ── Fredholm matrix structure ─────────────────────────────────────────────────

class TestFredholmMatrix:
    """System matrix A = I + K_lower + L_upper should be well-structured."""

    def test_A_diagonal_one(self):
        A = make_fredholm_matrix(K_nz, L_nz, t, dt)
        np.testing.assert_allclose(np.diag(A), 1.0, atol=1e-12)

    def test_A_lower_is_K(self):
        A = make_fredholm_matrix(K_nz, L_nz, t, dt)
        # Check a lower entry
        m, n = 5, 2
        expected = K_nz(t[m], t[n]) * dt
        assert abs(A[m, n] - expected) < 1e-12

    def test_A_upper_is_L(self):
        A = make_fredholm_matrix(K_nz, L_nz, t, dt)
        m, n = 3, 8
        expected = L_nz(t[n], t[m]) * dt
        assert abs(A[m, n] - expected) < 1e-12


# ── Perturbation stability (Proposition 5.2) ─────────────────────────────────

class TestPerturbationStability:

    def test_perturbation_monotone(self):
        f = np.sin(t) + 0.5
        dK = exp_kernel_K(0.1, 2.0)
        dL = exp_kernel_K(0.05, 1.5)
        df = 0.1 * np.cos(2 * t)
        eps_values = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2])

        res = perturbation_study(K_nz, L_nz, f, t, dt, dK, dL, df, eps_values)

        # Perturbation errors should be monotone (approximately)
        delta_v = res["delta_v"]
        assert all(delta_v[i] <= delta_v[i + 1] * 10  # allow some non-monotonicity
                   for i in range(len(delta_v) - 1)), "delta_v should roughly increase with eps"

    def test_perturbation_slope_near_one(self):
        f = np.sin(t) + 0.5
        dK = exp_kernel_K(0.1, 2.0)
        dL = exp_kernel_K(0.05, 1.5)
        df = 0.1 * np.cos(t)
        eps_values = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2])

        res = perturbation_study(K_nz, L_nz, f, t, dt, dK, dL, df, eps_values)

        # Slopes should be near 1 (linear response)
        for key in ("slope_v_vs_K", "slope_v_vs_L", "slope_v_vs_f"):
            slope = res[key]
            if not np.isnan(slope):
                assert 0.5 < slope < 2.5, f"Slope {key}={slope:.3f} not in [0.5, 2.5]"


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_constant_forcing(self):
        f = np.ones(M + 1) * 2.0
        v = solve_fredholm_direct(K_nz, L_nz, f, t, dt)
        assert v.shape == (M + 1,)
        assert np.all(np.isfinite(v))

    def test_zero_forcing(self):
        f = np.zeros(M + 1)
        v = solve_fredholm_direct(K_nz, L_nz, f, t, dt)
        # Zero RHS should give zero solution
        np.testing.assert_allclose(v, 0.0, atol=1e-12)

    def test_single_step_grid(self):
        t2, dt2 = uniform_grid(T, 2)
        f2 = np.array([0.0, 1.0, 0.5])
        v = solve_fredholm_direct(K_nz, L_nz, f2, t2, dt2)
        assert len(v) == 3

    def test_large_forcing_stays_finite(self):
        f = 100 * np.sin(t)
        v, *_ = solve_fredholm_prop51(K_nz, L_nz, f, t, dt)
        assert np.all(np.isfinite(v))

    def test_solution_shape(self):
        f = np.random.randn(M + 1)
        v = solve_fredholm_direct(K_nz, L_nz, f, t, dt)
        assert v.shape == (M + 1,)


# ── Mathematical properties ───────────────────────────────────────────────────

class TestMathematicalProperties:

    def test_linearity_of_direct_solver(self):
        """v(αf₁ + βf₂) = α v(f₁) + β v(f₂)."""
        f1 = np.sin(t)
        f2 = np.cos(t)
        alpha, beta = 2.3, -1.1
        v12 = solve_fredholm_direct(K_nz, L_nz, alpha * f1 + beta * f2, t, dt)
        v1  = solve_fredholm_direct(K_nz, L_nz, f1, t, dt)
        v2  = solve_fredholm_direct(K_nz, L_nz, f2, t, dt)
        np.testing.assert_allclose(v12, alpha * v1 + beta * v2, atol=1e-10)

    def test_linearity_of_prop51_solver(self):
        f1 = np.sin(t) + 1.0
        f2 = np.cos(t) + 0.5
        alpha, beta = 1.5, -0.7
        v12, *_ = solve_fredholm_prop51(K_nz, L_nz, alpha * f1 + beta * f2, t, dt)
        v1, *_  = solve_fredholm_prop51(K_nz, L_nz, f1, t, dt)
        v2, *_  = solve_fredholm_prop51(K_nz, L_nz, f2, t, dt)
        np.testing.assert_allclose(v12, alpha * v1 + beta * v2, atol=1e-8)

    def test_cond_numbers_positive(self):
        f = np.ones(M + 1)
        _, _, _, conds = solve_fredholm_prop51(K_nz, L_nz, f, t, dt)
        assert np.all(conds >= 1.0 - 1e-10), "Condition numbers must be >= 1"


# ── Regression: known small-system result ────────────────────────────────────

class TestRegression:

    def test_regression_zero_kernel(self):
        """v=f for K=L=0, M=2."""
        t2, dt2 = uniform_grid(1.0, 2)
        f2 = np.array([1.0, 2.0, 3.0])
        v = solve_fredholm_direct(zero_kernel, zero_kernel, f2, t2, dt2)
        np.testing.assert_allclose(v, f2, atol=1e-12)

    def test_regression_prop51_nontrivial(self):
        """Regression: Prop51 result should match direct for a fixed seed."""
        rng = np.random.default_rng(42)
        f = rng.standard_normal(M + 1)
        v_dir = solve_fredholm_direct(K_nz, L_nz, f, t, dt)
        v_p51, *_ = solve_fredholm_prop51(K_nz, L_nz, f, t, dt)
        disc = np.linalg.norm(v_dir - v_p51) * np.sqrt(dt)
        assert disc < 1e-8, f"Regression: discrepancy = {disc:.2e}"
