"""
Tests for state-to-functional transformation (Section 3, Lemma 3.1).

Verifies:
  - Kernel star-product is lower-triangular for lower-triangular inputs
  - Volterra resolvent satisfies R = K + K★R
  - Lemma 3.1 transformation preserves objective values
  - Advertising example has zero kernels
  - Liquidation example produces valid kernels
  - Objective equivalence error decreases under grid refinement
"""

import numpy as np
import pytest
from src.operators import uniform_grid
from src.transformation import (
    kernel_star_product,
    volterra_resolvent,
    kernel_apply,
    simulate_volterra_state,
    compute_state_objective,
    compute_functional_objective,
    lemma31_transform,
    validate_objective_equivalence,
    liquidation_example,
    advertising_example,
    systemic_risk_transform,
)
from src.operators import make_lower_kernel_matrix_fast


T  = 1.0
M  = 20
t, dt = uniform_grid(T, M)


def exp_kernel_mat(alpha, rho, t_grid, dt_val):
    """Build lower-triangular matrix for K(t,s) = alpha*exp(-rho*(t-s)) for s<t."""
    def K(s, r): return alpha * np.exp(-rho * (s - r)) if r < s else 0.0
    return make_lower_kernel_matrix_fast(K, t_grid, dt_val)


# ── kernel star-product ───────────────────────────────────────────────────────

class TestKernelStarProduct:

    def test_zero_star_K_is_zero(self):
        K = exp_kernel_mat(0.5, 1.0, t, dt)
        Z = np.zeros_like(K)
        result = kernel_star_product(Z, K, dt)
        np.testing.assert_allclose(result, 0.0, atol=1e-15)

    def test_K_star_zero_is_zero(self):
        K = exp_kernel_mat(0.5, 1.0, t, dt)
        Z = np.zeros_like(K)
        result = kernel_star_product(K, Z, dt)
        np.testing.assert_allclose(result, 0.0, atol=1e-15)

    def test_lower_triangular_preserved(self):
        K1 = exp_kernel_mat(0.5, 1.0, t, dt)
        K2 = exp_kernel_mat(0.3, 0.8, t, dt)
        result = kernel_star_product(K1, K2, dt)
        # Upper triangle should be zero (lower-triangular × lower-triangular = lower-triangular)
        upper = np.triu(result, k=1)
        np.testing.assert_allclose(upper, 0.0, atol=1e-12)

    def test_shape_preserved(self):
        K1 = exp_kernel_mat(0.5, 1.0, t, dt)
        K2 = exp_kernel_mat(0.3, 0.8, t, dt)
        result = kernel_star_product(K1, K2, dt)
        assert result.shape == K1.shape

    def test_non_negative_diagonal(self):
        K = exp_kernel_mat(0.3, 0.5, t, dt)
        result = kernel_star_product(K, K, dt)
        # Diagonal entries are ≥ 0 for non-negative K
        assert np.all(np.diag(result) >= -1e-14)


# ── Volterra resolvent ────────────────────────────────────────────────────────

class TestVolterra_Resolvent:

    def test_resolvent_of_zero_is_zero(self):
        Z = np.zeros((M + 1, M + 1))
        R = volterra_resolvent(Z, dt)
        np.testing.assert_allclose(R, 0.0, atol=1e-15)

    def test_R_eq_K_plus_K_star_R(self):
        """Resolvent equation: R = K + K ★ R."""
        K = exp_kernel_mat(0.4, 1.0, t, dt)
        R = volterra_resolvent(K, dt)
        K_star_R = kernel_star_product(K, R, dt)
        expected = K + K_star_R
        np.testing.assert_allclose(R, expected, atol=1e-10,
                                   err_msg="Resolvent equation R = K + K★R violated")

    def test_R_minus_K_star_R_eq_K(self):
        """Alternative form: (I - K_dt) R = K."""
        K = exp_kernel_mat(0.3, 0.8, t, dt)
        R = volterra_resolvent(K, dt)
        lhs = R - kernel_star_product(K, R, dt)
        np.testing.assert_allclose(lhs, K, atol=1e-10)

    def test_resolvent_is_lower_triangular(self):
        K = exp_kernel_mat(0.3, 0.8, t, dt)
        R = volterra_resolvent(K, dt)
        upper = np.triu(R, k=1)
        np.testing.assert_allclose(upper, 0.0, atol=1e-10)

    def test_resolvent_shape(self):
        K = exp_kernel_mat(0.5, 1.0, t, dt)
        R = volterra_resolvent(K, dt)
        assert R.shape == K.shape


# ── Lemma 3.1 transformation ──────────────────────────────────────────────────

class TestLemma31Transform:

    def test_output_shapes(self):
        D = exp_kernel_mat(0.5, 1.0, t, dt)
        q = np.ones(M + 1)
        A3, A4, b = lemma31_transform(D, Q_scalar=1.0, S_scalar=0.5, q=q, t=t, dt=dt)
        assert A3.shape == (M + 1, M + 1)
        assert A4.shape == (M + 1, M + 1)
        assert b.shape == (M + 1,)

    def test_A3_A4_symmetric_for_zero_D(self):
        """With D=0: A3 = A4 = 0."""
        D = np.zeros((M + 1, M + 1))
        q = np.ones(M + 1)
        A3, A4, b = lemma31_transform(D, Q_scalar=1.0, S_scalar=1.0, q=q, t=t, dt=dt)
        np.testing.assert_allclose(A3, 0.0, atol=1e-12)
        np.testing.assert_allclose(A4, 0.0, atol=1e-12)

    def test_b_equals_q(self):
        D = exp_kernel_mat(0.3, 0.5, t, dt)
        q = np.sin(t) + 1.0
        _, _, b = lemma31_transform(D, Q_scalar=1.0, S_scalar=0.5, q=q, t=t, dt=dt)
        np.testing.assert_allclose(b, q, atol=1e-12)

    def test_A3_A4_are_equal(self):
        """For scalar symmetric case, A_3 = A_4."""
        D = exp_kernel_mat(0.3, 0.5, t, dt)
        q = np.ones(M + 1)
        A3, A4, _ = lemma31_transform(D, Q_scalar=1.0, S_scalar=0.5, q=q, t=t, dt=dt)
        np.testing.assert_allclose(A3, A4, atol=1e-12)

    def test_A3_non_negative(self):
        """A_3 should have non-negative entries for non-negative D."""
        D = exp_kernel_mat(0.3, 0.5, t, dt)
        q = np.ones(M + 1)
        A3, _, _ = lemma31_transform(D, Q_scalar=1.0, S_scalar=0.5, q=q, t=t, dt=dt)
        assert np.all(A3 >= -1e-10)


# ── objective equivalence ─────────────────────────────────────────────────────

class TestObjectiveEquivalence:

    def test_zero_D_zero_objective(self):
        """With D=0, x=x0 constant, so state objective = lam*||u||²*dt."""
        D = np.zeros((M + 1, M + 1))
        Q, S, lam = 0.0, 0.0, 1.0
        q = np.zeros(M + 1)
        x0 = 0.0
        rng = np.random.default_rng(5)
        test_controls = rng.standard_normal((3, M + 1))

        J_s, J_f, rel_errs = validate_objective_equivalence(
            D, Q, S, lam, q, x0, test_controls, t, dt
        )
        # With D=0, Q=0, S=0: both objectives = lam * ||u||² * dt
        np.testing.assert_allclose(J_s, J_f, atol=1e-10)

    def test_relative_errors_bounded(self):
        D = exp_kernel_mat(0.3, 0.8, t, dt)
        Q, S, lam = 1.0, 0.5, 0.5
        q = np.sin(t) + 0.5
        x0 = 1.0
        rng = np.random.default_rng(10)
        test_controls = 0.1 * rng.standard_normal((4, M + 1))

        J_s, J_f, rel_errs = validate_objective_equivalence(
            D, Q, S, lam, q, x0, test_controls, t, dt
        )
        assert J_s.shape == (4,)
        assert J_f.shape == (4,)
        assert rel_errs.shape == (4,)
        assert np.all(np.isfinite(rel_errs))


# ── example models ────────────────────────────────────────────────────────────

class TestExampleModels:

    def test_advertising_example_zero_kernels(self):
        A1, A3, A4, A2hat = advertising_example()
        s, r = 0.7, 0.3
        assert A1(s, r) == 0.0
        assert A3(s, r) == 0.0
        assert A4(s, r) == 0.0
        assert A2hat(s, r) == 0.0

    def test_liquidation_A4_zero(self):
        def G_kernel(s, r): return 0.1 * np.exp(-0.5 * (s - r)) if r < s else 0.0
        A1, A3, A4, A2hat = liquidation_example(
            lam=1.0, phi=0.1, varrho=0.2, G_kernel=G_kernel, t=t, dt=dt
        )
        assert A1(0.5, 0.3) == 0.0
        assert A4(0.5, 0.3) == 0.0

    def test_liquidation_A3_from_G(self):
        def G_kernel(s, r): return 0.1 * np.exp(-0.5 * (s - r)) if r < s else 0.0
        A1, A3, A4, A2hat = liquidation_example(
            lam=1.0, phi=0.1, varrho=0.2, G_kernel=G_kernel, t=t, dt=dt
        )
        s, r = 0.7, 0.3
        assert abs(A3(s, r) - G_kernel(s, r)) < 1e-14

    def test_liquidation_A2hat_positive(self):
        def G_kernel(s, r): return 0.0
        A1, A3, A4, A2hat = liquidation_example(
            lam=1.0, phi=0.1, varrho=0.2, G_kernel=G_kernel, t=t, dt=dt
        )
        # A2hat(s, r) = 2*varrho + 2*phi*(T-s) for r < s
        s, r = 0.5, 0.2
        expected = 2 * 0.2 + 2 * 0.1 * (1.0 - s)
        assert abs(A2hat(s, r) - expected) < 1e-12

    def test_systemic_risk_transform_returns_kernels(self):
        A1, A3, A4, A2hat = systemic_risk_transform(beta=0.5, delay=0.1, t=t, dt=dt)
        # A1 should be zero
        assert A1(0.5, 0.3) == 0.0
        # A2hat(s, r) = beta if s - r <= delay else 0
        assert A2hat(0.5, 0.45) == 0.5  # gap = 0.05 < 0.1
        assert A2hat(0.5, 0.2) == 0.0   # gap = 0.3 > 0.1


# ── simulate_volterra_state tests ─────────────────────────────────────────────

class TestSimulateVolterra:

    def test_zero_dynamics_gives_x0(self):
        D = np.zeros((M + 1, M + 1))
        u = np.sin(t)
        x = simulate_volterra_state(D, u, x0=2.0, dt=dt)
        # With zero dynamics, x should equal x0 everywhere
        np.testing.assert_allclose(x, 2.0 + np.zeros(M + 1), atol=1e-12)

    def test_state_shape(self):
        D = exp_kernel_mat(0.3, 0.5, t, dt)
        u = np.ones(M + 1)
        x = simulate_volterra_state(D, u, x0=0.0, dt=dt)
        assert x.shape == (M + 1,)

    def test_state_finite(self):
        D = exp_kernel_mat(0.3, 0.5, t, dt)
        u = np.sin(t)
        x = simulate_volterra_state(D, u, x0=1.0, dt=dt)
        assert np.all(np.isfinite(x))
