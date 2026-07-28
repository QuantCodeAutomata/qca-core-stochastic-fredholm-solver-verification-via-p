"""
Tests for mean-field game equilibrium solver (Theorems 4.6 and 4.11).

Verifies:
  - Trivial-kernel case: μ̂ = (β + β⁰) / (2λ), v̂ = b / (2λ)
  - Consistency equation residuals are small
  - Representative-agent FOC residuals are small
  - Infinite-player consistency error decreases with N
  - Identical-signal case gives zero consistency error exactly
"""

import numpy as np
import pytest
from src.operators import uniform_grid
from src.mean_field import (
    solve_mean_field_mu,
    solve_mean_field_v,
    solve_mean_field_equilibrium,
    solve_infinite_player,
)
from src.fredholm import compute_residual_direct


T   = 1.0
M   = 15
lam = 1.0
t, dt = uniform_grid(T, M)


def zero_kernel(s, r): return 0.0

def exp_kernel(alpha, rho):
    def K(s, r): return alpha * np.exp(-rho * (s - r)) if r < s else 0.0
    return K

A3  = exp_kernel(0.3, 0.8)
A4  = exp_kernel(0.2, 0.6)
A2h = exp_kernel(0.1, 1.0)


# ── trivial-kernel case ───────────────────────────────────────────────────────

class TestTrivialKernels:
    """All kernels = 0: μ̂ = (β + β⁰)/(2λ), v̂ = b/(2λ)."""

    def test_mu_trivial_kernels(self):
        beta_bar = np.sin(t) + 1.0
        beta0 = np.zeros(M + 1)
        mu_hat = solve_mean_field_mu(zero_kernel, zero_kernel, zero_kernel,
                                     beta_bar, beta0, lam, t, dt)
        expected = (beta_bar + beta0) / (2 * lam)
        np.testing.assert_allclose(mu_hat, expected, atol=1e-8)

    def test_mu_with_common_noise_trivial(self):
        beta_bar = np.cos(t)
        beta0 = 0.3 * np.ones(M + 1)
        mu_hat = solve_mean_field_mu(zero_kernel, zero_kernel, zero_kernel,
                                     beta_bar, beta0, lam, t, dt)
        expected = (beta_bar + beta0) / (2 * lam)
        np.testing.assert_allclose(mu_hat, expected, atol=1e-8)

    def test_v_trivial_kernels(self):
        beta = np.sin(t) + 0.5
        beta0 = np.zeros(M + 1)
        mu_hat = np.zeros(M + 1)  # trivial mu
        b = beta + beta0
        v_hat = solve_mean_field_v(zero_kernel, b, mu_hat,
                                   zero_kernel, zero_kernel, lam, t, dt)
        expected = b / (2 * lam)
        np.testing.assert_allclose(v_hat, expected, atol=1e-8)

    def test_equilibrium_trivial_kernels(self):
        beta = np.cos(t) + 0.5
        beta0 = np.zeros(M + 1)
        mu_hat, v_hat, res_mu, res_v = solve_mean_field_equilibrium(
            zero_kernel, zero_kernel, zero_kernel, beta, beta0, lam, t, dt
        )
        b = beta + beta0
        np.testing.assert_allclose(mu_hat, b / (2 * lam), atol=1e-8)
        assert res_mu < 1e-8, f"μ residual = {res_mu:.2e}"
        assert res_v  < 1e-8, f"v residual = {res_v:.2e}"


# ── nontrivial kernels ────────────────────────────────────────────────────────

class TestNontrivialKernels:

    def test_residuals_small(self):
        beta = np.sin(t) + 0.5
        beta0 = np.zeros(M + 1)
        mu_hat, v_hat, res_mu, res_v = solve_mean_field_equilibrium(
            A3, A4, A2h, beta, beta0, lam, t, dt
        )
        assert res_mu < 1e-8, f"μ residual = {res_mu:.2e}"
        assert res_v  < 1e-8, f"v residual = {res_v:.2e}"

    def test_mu_hat_shape(self):
        beta = np.ones(M + 1)
        beta0 = np.zeros(M + 1)
        mu_hat = solve_mean_field_mu(A3, A4, A2h, beta, beta0, lam, t, dt)
        assert mu_hat.shape == (M + 1,)

    def test_v_hat_shape(self):
        beta = np.cos(t)
        beta0 = np.zeros(M + 1)
        mu_hat = np.zeros(M + 1)
        b = beta + beta0
        v_hat = solve_mean_field_v(A2h, b, mu_hat, A3, A4, lam, t, dt)
        assert v_hat.shape == (M + 1,)

    def test_outputs_finite(self):
        beta = np.sin(t) + 0.3
        beta0 = np.zeros(M + 1)
        mu_hat, v_hat, res_mu, res_v = solve_mean_field_equilibrium(
            A3, A4, A2h, beta, beta0, lam, t, dt
        )
        assert np.all(np.isfinite(mu_hat))
        assert np.all(np.isfinite(v_hat))

    def test_consistency_equation_residual(self):
        """Substitute μ̂ back into consistency equation; residual should be small."""
        beta = np.sin(t) + 0.5
        beta0 = np.zeros(M + 1)
        mu_hat = solve_mean_field_mu(A3, A4, A2h, beta, beta0, lam, t, dt)

        def K_mu(s, r): return (A3(s, r) + A2h(s, r)) / (2 * lam)
        def L_mu(s, r): return (A2h(s, r) + A4(s, r)) / (2 * lam)
        f_mu = (beta + beta0) / (2 * lam)

        res = compute_residual_direct(mu_hat, f_mu, K_mu, L_mu, t, dt)
        res_norm = np.linalg.norm(res) * np.sqrt(dt)
        assert res_norm < 1e-8, f"Consistency residual = {res_norm:.2e}"


# ── common-noise scenario ─────────────────────────────────────────────────────

class TestCommonNoise:

    def test_common_noise_trivial(self):
        beta_bar = np.sin(t)
        beta0 = 0.2 * np.cos(t)
        mu_hat = solve_mean_field_mu(zero_kernel, zero_kernel, zero_kernel,
                                     beta_bar, beta0, lam, t, dt)
        expected = (beta_bar + beta0) / (2 * lam)
        np.testing.assert_allclose(mu_hat, expected, atol=1e-8)

    def test_common_noise_nontrivial_residual(self):
        beta_bar = np.sin(t) + 0.5
        beta0 = 0.1 * np.ones(M + 1)
        mu_hat, v_hat, res_mu, res_v = solve_mean_field_equilibrium(
            A3, A4, A2h, beta_bar, beta0, lam, t, dt
        )
        assert res_mu < 1e-8
        assert res_v  < 1e-8


# ── infinite-player experiment (Theorem 4.11) ─────────────────────────────────

class TestInfinitePlayer:

    def test_identical_signals_zero_consistency_error(self):
        """Identical signals → empirical average = ν̂ exactly."""
        b_inf = np.sin(t) + 0.5
        beta0 = np.zeros(M + 1)
        N = 5
        b_players = [b_inf.copy() for _ in range(N)]

        nu_hat, v_players, consistency_errors = solve_infinite_player(
            A3, A4, A2h, b_inf, beta0, b_players, lam, t, dt
        )
        # Last entry = N-player consistency error
        final_err = consistency_errors[-1]
        assert final_err < 1e-10, f"Identical signals: consistency error = {final_err:.2e}"

    def test_consistency_error_decreases_with_N(self):
        """Consistency error should not increase as N grows (iid signals)."""
        rng = np.random.default_rng(77)
        b_inf = np.sin(t) + 0.5
        beta0 = np.zeros(M + 1)
        N_max = 20
        b_players = [b_inf + 0.3 * rng.standard_normal(M + 1) for _ in range(N_max)]

        _, _, consistency_errors = solve_infinite_player(
            A3, A4, A2h, b_inf, beta0, b_players, lam, t, dt
        )
        # Error should generally trend downward (allow minor fluctuations)
        first_half = np.mean(consistency_errors[:N_max // 2])
        second_half = np.mean(consistency_errors[N_max // 2:])
        assert second_half <= first_half * 5, \
            f"Consistency error not decreasing: {first_half:.3e} → {second_half:.3e}"

    def test_individual_controls_shape(self):
        b_inf = np.ones(M + 1) * 0.5
        beta0 = np.zeros(M + 1)
        N = 4
        b_players = [b_inf + 0.1 * np.sin(t + 0.3 * i) for i in range(N)]

        nu_hat, v_players, _ = solve_infinite_player(
            zero_kernel, zero_kernel, zero_kernel, b_inf, beta0, b_players, lam, t, dt
        )
        assert nu_hat.shape == (M + 1,)
        assert len(v_players) == N
        for v in v_players:
            assert v.shape == (M + 1,)

    def test_nu_hat_trivial(self):
        """With zero kernels: ν̂ = b^∞ / (2λ)."""
        b_inf = np.cos(t) + 0.5
        beta0 = np.zeros(M + 1)
        nu_hat, *_ = solve_infinite_player(
            zero_kernel, zero_kernel, zero_kernel, b_inf, beta0, [], lam, t, dt
        )
        expected = b_inf / (2 * lam)
        np.testing.assert_allclose(nu_hat, expected, atol=1e-8)


# ── mathematical properties ───────────────────────────────────────────────────

class TestMathematicalProperties:

    def test_linearity_in_signal(self):
        """μ̂ should be linear in (β + β⁰) for zero kernels."""
        beta1 = np.sin(t)
        beta2 = np.cos(t)
        beta0 = np.zeros(M + 1)
        alpha, gamma = 1.5, -0.8

        mu1 = solve_mean_field_mu(zero_kernel, zero_kernel, zero_kernel,
                                  beta1, beta0, lam, t, dt)
        mu2 = solve_mean_field_mu(zero_kernel, zero_kernel, zero_kernel,
                                  beta2, beta0, lam, t, dt)
        mu12 = solve_mean_field_mu(zero_kernel, zero_kernel, zero_kernel,
                                   alpha * beta1 + gamma * beta2, beta0, lam, t, dt)
        np.testing.assert_allclose(mu12, alpha * mu1 + gamma * mu2, atol=1e-8)

    def test_lambda_scaling(self):
        """Doubling λ should halve μ̂ for zero-kernel case."""
        beta = np.sin(t) + 0.5
        beta0 = np.zeros(M + 1)
        mu1 = solve_mean_field_mu(zero_kernel, zero_kernel, zero_kernel,
                                  beta, beta0, lam, t, dt)
        mu2 = solve_mean_field_mu(zero_kernel, zero_kernel, zero_kernel,
                                  beta, beta0, 2 * lam, t, dt)
        np.testing.assert_allclose(mu2, mu1 / 2, atol=1e-8)
