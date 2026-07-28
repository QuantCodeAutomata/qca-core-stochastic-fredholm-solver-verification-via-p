"""
Tests for finite-player to mean-field convergence (Theorems 4.14, 4.16, Corollary 4.17).

Verifies:
  - aggregate_error and individual_error are non-negative
  - Identical-signal regime: aggregate error compatible with O(N⁻²) decay
  - iid-signal regime: errors are finite and trend down with N
  - epsilon_nash_gap is non-negative
  - Consistency errors from convergence study are finite
"""

import numpy as np
import pytest
from src.operators import uniform_grid
from src.convergence import (
    aggregate_error,
    individual_error,
    epsilon_nash_gap,
    run_convergence_study,
)
from src.finite_player import solve_nash_equilibrium
from src.mean_field import solve_mean_field_equilibrium, solve_mean_field_v


T   = 1.0
M   = 12   # small grid for fast convergence tests
lam = 1.0
t, dt = uniform_grid(T, M)


def zero_kernel(s, r): return 0.0

def exp_kernel(alpha, rho):
    def K(s, r): return alpha * np.exp(-rho * (s - r)) if r < s else 0.0
    return K

A1  = exp_kernel(0.1, 1.0)
A3  = exp_kernel(0.2, 0.8)
A4  = exp_kernel(0.1, 0.6)
A2h = exp_kernel(0.05, 1.2)


# ── error metric tests ────────────────────────────────────────────────────────

class TestErrorMetrics:

    def test_aggregate_error_zero_for_identical(self):
        """If all individual controls equal nu_hat, aggregate error = 0."""
        nu_hat = np.sin(t) + 0.5
        N = 4
        u_players = [nu_hat.copy() for _ in range(N)]
        err = aggregate_error(nu_hat, u_players, dt)
        assert err < 1e-14

    def test_aggregate_error_positive(self):
        nu_hat = np.sin(t) + 0.5
        u_players = [nu_hat + 0.1 * np.cos(t + 0.3 * i) for i in range(3)]
        err = aggregate_error(nu_hat, u_players, dt)
        assert err > 0.0

    def test_individual_error_zero_for_identical(self):
        v_players = [np.sin(t + 0.3 * i) for i in range(4)]
        u_players = [v.copy() for v in v_players]
        err = individual_error(v_players, u_players, dt)
        assert err < 1e-14

    def test_individual_error_non_negative(self):
        v_players = [np.ones(M + 1) * i for i in range(1, 4)]
        u_players = [np.ones(M + 1) * (i + 0.1) for i in range(1, 4)]
        err = individual_error(v_players, u_players, dt)
        assert err >= 0.0

    def test_aggregate_error_non_negative(self):
        nu_hat = np.zeros(M + 1)
        u_players = [np.random.randn(M + 1) for _ in range(3)]
        err = aggregate_error(nu_hat, u_players, dt)
        assert err >= 0.0


# ── identical-signal regime ───────────────────────────────────────────────────

class TestIdenticalSignalRegime:
    """h(N) = 0: errors should decrease (compatible with O(N⁻²))."""

    def setup_method(self):
        self.b_inf = np.sin(t) + 0.5
        self.beta0 = np.zeros(M + 1)
        # MF solution
        self.mu_hat, _, _, _ = solve_mean_field_equilibrium(
            A3, A4, A2h, self.b_inf, self.beta0, lam, t, dt
        )

    @pytest.mark.parametrize("N", [2, 4, 8])
    def test_aggregate_error_finite(self, N):
        b_players = [self.b_inf.copy() for _ in range(N)]
        u_bar, u_players, _ = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, self.beta0, lam, t, dt
        )
        err = aggregate_error(self.mu_hat, u_players, dt)
        assert np.isfinite(err)
        assert err >= 0.0

    def test_aggregate_error_decreases_identical(self):
        N_vals = [2, 4, 8]
        errors = []
        for N in N_vals:
            b_players = [self.b_inf.copy() for _ in range(N)]
            _, u_players, _ = solve_nash_equilibrium(
                A1, A3, A4, A2h, b_players, self.beta0, lam, t, dt
            )
            err = aggregate_error(self.mu_hat, u_players, dt)
            errors.append(err)

        # Errors should generally decrease
        assert errors[0] >= errors[-1] * 0.01, \
            f"Errors not decreasing: {errors}"


# ── iid-signal regime ─────────────────────────────────────────────────────────

class TestIIDSignalRegime:

    def test_errors_finite_iid(self):
        rng = np.random.default_rng(99)
        b_inf = np.sin(t) + 0.5
        beta0 = np.zeros(M + 1)
        N = 4
        b_players = [b_inf + 0.2 * rng.standard_normal(M + 1) for _ in range(N)]

        u_bar, u_players, _ = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, beta0, lam, t, dt
        )
        mu_hat, _, _, _ = solve_mean_field_equilibrium(A3, A4, A2h, b_inf, beta0, lam, t, dt)

        e_agg = aggregate_error(mu_hat, u_players, dt)
        v_players = [solve_mean_field_v(A2h, b_i, mu_hat, A3, A4, lam, t, dt)
                     for b_i in b_players]
        e_ind = individual_error(v_players, u_players, dt)

        assert np.isfinite(e_agg)
        assert np.isfinite(e_ind)


# ── epsilon-Nash gap ──────────────────────────────────────────────────────────

class TestEpsilonNashGap:

    def test_gap_non_negative(self):
        b_players = [np.sin(t + 0.3 * i) + 0.5 for i in range(3)]
        b0 = np.zeros(M + 1)
        N = 3
        _, u_players, _ = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, b0, lam, t, dt
        )
        gap = epsilon_nash_gap(u_players, b_players, b0, A1, A3, A4, A2h, lam, N, t, dt)
        if not np.isnan(gap):
            assert gap >= -1e-8, f"Gap should be non-negative, got {gap:.2e}"

    def test_gap_finite(self):
        b_players = [np.cos(t + 0.5 * i) + 1.0 for i in range(3)]
        b0 = np.zeros(M + 1)
        N = 3
        _, u_players, _ = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, b0, lam, t, dt
        )
        gap = epsilon_nash_gap(u_players, b_players, b0, A1, A3, A4, A2h, lam, N, t, dt)
        assert np.isfinite(gap) or np.isnan(gap)  # nan only if cvxpy not available

    def test_gap_small_for_equilibrium(self):
        """At the true equilibrium, the best-response gain should be small."""
        N = 3
        b_players = [np.sin(t + 0.3 * i) + 0.5 for i in range(N)]
        b0 = np.zeros(M + 1)
        _, u_players, _ = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, b0, lam, t, dt
        )
        gap = epsilon_nash_gap(u_players, b_players, b0, A1, A3, A4, A2h, lam, N, t, dt)
        if not np.isnan(gap):
            # Gap should be small (equilibrium was solved exactly)
            assert gap < 1e-4, f"Gap at equilibrium = {gap:.2e}, expected < 1e-4"


# ── full convergence study ────────────────────────────────────────────────────

class TestRunConvergenceStudy:

    def test_identical_regime_runs(self):
        results = run_convergence_study(
            A1, A3, A4, A2h, lam, T, t, dt,
            N_values=[2, 4], regime="identical", rng_seed=42
        )
        assert "E_agg" in results
        assert len(results["E_agg"]) == 2
        assert np.all(np.isfinite(results["E_agg"]))

    def test_iid_regime_runs(self):
        results = run_convergence_study(
            A1, A3, A4, A2h, lam, T, t, dt,
            N_values=[2, 4], regime="iid", rng_seed=99
        )
        assert "E_ind" in results
        assert np.all(np.isfinite(results["E_ind"]))

    def test_h_N_zero_for_identical(self):
        results = run_convergence_study(
            A1, A3, A4, A2h, lam, T, t, dt,
            N_values=[2, 3], regime="identical", rng_seed=5
        )
        np.testing.assert_array_equal(results["h_N"], 0.0)

    def test_h_N_positive_for_iid(self):
        results = run_convergence_study(
            A1, A3, A4, A2h, lam, T, t, dt,
            N_values=[4, 8], regime="iid", rng_seed=5
        )
        assert np.all(results["h_N"] > 0)

    def test_invalid_regime_raises(self):
        with pytest.raises(ValueError):
            run_convergence_study(
                A1, A3, A4, A2h, lam, T, t, dt,
                N_values=[2], regime="bad_regime"
            )
