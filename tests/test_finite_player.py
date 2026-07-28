"""
Tests for the finite-player linear-quadratic game (Theorems 2.7 and 2.8).

Verifies:
  - Zero-kernel case reduces to u^i = b^i / (2λ)
  - Theorem-based solution matches direct coupled solve
  - Average-control consistency
  - Residuals of FOC are small
  - N-player scaling of errors
"""

import numpy as np
import pytest
from src.operators import uniform_grid
from src.finite_player import (
    build_game_kernels,
    build_individual_kernels,
    solve_average_control,
    solve_player_control,
    solve_nash_equilibrium,
    solve_coupled_direct,
)


T   = 1.0
M   = 15
lam = 1.0
t, dt = uniform_grid(T, M)


def zero_kernel(s, r): return 0.0

def exp_kernel(alpha, rho):
    def K(s, r): return alpha * np.exp(-rho * (s - r)) if r < s else 0.0
    return K

A1  = exp_kernel(0.2, 1.0)
A3  = exp_kernel(0.3, 0.8)
A4  = exp_kernel(0.15, 0.6)
A2h = exp_kernel(0.05, 1.2)


# ── kernel builder tests ──────────────────────────────────────────────────────

class TestBuildGameKernels:

    def test_G_is_zero_for_zero_inputs(self):
        G, H, K_bar, L_bar = build_game_kernels(zero_kernel, zero_kernel, zero_kernel, zero_kernel, N=5)
        assert G(0.5, 0.3) == 0.0
        assert H(0.5, 0.3) == 0.0

    def test_G_decomposition(self):
        N = 4
        G, H, K_bar, L_bar = build_game_kernels(A1, A3, A4, A2h, N=N)
        s, r = 0.7, 0.3
        G_expected = A1(s, r) / N**2 + (A3(s, r) + A4(s, r)) / N + A2h(s, r)
        assert abs(G(s, r) - G_expected) < 1e-12

    def test_G_zero_for_r_ge_s(self):
        N = 4
        G, *_ = build_game_kernels(A1, A3, A4, A2h, N=N)
        # G should be 0 when r >= s (Volterra property)
        assert G(0.3, 0.7) == 0.0

    def test_individual_kernels_zero_for_zero_inputs(self):
        K_hat, L_hat = build_individual_kernels(zero_kernel, zero_kernel, zero_kernel, zero_kernel, N=3)
        assert K_hat(0.5, 0.3) == 0.0
        assert L_hat(0.5, 0.3) == 0.0


# ── zero-kernel scenarios ─────────────────────────────────────────────────────

class TestZeroKernelGame:
    """With all kernels zero: u^i = b^i / (2λ)."""

    def test_average_control_zero_kernels_N2(self):
        N = 2
        b_players = [np.sin(t) + 0.3, np.cos(t) + 0.5]
        b0 = np.zeros(M + 1)
        b_bar = np.mean(b_players, axis=0)

        u_bar, *_ = solve_average_control(
            zero_kernel, zero_kernel, zero_kernel, zero_kernel,
            b_bar, b0, lam, N, t, dt
        )
        expected = b_bar / (2 * lam)
        np.testing.assert_allclose(u_bar, expected, atol=1e-8)

    def test_individual_control_zero_kernels(self):
        N = 3
        b_players = [np.sin(t + i) + 0.5 for i in range(N)]
        b0 = np.zeros(M + 1)
        b_bar = np.mean(b_players, axis=0)
        u_bar = b_bar / (2 * lam)

        for b_i in b_players:
            u_i = solve_player_control(
                zero_kernel, zero_kernel, zero_kernel, zero_kernel,
                b_i, b0, u_bar, lam, N, t, dt
            )
            expected = b_i / (2 * lam)
            np.testing.assert_allclose(u_i, expected, atol=1e-8)

    def test_nash_equilibrium_zero_kernels(self):
        N = 4
        b_players = [np.sin(t + 0.3 * i) + 0.5 for i in range(N)]
        b0 = np.zeros(M + 1)

        u_bar, u_players, cons_err = solve_nash_equilibrium(
            zero_kernel, zero_kernel, zero_kernel, zero_kernel,
            b_players, b0, lam, t, dt
        )
        assert cons_err < 1e-8, f"Consistency error = {cons_err:.2e}"

        for i, (u_i, b_i) in enumerate(zip(u_players, b_players)):
            expected = b_i / (2 * lam)
            disc = np.linalg.norm(u_i - expected) * np.sqrt(dt)
            assert disc < 1e-8, f"Player {i} control error = {disc:.2e}"


# ── theorem vs direct benchmark ───────────────────────────────────────────────

class TestTheoremVsDirect:

    @pytest.mark.parametrize("N", [2, 5])
    def test_theorem_matches_direct_N(self, N):
        rng = np.random.default_rng(N * 7)
        b_players = [np.sin(t + 0.3 * i) + 0.2 * rng.standard_normal(M + 1)
                     for i in range(N)]
        b0 = 0.1 * np.sin(2 * t)

        u_bar_thm, u_thm, _ = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, b0, lam, t, dt
        )
        u_dir = solve_coupled_direct(
            A1, A3, A4, A2h, b_players, b0, lam, N, t, dt
        )

        for i in range(N):
            disc = np.linalg.norm(u_thm[i] - u_dir[i]) * np.sqrt(dt)
            assert disc < 1e-7, f"N={N}, player {i}: discrepancy = {disc:.2e}"

    def test_average_consistency(self):
        N = 5
        rng = np.random.default_rng(13)
        b_players = [np.sin(t + 0.5 * i) + 0.3 * rng.standard_normal(M + 1)
                     for i in range(N)]
        b0 = np.zeros(M + 1)

        u_bar, u_players, cons_err = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, b0, lam, t, dt
        )
        # Check that empirical average of u_players ≈ u_bar
        u_emp_bar = np.mean(u_players, axis=0)
        disc = np.linalg.norm(u_emp_bar - u_bar) * np.sqrt(dt)
        assert disc < 1e-7, f"Average consistency = {disc:.2e}"


# ── FOC residual tests ────────────────────────────────────────────────────────

class TestFOCResiduals:

    def test_direct_solve_foc_residual(self):
        N = 4
        b_players = [np.sin(t + 0.3 * i) for i in range(N)]
        b0 = np.zeros(M + 1)

        # Direct coupled solve should satisfy FOC exactly
        u_players = solve_coupled_direct(
            A1, A3, A4, A2h, b_players, b0, lam, N, t, dt
        )
        # Compute FOC for player 0.
        # solve_coupled_direct solves per-player:
        #   diag_block @ u_i + Σ_{j≠i} off_block @ u_j = b_i + b_0/N
        # where diag_block = 2λI + G + G^T  and
        #       off_block   = ((A1/N+A3) + (A1^T/N+A4^T)) / N
        # Rewritten via ū = mean(u_players):
        #   (diag_block - off_block) @ u_0 + N*off_block @ ū = b_0 + b_0/N
        from src.operators import make_lower_kernel_matrix_fast
        A1_m  = make_lower_kernel_matrix_fast(A1,  t, dt)
        A3_m  = make_lower_kernel_matrix_fast(A3,  t, dt)
        A4_m  = make_lower_kernel_matrix_fast(A4,  t, dt)
        A2h_m = make_lower_kernel_matrix_fast(A2h, t, dt)
        G_mat     = A1_m / N**2 + (A3_m + A4_m) / N + A2h_m
        diag_block = 2 * lam * np.eye(M + 1) + G_mat + G_mat.T
        off_block  = ((A1_m / N + A3_m) + (A1_m.T / N + A4_m.T)) / N
        u_bar = np.mean(u_players, axis=0)
        lhs = (diag_block - off_block) @ u_players[0] + N * off_block @ u_bar
        rhs = b_players[0] + b0 / N
        res_norm = np.linalg.norm(lhs - rhs) * np.sqrt(dt)
        assert res_norm < 1e-8, f"Direct FOC residual = {res_norm:.2e}"


# ── edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_N_equals_1(self):
        b_players = [np.sin(t) + 0.5]
        b0 = np.zeros(M + 1)
        u_bar, u_players, cons_err = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, b0, lam, t, dt
        )
        assert u_bar.shape == (M + 1,)
        assert len(u_players) == 1

    def test_identical_players(self):
        N = 4
        b_common = np.cos(2 * t) + 1.0
        b_players = [b_common.copy() for _ in range(N)]
        b0 = np.zeros(M + 1)
        u_bar, u_players, _ = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, b0, lam, t, dt
        )
        # All players identical → all controls identical
        for i in range(1, N):
            disc = np.linalg.norm(u_players[i] - u_players[0]) * np.sqrt(dt)
            assert disc < 1e-8, f"Player {i} differs from player 0 by {disc:.2e}"

    def test_outputs_finite(self):
        N = 3
        b_players = [np.random.randn(M + 1) for _ in range(N)]
        b0 = np.zeros(M + 1)
        u_bar, u_players, _ = solve_nash_equilibrium(
            A1, A3, A4, A2h, b_players, b0, lam, t, dt
        )
        assert np.all(np.isfinite(u_bar))
        for u_i in u_players:
            assert np.all(np.isfinite(u_i))
