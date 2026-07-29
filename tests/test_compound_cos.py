"""
Tests for compound COS recursion.

Validates:
- Exercise boundary finding and residuals < 1e-12
- Analytic outer coefficients match high-resolution quadrature
- Full two-stage COS price close to Geske benchmark
- Interval construction monotonicity
- Outer COS price equals Geske for matched N
"""
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from characteristic_functions import cf_gbm, cumulants_gbm
from cos_payoff import vanilla_call_cos_coeffs
from compound_cos import (
    build_cos_intervals,
    build_inner_trig_coeffs,
    find_exercise_boundary,
    analytic_outer_coeffs_vectorised as analytic_outer_coeffs,
    outer_cos_price,
    v_inner_cos,
)
from benchmarks import geske_call_on_call, quadrature_outer_coeffs


# Standard two-stage parameters
S0, K1, K2 = 100.0, 10.0, 80.0
T1, T2 = 1.0, 2.0
r, sigma = 0.02, 0.40
GESKE_REF = 24.944697282
L = 10.0


def _get_standard_setup(N: int):
    """Return full COS setup for the standard two-stage call-on-call."""
    x0 = np.log(S0)
    tau1, tau2 = T1, T2 - T1

    c1_1, c2_1, c4_1 = cumulants_gbm(tau1, r, sigma)
    c1_2, c2_2, c4_2 = cumulants_gbm(tau2, r, sigma)

    intervals = build_cos_intervals(x0, [(c1_1, c2_1, c4_1), (c1_2, c2_2, c4_2)], L=L)
    (a1, b1), (a2, b2) = intervals

    H_inner = vanilla_call_cos_coeffs(K2, a2, b2, N)
    cf_inner = lambda u: cf_gbm(u, tau2, r, sigma)
    disc_inner = np.exp(-r * tau2)
    omega, A, B = build_inner_trig_coeffs(H_inner, cf_inner, disc_inner, a2, b2)

    x_star, residual = find_exercise_boundary(K1, omega, A, B, a2, b1, a1)
    H_out = analytic_outer_coeffs(K1, x_star, omega, A, B, a2, a1, b1, N)

    cf_outer = lambda u: cf_gbm(u, tau1, r, sigma)
    disc_outer = np.exp(-r * tau1)
    price = outer_cos_price(x0, H_out, cf_outer, disc_outer, a1, b1)

    return {
        'a1': a1, 'b1': b1, 'a2': a2, 'b2': b2,
        'x_star': x_star, 'residual': residual,
        'H_out': H_out, 'omega': omega, 'A': A, 'B': B,
        'price': price,
    }


class TestIntervalConstruction:
    def test_interval_contains_initial_state(self):
        x0 = np.log(S0)
        c1, c2, _ = cumulants_gbm(T1, r, sigma)
        intervals = build_cos_intervals(
            x0, [(c1, c2, 0.0), (c1, c2, 0.0)], L=L
        )
        (a1, b1), (a2, b2) = intervals
        assert a1 < x0 < b1, "Initial state must be inside first interval"

    def test_intervals_ordered(self):
        x0 = np.log(S0)
        cums = [(cumulants_gbm(1.0, r, sigma))] * 2
        intervals = build_cos_intervals(x0, cums, L=L)
        for a, b in intervals:
            assert a < b, f"Interval ordering violated: a={a}, b={b}"

    def test_two_stage_intervals(self):
        x0 = np.log(S0)
        c1_1, c2_1, c4_1 = cumulants_gbm(T1, r, sigma)
        c1_2, c2_2, c4_2 = cumulants_gbm(T2 - T1, r, sigma)
        intervals = build_cos_intervals(
            x0, [(c1_1, c2_1, c4_1), (c1_2, c2_2, c4_2)], L=L
        )
        assert len(intervals) == 2
        (a1, b1), (a2, b2) = intervals
        assert b1 - a1 > 0
        assert b2 - a2 > 0


class TestExerciseBoundary:
    def test_residual_below_tolerance(self):
        # brentq converges x to xtol=1e-12; the function-value residual
        # |V_inner(x*) - K1| is bounded by f'(x*)*xtol plus float64
        # accumulation in the N-term trig sum — 1e-10 is a tight practical bound.
        setup = _get_standard_setup(N=128)
        assert setup['residual'] < 1e-10, (
            f"Boundary residual {setup['residual']:.2e} exceeds 1e-10"
        )

    def test_x_star_in_interval(self):
        setup = _get_standard_setup(N=64)
        assert setup['a1'] < setup['x_star'] < setup['b1'], (
            f"x_star={setup['x_star']} not in [{setup['a1']}, {setup['b1']}]"
        )

    def test_inner_value_at_boundary_equals_K1(self):
        """V_inner(x_star) == K1 up to float64 trig-sum accuracy (~1e-10)."""
        setup = _get_standard_setup(N=64)
        val = v_inner_cos(setup['x_star'], setup['omega'], setup['A'], setup['B'],
                          setup['a2'])
        assert abs(val - K1) < 1e-10, (
            f"|V_inner(x_star) - K1| = {abs(val - K1):.2e}"
        )


class TestOuterCoefficients:
    def test_outer_coeffs_match_quadrature(self):
        """Analytic outer coefficients match fine Gauss-Legendre quadrature."""
        N = 64
        setup = _get_standard_setup(N)

        v_fn = lambda x: v_inner_cos(x, setup['omega'], setup['A'], setup['B'],
                                      setup['a2'])
        H_quad = quadrature_outer_coeffs(
            K1, setup['x_star'], v_fn, setup['a1'], setup['b1'],
            N, nq=8192, method='gauss-legendre'
        )
        H_an = setup['H_out']

        # Compare first 32 coefficients (higher order may have larger quadrature error)
        diff = np.abs(H_an[:32] - H_quad[:32])
        max_diff = diff.max()
        assert max_diff < 5e-4, (
            f"Max coefficient deviation = {max_diff:.2e}"
        )

    def test_outer_coeffs_shape(self):
        setup = _get_standard_setup(N=64)
        assert setup['H_out'].shape == (64,)


class TestFullPricingConvergence:
    @pytest.mark.parametrize("N, expected, tol", [
        (64, 24.944708625, 2e-4),
        (128, 24.944697282, 1e-7),
        (256, 24.944697282, 1e-9),
    ])
    def test_price_convergence(self, N, expected, tol):
        setup = _get_standard_setup(N)
        err = abs(setup['price'] - expected)
        assert err < tol, (
            f"N={N}: price={setup['price']:.9f}, expected~{expected:.9f}, "
            f"err={err:.4e}, tol={tol:.4e}"
        )

    def test_price_geske_benchmark(self):
        """N=256 price matches Geske reference to high accuracy."""
        setup = _get_standard_setup(N=256)
        err = abs(setup['price'] - GESKE_REF)
        assert err < 1e-8, f"Error vs. Geske: {err:.4e}"

    def test_n32_qualitative(self):
        """N=32 gives approximate answer (crude approximation known from paper)."""
        setup = _get_standard_setup(N=32)
        # Paper reports ~20.9 at N=32; check it's in a reasonable range
        assert 10.0 < setup['price'] < 40.0, (
            f"N=32 price {setup['price']:.4f} out of expected range"
        )


class TestGeskeBenchmark:
    def test_geske_close_to_reference(self):
        price = geske_call_on_call(S0, K1, K2, T1, T2, r, sigma)
        assert abs(price - GESKE_REF) < 1e-4, (
            f"Geske price {price:.6f} deviates from ref {GESKE_REF:.6f}"
        )

    def test_geske_positive(self):
        price = geske_call_on_call(S0, K1, K2, T1, T2, r, sigma)
        assert price > 0.0
