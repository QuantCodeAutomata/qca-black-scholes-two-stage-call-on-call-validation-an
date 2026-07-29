"""
Tests for analytic COS vanilla call payoff coefficients.

Validates:
- Shape and non-negativity of coefficients
- COS price matches Black-Scholes for large N
- Deep OTM returns zero coefficients
- Analytic matches numerical quadrature on test cases
"""
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from cos_payoff import vanilla_call_cos_coeffs
from characteristic_functions import cf_gbm, cumulants_gbm


def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes European call price."""
    from scipy.stats import norm
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


class TestVanillaCallCOSCoeffs:
    def test_output_shape(self):
        V = vanilla_call_cos_coeffs(K=100.0, a=3.5, b=5.5, N=64)
        assert V.shape == (64,), f"Expected shape (64,), got {V.shape}"

    def test_zeroth_coeff_nonneg_and_finite(self):
        """V_0 (k=0) is the scaled expected payoff, always >= 0.
        Higher-k coefficients oscillate and can be negative — only finiteness is checked."""
        V = vanilla_call_cos_coeffs(K=80.0, a=2.0, b=6.0, N=32)
        assert V[0] >= 0, f"V[0] must be non-negative, got {V[0]}"
        assert np.all(np.isfinite(V)), "All coefficients must be finite"

    def test_atm_call_cos_matches_bs(self):
        """COS vanilla call price matches BS for ATM option, large N."""
        S0, K, r, sigma, T = 100.0, 100.0, 0.02, 0.40, 1.0
        N = 256

        c1, c2, _ = cumulants_gbm(T, r, sigma)
        d = 10.0 * np.sqrt(c2)
        a = np.log(S0) + c1 - d
        b = np.log(S0) + c1 + d

        V = vanilla_call_cos_coeffs(K, a, b, N)

        k = np.arange(N, dtype=float)
        nu = k * np.pi / (b - a)
        phi = cf_gbm(nu, T, r, sigma)
        x0 = np.log(S0)
        summand = np.real(phi * np.exp(1j * nu * (x0 - a))) * V
        summand[0] *= 0.5
        cos_price = np.exp(-r * T) * np.sum(summand)

        bs_price = bs_call_price(S0, K, T, r, sigma)
        assert abs(cos_price - bs_price) < 5e-5, (
            f"COS price {cos_price:.6f} != BS price {bs_price:.6f}"
        )

    def test_itm_call_cos_matches_bs(self):
        """COS price matches BS for ITM option."""
        S0, K, r, sigma, T = 100.0, 80.0, 0.02, 0.40, 1.0
        N = 256

        c1, c2, _ = cumulants_gbm(T, r, sigma)
        d = 10.0 * np.sqrt(c2)
        a = np.log(S0) + c1 - d
        b = np.log(S0) + c1 + d

        V = vanilla_call_cos_coeffs(K, a, b, N)
        k = np.arange(N, dtype=float)
        nu = k * np.pi / (b - a)
        phi = cf_gbm(nu, T, r, sigma)
        summand = np.real(phi * np.exp(1j * nu * (np.log(S0) - a))) * V
        summand[0] *= 0.5
        cos_price = np.exp(-r * T) * np.sum(summand)

        bs_price = bs_call_price(S0, K, T, r, sigma)
        assert abs(cos_price - bs_price) < 5e-5

    def test_deep_otm_all_zeros(self):
        """Deep OTM call (K >> b) returns all zero coefficients."""
        V = vanilla_call_cos_coeffs(K=1e9, a=3.0, b=6.0, N=16)
        assert np.allclose(V, 0.0, atol=1e-15)

    def test_analytic_matches_quadrature(self):
        """Analytic V_k matches scipy quad on first few terms."""
        from scipy.integrate import quad

        K, a, b, N = 80.0, 2.0, 6.0, 8
        V_analytic = vanilla_call_cos_coeffs(K, a, b, N)

        for k_idx in range(min(5, N)):
            omega_k = k_idx * np.pi / (b - a)

            def integrand(y: float) -> float:
                payoff = max(np.exp(y) - K, 0.0)
                return payoff * np.cos(omega_k * (y - a))

            lo = max(np.log(K), a)
            val, _ = quad(integrand, lo, b, limit=500, epsabs=1e-12)
            V_quad = 2.0 / (b - a) * val

            assert abs(V_analytic[k_idx] - V_quad) < 1e-8, (
                f"k={k_idx}: analytic={V_analytic[k_idx]:.10f}, "
                f"quad={V_quad:.10f}, diff={abs(V_analytic[k_idx]-V_quad):.2e}"
            )

    def test_assertion_a_lt_b(self):
        with pytest.raises(AssertionError):
            vanilla_call_cos_coeffs(K=100.0, a=5.0, b=3.0, N=16)

    def test_assertion_positive_K(self):
        with pytest.raises(AssertionError):
            vanilla_call_cos_coeffs(K=-1.0, a=3.0, b=6.0, N=16)

    def test_n_equals_one(self):
        """N=1 should return a single coefficient."""
        V = vanilla_call_cos_coeffs(K=100.0, a=3.0, b=6.0, N=1)
        assert V.shape == (1,)
        assert V[0] >= 0
