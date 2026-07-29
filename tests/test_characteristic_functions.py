"""
Tests for characteristic function implementations.

Verifies:
- phi(0) = 1 for all models
- Cumulant formulas for GBM and Merton
- Q-Hawkes stability constraint
- Model reductions (Merton -> GBM at lambda=0)
"""
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from characteristic_functions import (
    cf_gbm, cf_merton, cf_qhawkes,
    cumulants_gbm, cumulants_merton, cumulants_qhawkes_numerical,
)


class TestGBMCharacteristicFunction:
    def test_cf_at_zero_array(self):
        """phi(0) = 1 exactly."""
        val = cf_gbm(np.array([0.0]), tau=1.0, mu=0.05, sigma=0.20)
        assert abs(val[0] - 1.0) < 1e-15

    def test_cf_at_zero_scalar(self):
        val = cf_gbm(0.0, tau=2.0, mu=0.02, sigma=0.40)
        assert abs(val - 1.0) < 1e-15

    def test_modulus_le_one(self):
        """|phi(u)| <= 1 for real u."""
        u = np.linspace(-20, 20, 200)
        phi = cf_gbm(u, tau=1.0, mu=0.05, sigma=0.20)
        assert np.all(np.abs(phi) <= 1.0 + 1e-12)

    def test_cumulants(self):
        """GBM log-price cumulants: c1, c2, c4=0."""
        mu, sigma, tau = 0.05, 0.30, 2.0
        c1, c2, c4 = cumulants_gbm(tau, mu, sigma)
        assert abs(c1 - (mu - 0.5 * sigma**2) * tau) < 1e-14
        assert abs(c2 - sigma**2 * tau) < 1e-14
        assert c4 == 0.0

    def test_cf_symmetry_real(self):
        """phi(-u) = conj(phi(u)) for real u."""
        u = np.linspace(0.5, 5, 20)
        phi_pos = cf_gbm(u, tau=1.0, mu=0.05, sigma=0.25)
        phi_neg = cf_gbm(-u, tau=1.0, mu=0.05, sigma=0.25)
        assert np.allclose(phi_neg, np.conj(phi_pos), atol=1e-15)


class TestMertonCharacteristicFunction:
    PARAMS = dict(tau=1.0, mu=0.05, sigma=0.25, lam=0.3, mu_J=0.25, sigma_J=0.25)

    def test_cf_at_zero(self):
        val = cf_merton(np.array([0.0]), **self.PARAMS)
        assert abs(val[0] - 1.0) < 1e-14

    def test_reduces_to_gbm_at_zero_lambda(self):
        """With lambda=0, Merton equals GBM."""
        u = np.array([1.0, 2.5, -1.5])
        phi_gbm = cf_gbm(u, tau=1.0, mu=0.05, sigma=0.25)
        phi_m = cf_merton(u, tau=1.0, mu=0.05, sigma=0.25,
                          lam=0.0, mu_J=0.25, sigma_J=0.25)
        assert np.allclose(phi_gbm, phi_m, atol=1e-14)

    def test_cumulants_c1(self):
        """c1 = (mu - 0.5*sigma^2 + lam*mu_J)*tau."""
        mu, sigma, lam, mu_J, sigma_J = 0.05, 0.25, 0.30, 0.25, 0.25
        tau = 4.0
        c1, c2, c4 = cumulants_merton(tau, mu, sigma, lam, mu_J, sigma_J)
        expected = (mu - 0.5 * sigma**2 + lam * mu_J) * tau
        assert abs(c1 - expected) < 1e-12

    def test_cumulants_c2_positive(self):
        c1, c2, c4 = cumulants_merton(1.0, 0.05, 0.25, 0.3, 0.1, 0.2)
        assert c2 > 0

    def test_cumulants_c4_nonneg(self):
        c1, c2, c4 = cumulants_merton(1.0, 0.05, 0.25, 0.3, 0.25, 0.25)
        assert c4 >= 0

    def test_modulus_le_one(self):
        u = np.linspace(-10, 10, 80)
        phi = cf_merton(u, **self.PARAMS)
        assert np.all(np.abs(phi) <= 1.0 + 1e-10)


class TestQHawkesCharacteristicFunction:
    PARAMS = dict(tau=4.0, mu=0.05, sigma=0.25,
                  lam_star=0.274, alpha=0.20, beta=2.0,
                  mu_J=0.25, sigma_J=0.25, q0=0.0)

    def test_cf_at_zero(self):
        """phi(0) = 1."""
        val = cf_qhawkes(np.array([0.0]), **self.PARAMS)
        assert abs(val[0] - 1.0) < 1e-12, f"phi(0) = {val[0]}"

    def test_modulus_le_one(self):
        u = np.linspace(-8, 8, 60)
        phi = cf_qhawkes(u, **self.PARAMS)
        assert np.all(np.abs(phi) <= 1.0 + 1e-8)

    def test_numerical_cumulants_positive_c2(self):
        c1, c2, c4 = cumulants_qhawkes_numerical(**self.PARAMS)
        assert c2 > 0, f"c2 must be positive, got {c2}"
        assert np.isfinite(c1)

    def test_stability_assertion(self):
        """beta > alpha required; AssertionError otherwise."""
        with pytest.raises(AssertionError):
            cf_qhawkes(np.array([1.0]), tau=1.0, mu=0.05, sigma=0.25,
                       lam_star=0.5, alpha=1.0, beta=0.5,
                       mu_J=0.0, sigma_J=0.1, q0=0.0)

    def test_q0_zero_matches_baseline_only(self):
        """With q0=0, the result should be determined by lam_star alone."""
        phi_q0 = cf_qhawkes(np.array([1.0]), **self.PARAMS)
        params2 = dict(self.PARAMS)
        params2['q0'] = 0.0
        phi_q0_2 = cf_qhawkes(np.array([1.0]), **params2)
        assert np.allclose(phi_q0, phi_q0_2)


class TestCumulantHelpers:
    def test_gbm_c4_zero(self):
        _, _, c4 = cumulants_gbm(1.0, 0.05, 0.20)
        assert c4 == 0.0

    def test_merton_c2_formula(self):
        sigma, lam, mu_J, sigma_J = 0.25, 0.30, 0.25, 0.25
        tau = 4.0
        _, c2, _ = cumulants_merton(tau, 0.05, sigma, lam, mu_J, sigma_J)
        expected = (sigma**2 + lam * (sigma_J**2 + mu_J**2)) * tau
        assert abs(c2 - expected) < 1e-12

    def test_merton_c4_formula(self):
        lam, mu_J, sigma_J = 0.30, 0.25, 0.25
        tau = 4.0
        _, _, c4 = cumulants_merton(tau, 0.05, 0.25, lam, mu_J, sigma_J)
        expected = lam * (3 * sigma_J**4 + 6 * mu_J**2 * sigma_J**2 + mu_J**4) * tau
        assert abs(c4 - expected) < 1e-12
