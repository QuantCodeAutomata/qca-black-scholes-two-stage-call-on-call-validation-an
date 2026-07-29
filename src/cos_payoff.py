"""
Analytic COS payoff coefficients for European vanilla call options.

Implements the standard Fang-Oosterlee COS formula:
  V_k = 2/(b-a) * integral_a^b g(y) * cos(omega_k*(y-a)) dy

for g(y) = (exp(y) - K)^+ (call payoff in log-price space).

Reference: Fang & Oosterlee (2008) 'A Novel Pricing Method for European
Options Based on Fourier-Cosine Series Expansions.'

# Custom -- Context7 found no library equivalent for analytic COS payoff coefficients.
"""
from __future__ import annotations

import numpy as np


def _chi(k: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """
    chi_k(c, d) = integral_c^d exp(y) cos(omega_k*(y-a)) dy

    where omega_k = k*pi/(b-a).

    Closed-form: [exp(y)*(cos(omega*(y-a)) + omega*sin(omega*(y-a)))] / (1+omega^2) |_c^d

    Parameters
    ----------
    k : np.ndarray
        Index array (k >= 0).
    a, b : float
        Interval endpoints defining omega = k*pi/(b-a).
    c, d : float
        Integration limits [c, d] subset of [a, b].

    Returns
    -------
    np.ndarray of shape (len(k),)
    """
    omega = k * np.pi / (b - a)
    denom = 1.0 + omega**2
    chi_val = (
        np.exp(d) * (np.cos(omega * (d - a)) + omega * np.sin(omega * (d - a)))
        - np.exp(c) * (np.cos(omega * (c - a)) + omega * np.sin(omega * (c - a)))
    ) / denom
    return chi_val


def _psi(k: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """
    psi_k(c, d) = integral_c^d cos(omega_k*(y-a)) dy

    where omega_k = k*pi/(b-a).

    For k=0: psi_0 = d - c
    For k>0: psi_k = (1/omega)*[sin(omega*(d-a)) - sin(omega*(c-a))]

    Parameters
    ----------
    k : np.ndarray
        Index array (k >= 0).
    a, b : float
        Interval endpoints.
    c, d : float
        Integration limits.

    Returns
    -------
    np.ndarray of shape (len(k),)
    """
    omega = k * np.pi / (b - a)
    psi_val = np.where(
        k == 0,
        d - c,
        (np.sin(omega * (d - a)) - np.sin(omega * (c - a))) / np.where(k == 0, 1.0, omega)
    )
    return psi_val


def vanilla_call_cos_coeffs(K: float, a: float, b: float, N: int) -> np.ndarray:
    """
    Analytic COS coefficients for European call payoff g(y) = (exp(y)-K)^+
    on the interval [a, b] in log-price space.

    V_k = 2/(b-a) * [chi_k(ln(K), b) - K * psi_k(ln(K), b)]

    Prime weighting (k=0 factor 0.5) is NOT applied here;
    caller must apply prime weighting in the COS sum.

    Parameters
    ----------
    K : float
        Strike price (positive).
    a : float
        Lower truncation bound for log-price.
    b : float
        Upper truncation bound for log-price.
    N : int
        Number of COS terms (k = 0, ..., N-1).

    Returns
    -------
    np.ndarray of shape (N,)
        Cosine coefficients V_k.
    """
    assert a < b, f"Require a < b, got a={a}, b={b}"
    assert K > 0, f"Strike K must be positive, got K={K}"
    assert N > 0, f"N must be positive, got N={N}"

    k = np.arange(N, dtype=float)
    log_K = np.log(K)

    # Integration starts at max(ln(K), a) since payoff is zero below ln(K)
    c = max(log_K, a)

    if c >= b:
        # Option is deeply OTM on the truncation interval
        return np.zeros(N)

    chi_vals = _chi(k, a, b, c, b)
    psi_vals = _psi(k, a, b, c, b)

    V = (2.0 / (b - a)) * (chi_vals - K * psi_vals)
    return V
