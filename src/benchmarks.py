"""
Benchmark prices and comparators for compound options.

Implements:
- Geske (1979) closed-form formula for a European call-on-call
- Quadrature-based outer COS coefficient computation (Gauss-Legendre)

Reference:
  Geske, R. (1979). The valuation of compound options.
  Journal of Financial Economics, 7(1), 63-81.

# Using scipy.stats.multivariate_normal for bivariate normal CDF -- Context7 confirmed.
# Using numpy.polynomial.legendre.leggauss for Gauss-Legendre quadrature.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, multivariate_normal
from typing import Callable


def _bs_call(S: float, K: float, tau: float, r: float, sigma: float) -> float:
    """Standard Black-Scholes European call price."""
    if S <= 0 or tau <= 0:
        return max(S - K, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return float(S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2))


def geske_call_on_call(
    S0: float, K1: float, K2: float,
    T1: float, T2: float,
    r: float, sigma: float,
) -> float:
    """
    Geske (1979) closed-form formula for a European call-on-call option.

    At T1, the holder can pay K1 to receive a call on the underlying with
    strike K2 maturing at T2. The time-0 price is:

      V = S0 * N2(d1, y1; rho) - K2*exp(-r*T2)*N2(d2, y2; rho)
          - K1*exp(-r*T1)*N(d2)

    where:
      rho   = sqrt(T1/T2)
      S*    = critical underlying price: BS_call(S*, K2, T2-T1, r, sigma) = K1
      d1    = [ln(S0/S*) + (r + 0.5*sigma^2)*T1] / (sigma*sqrt(T1))
      d2    = d1 - sigma*sqrt(T1)
      y1    = [ln(S0/K2) + (r + 0.5*sigma^2)*T2] / (sigma*sqrt(T2))
      y2    = y1 - sigma*sqrt(T2)
      N2    = bivariate standard normal CDF (correlation rho)

    Parameters
    ----------
    S0 : float
        Current underlying price.
    K1 : float
        Compound option strike (paid at T1).
    K2 : float
        Underlying call strike (paid at T2).
    T1 : float
        First exercise date.
    T2 : float
        Final maturity (T2 > T1).
    r : float
        Continuous risk-free rate.
    sigma : float
        Constant volatility.

    Returns
    -------
    float
        Compound call-on-call price.
    """
    assert T1 < T2, f"Require T1 < T2, got T1={T1}, T2={T2}"
    assert S0 > 0 and K1 > 0 and K2 > 0

    tau2 = T2 - T1

    def bs_residual(S: float) -> float:
        return _bs_call(S, K2, tau2, r, sigma) - K1

    # Find critical price S* in a reasonable bracket
    S_lo, S_hi = 1e-8, max(S0 * 200, K2 * 20)
    if bs_residual(S_lo) >= 0:
        # K1 <= 0 effectively; all levels exercised
        S_star = S_lo
    elif bs_residual(S_hi) <= 0:
        # Very deep OTM; no valid S* in range
        return 0.0
    else:
        S_star = brentq(bs_residual, S_lo, S_hi, xtol=1e-12, rtol=1e-12)

    rho_t = np.sqrt(T1 / T2)  # correlation between log-prices at T1 and T2

    d1 = (np.log(S0 / S_star) + (r + 0.5 * sigma**2) * T1) / (sigma * np.sqrt(T1))
    d2 = d1 - sigma * np.sqrt(T1)

    y1 = (np.log(S0 / K2) + (r + 0.5 * sigma**2) * T2) / (sigma * np.sqrt(T2))
    y2 = y1 - sigma * np.sqrt(T2)

    mean_zero = [0.0, 0.0]
    cov = [[1.0, rho_t], [rho_t, 1.0]]

    # N2(a, b; rho) = P(Z1 <= a, Z2 <= b) for standard bivariate normal
    N2_d1_y1 = float(multivariate_normal.cdf([d1, y1], mean=mean_zero, cov=cov))
    N2_d2_y2 = float(multivariate_normal.cdf([d2, y2], mean=mean_zero, cov=cov))
    N_d2 = float(norm.cdf(d2))

    price = (S0 * N2_d1_y1
             - K2 * np.exp(-r * T2) * N2_d2_y2
             - K1 * np.exp(-r * T1) * N_d2)
    return float(price)


def quadrature_outer_coeffs(
    K_strike: float,
    x_star: float,
    v_inner_func: Callable,
    a_outer: float, b_outer: float,
    N_outer: int,
    nq: int = 640,
    method: str = 'gauss-legendre',
) -> np.ndarray:
    """
    Quadrature-based outer COS payoff coefficient computation.

    H_n^out = 2/(b-a) * integral_{x_star}^{b}
                max(V_inner(x) - K, 0) * cos(nu_n*(x-a)) dx

    Uses Gauss-Legendre (default) or composite Simpson quadrature.
    The integration domain is [x_star, b_outer] (payoff is zero below x_star).

    Parameters
    ----------
    K_strike : float
        Compound strike.
    x_star : float
        Exercise boundary (lower integration limit).
    v_inner_func : callable
        x -> float, inner continuation value.
    a_outer : float
        Outer truncation interval lower bound.
    b_outer : float
        Outer truncation interval upper bound.
    N_outer : int
        Number of outer COS terms.
    nq : int
        Number of quadrature nodes.
    method : str
        'gauss-legendre' (default) or 'simpson'.

    Returns
    -------
    np.ndarray of shape (N_outer,)
    """
    lo = x_star
    hi = b_outer

    if method == 'gauss-legendre':
        from numpy.polynomial.legendre import leggauss
        xi, wi = leggauss(nq)
        # Map from [-1,1] to [lo, hi]
        x_nodes = 0.5 * (hi - lo) * xi + 0.5 * (hi + lo)
        w_nodes = 0.5 * (hi - lo) * wi
    elif method == 'simpson':
        if nq % 2 == 0:
            nq += 1  # Simpson requires odd number of points
        x_nodes = np.linspace(lo, hi, nq)
        h = (hi - lo) / (nq - 1)
        w_nodes = np.ones(nq) * h / 3.0
        w_nodes[1::2] = 4.0 * h / 3.0
        w_nodes[2:-1:2] = 2.0 * h / 3.0
    else:
        raise ValueError(f"Unknown quadrature method '{method}'")

    # Evaluate inner continuation value at quadrature nodes
    v_vals = np.array([v_inner_func(x) for x in x_nodes])
    payoff_vals = np.maximum(v_vals - K_strike, 0.0)

    scale = 2.0 / (b_outer - a_outer)
    n_arr = np.arange(N_outer, dtype=float)
    nu = n_arr * np.pi / (b_outer - a_outer)

    # cos_mat[j, n] = cos(nu_n * (x_nodes[j] - a_outer))
    x_shifted = x_nodes - a_outer  # shape (nq,)
    cos_mat = np.cos(np.outer(x_shifted, nu))  # (nq, N_outer)

    weighted_payoff = w_nodes * payoff_vals  # (nq,)
    H_out = scale * (weighted_payoff @ cos_mat)  # (N_outer,)

    return H_out
