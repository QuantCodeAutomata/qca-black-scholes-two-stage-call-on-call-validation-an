"""
Characteristic functions for log-price increments under various models.

All CFs are for the log-state X = log(S) increment over a time interval tau.
Returns phi(u; tau) = E[exp(i*u*DeltaX)].

Context7 confirmed: no specialized compound-option COS library exists;
implementation is custom following the paper's methodology.
"""
from __future__ import annotations

import numpy as np
from typing import Union

ArrayLike = Union[np.ndarray, float]


def cf_gbm(u: ArrayLike, tau: float, mu: float, sigma: float) -> np.ndarray:
    """
    Black-Scholes / GBM characteristic function for log-price increment.

    phi(u; tau) = exp(i*u*(mu - 0.5*sigma^2)*tau - 0.5*sigma^2*u^2*tau)

    Parameters
    ----------
    u : array-like
        Fourier argument (real or complex).
    tau : float
        Time interval length.
    mu : float
        Risk-neutral drift (set to r for BS, to mu for real-world).
    sigma : float
        Volatility.

    Returns
    -------
    np.ndarray
        Complex CF values.
    """
    u = np.asarray(u, dtype=complex)
    return np.exp(1j * u * (mu - 0.5 * sigma**2) * tau
                  - 0.5 * sigma**2 * u**2 * tau)


def cf_merton(u: ArrayLike, tau: float, mu: float, sigma: float,
              lam: float, mu_J: float, sigma_J: float) -> np.ndarray:
    """
    Merton jump-diffusion CF for log-price increment (uncompensated jump spec).

    phi(u; tau) = exp(i*u*(mu-0.5*sigma^2)*tau - 0.5*sigma^2*u^2*tau)
                * exp(lambda*tau*(exp(i*u*mu_J - 0.5*sigma_J^2*u^2) - 1))

    Parameters
    ----------
    u : array-like
        Fourier argument.
    tau : float
        Interval length.
    mu : float
        Drift of diffusion part.
    sigma : float
        Diffusion volatility.
    lam : float
        Poisson jump intensity (lambda).
    mu_J : float
        Mean log jump size.
    sigma_J : float
        Std of log jump size.

    Returns
    -------
    np.ndarray
        Complex CF values.
    """
    u = np.asarray(u, dtype=complex)
    diffusion = np.exp(1j * u * (mu - 0.5 * sigma**2) * tau
                       - 0.5 * sigma**2 * u**2 * tau)
    psi_Y = np.exp(1j * u * mu_J - 0.5 * sigma_J**2 * u**2)
    jump = np.exp(lam * tau * (psi_Y - 1.0))
    return diffusion * jump


def _psi_Y(u: np.ndarray, mu_J: float, sigma_J: float) -> np.ndarray:
    """Jump mark CF: E[exp(i*u*Z)] for Z ~ N(mu_J, sigma_J^2)."""
    return np.exp(1j * u * mu_J - 0.5 * sigma_J**2 * u**2)


def cf_qhawkes(u: ArrayLike, tau: float, mu: float, sigma: float,
               lam_star: float, alpha: float, beta: float,
               mu_J: float, sigma_J: float, q0: float = 0.0) -> np.ndarray:
    """
    Q-Hawkes compound Hawkes process CF for log-price increment.

    Models a compound Hawkes process (exponential kernel) where jumps arrive
    with self-exciting intensity Q(t) = lambda* + sum_k alpha*exp(-beta*(t-t_k)).
    Jump marks Z ~ N(mu_J, sigma_J^2) are independent of the intensity.

    Derivation (affine property of the compound Hawkes process):
    The conditional log CF satisfies log phi_X = A_M(v,tau) + B_M(v,tau)*q0
    where B_M solves the affine ODE derived from the Kolmogorov backward equation:

      B_M'(s) = (alpha*psi_Y(v) - beta) * B_M + (psi_Y(v) - 1),  B_M(0)=0

    Coefficient: c(v) = alpha*psi_Y(v) - beta  (NOT alpha*(psi_Y-1)-beta)

    Closed-form solution:
      B_M(tau) = (psi_Y-1)/c * (exp(c*tau) - 1)
      A_M(tau) = lambda*(psi_Y-1)*tau
                 + lambda*alpha*psi_Y*(psi_Y-1)/c^2 * (exp(c*tau)-1-c*tau)

    At v=0: c(0)=alpha-beta<0, B_M(0,tau)=0, A_M(0,tau)=0, CF=1. ✓
    For real v with sigma_J>0: Re(c)=alpha*exp(-0.5*sigma_J^2*v^2)*cos(mu_J*v)-beta<=alpha-beta<0,
    so exp(c*tau) is always bounded. ✓

    # Custom -- Context7 found no library equivalent (paper Q-Hawkes transform)

    Parameters
    ----------
    u : array-like
        Fourier argument for log-price.
    tau : float
        Time interval.
    mu : float
        Diffusion drift.
    sigma : float
        Diffusion volatility.
    lam_star : float
        Hawkes baseline intensity lambda*.
    alpha : float
        Hawkes excitation strength.
    beta : float
        Hawkes decay rate (must satisfy beta > alpha for stationarity).
    mu_J : float
        Mean log jump size.
    sigma_J : float
        Std of log jump size.
    q0 : float
        Initial excess intensity (typically 0 at stage start).

    Returns
    -------
    np.ndarray
        Complex CF values.
    """
    assert beta > alpha, "Q-Hawkes requires beta > alpha for stationarity"
    u = np.asarray(u, dtype=complex)
    psi = _psi_Y(u, mu_J, sigma_J)  # jump mark CF: E[exp(iu*Z)]

    # Affine ODE coefficient c(u) = alpha*psi_Y - beta
    c = alpha * psi - beta

    tol = 1e-12
    exp_c_tau = np.exp(c * tau)
    small_c = np.abs(c) < tol

    # B_M(tau) = (psi-1)/c*(exp(c*tau)-1); Taylor near c~0: (psi-1)*tau
    B_M = np.where(
        small_c,
        (psi - 1.0) * tau,
        (psi - 1.0) / c * (exp_c_tau - 1.0)
    )

    # A_M = lambda*(psi-1)*tau + lambda*alpha*psi*(psi-1)/c^2*(exp(c*tau)-1-c*tau)
    # Near c~0 second term -> lambda*alpha*psi*(psi-1)*tau^2/2
    second_term = np.where(
        small_c,
        lam_star * alpha * psi * (psi - 1.0) * (tau**2 / 2.0),
        lam_star * alpha * psi * (psi - 1.0) / (c**2) * (exp_c_tau - 1.0 - c * tau)
    )
    A_M = lam_star * (psi - 1.0) * tau + second_term

    diffusion = np.exp(1j * u * (mu - 0.5 * sigma**2) * tau
                       - 0.5 * sigma**2 * u**2 * tau)
    hawkes_jump = np.exp(A_M + B_M * q0)

    return diffusion * hawkes_jump


# ---------------------------------------------------------------------------
# Cumulant helpers
# ---------------------------------------------------------------------------

def cumulants_gbm(tau: float, mu: float, sigma: float) -> tuple:
    """
    First, second, and fourth cumulants of GBM log-price increment.

    Returns (c1, c2, c4) where c4 = 0.
    """
    c1 = (mu - 0.5 * sigma**2) * tau
    c2 = sigma**2 * tau
    c4 = 0.0
    return c1, c2, c4


def cumulants_merton(tau: float, mu: float, sigma: float,
                     lam: float, mu_J: float, sigma_J: float) -> tuple:
    """
    Cumulants of Merton jump-diffusion log-price increment.

    c1 = (mu - 0.5*sigma^2 + lambda*mu_J) * tau   (uncompensated jump)
    c2 = (sigma^2 + lambda*(sigma_J^2 + mu_J^2)) * tau
    c4 = lambda*(3*sigma_J^4 + 6*mu_J^2*sigma_J^2 + mu_J^4)*tau
    """
    c1 = (mu - 0.5 * sigma**2 + lam * mu_J) * tau
    c2 = (sigma**2 + lam * (sigma_J**2 + mu_J**2)) * tau
    c4 = lam * (3 * sigma_J**4 + 6 * mu_J**2 * sigma_J**2 + mu_J**4) * tau
    return c1, c2, c4


def cumulants_qhawkes_numerical(
    tau: float, mu: float, sigma: float,
    lam_star: float, alpha: float, beta: float,
    mu_J: float, sigma_J: float, q0: float = 0.0,
    h: float = 1e-3
) -> tuple:
    """
    Numerical cumulants for Q-Hawkes log-price increment via finite differences.

    Evaluates the log CF at small real u values:
      c1 = Im[log phi(h)] / h                             (1st derivative)
      c2 = -Re[(log_cf(h) - 2*log_cf(0) + log_cf(-h)) / h^2]  (2nd cumulant)
      c4 = Re[5-point 4th difference of log_cf] / h^4    (4th cumulant)

    Step h=1e-3 avoids catastrophic cancellation in the 4th-difference
    (h=1e-5 leads to cancellation because numerator ~ c4*h^4 ~ 1e-20 is at
    float64 machine-epsilon level).

    Parameters
    ----------
    tau, mu, sigma, lam_star, alpha, beta, mu_J, sigma_J, q0 : model params
    h : float
        Finite-difference step size (real).

    Returns
    -------
    (c1, c2, c4) : floats
    """
    def log_cf(u_val: float) -> complex:
        u_arr = np.array([u_val], dtype=complex)
        return np.log(cf_qhawkes(
            u_arr, tau, mu, sigma, lam_star, alpha, beta, mu_J, sigma_J, q0
        ))[0]

    # c1 = Im[log phi(h)] / h  (log phi(h) ≈ i*c1*h - c2*h^2/2 + ... so Im/h -> c1)
    c1 = float(np.imag(log_cf(h)) / h)

    # c2 via central finite difference: -Re[(logcf(h)-2*logcf(0)+logcf(-h))/h^2]
    c2 = float(-np.real(
        (log_cf(h) - 2.0 * log_cf(0.0) + log_cf(-h)) / h**2
    ))

    # c4 via 5-point finite difference (4th-order accurate, real h=1e-3 avoids
    # catastrophic cancellation that occurs at h=1e-5 where c4*h^4 ~ 1e-20)
    c4_val = (
        log_cf(2 * h) - 4 * log_cf(h) + 6 * log_cf(0.0)
        - 4 * log_cf(-h) + log_cf(-2 * h)
    ) / h**4
    c4 = float(np.real(c4_val))

    return c1, c2, c4
