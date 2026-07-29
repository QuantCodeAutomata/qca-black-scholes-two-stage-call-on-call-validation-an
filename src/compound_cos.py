"""
Analytic recursive COS method for compound (staged) European options.

Implements:
- Truncation interval construction via forward cumulant propagation
- Inner continuation value as a trigonometric COS expansion
- Exercise boundary solving via Brent's method
- Analytic outer payoff coefficient construction (closed-form integrals)
- Multi-stage backward induction
- Outer COS pricing summation

# Custom -- Context7 found no library equivalent (paper analytic recursive COS).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from typing import Callable


# ---------------------------------------------------------------------------
# Closed-form integral helpers (Appendix A/B formulas)
# ---------------------------------------------------------------------------

def _F(p: np.ndarray, phi_arg: np.ndarray,
       x_lo: float, x_hi: float) -> np.ndarray:
    """
    F(p, phi; lo, hi) = integral_{lo}^{hi} cos(p*x + phi) dx

    = [sin(p*hi + phi) - sin(p*lo + phi)] / p   for |p| > tol
    = (hi - lo) * cos(phi)                        for |p| <= tol (p=0 case)

    Parameters
    ----------
    p : np.ndarray
        Frequency values.
    phi_arg : np.ndarray
        Phase offset values (same shape as p).
    x_lo, x_hi : float
        Integration limits.

    Returns
    -------
    np.ndarray same shape as p.
    """
    tol = 1e-14
    small = np.abs(p) < tol
    # Avoid division by zero; compute both branches and select
    p_safe = np.where(small, 1.0, p)
    return np.where(
        small,
        (x_hi - x_lo) * np.cos(phi_arg),
        (np.sin(p_safe * x_hi + phi_arg) - np.sin(p_safe * x_lo + phi_arg)) / p_safe
    )


def _G(p: np.ndarray, phi_arg: np.ndarray,
       x_lo: float, x_hi: float) -> np.ndarray:
    """
    G(p, phi; lo, hi) = integral_{lo}^{hi} sin(p*x + phi) dx

    = [-cos(p*hi + phi) + cos(p*lo + phi)] / p   for |p| > tol
    = (hi - lo) * sin(phi)                         for |p| <= tol (p=0 case)
    """
    tol = 1e-14
    small = np.abs(p) < tol
    p_safe = np.where(small, 1.0, p)
    return np.where(
        small,
        (x_hi - x_lo) * np.sin(phi_arg),
        (-np.cos(p_safe * x_hi + phi_arg) + np.cos(p_safe * x_lo + phi_arg)) / p_safe
    )


def _Ic(omega: np.ndarray, nu_n: float,
        a_inner: float, a_outer: float,
        x_lo: float, x_hi: float) -> np.ndarray:
    """
    I_{k,n}^c = integral_{x_lo}^{x_hi}
                  cos(omega_k*(x - a_inner)) * cos(nu_n*(x - a_outer)) dx

    Using product-to-sum:
      = 0.5 * F(omega_k + nu_n, -omega_k*a_inner - nu_n*a_outer)
      + 0.5 * F(omega_k - nu_n, -omega_k*a_inner + nu_n*a_outer)

    Parameters
    ----------
    omega : np.ndarray
        Inner frequencies omega_k = k*pi/(b'-a'), shape (N_inner,).
    nu_n : float
        Outer frequency nu_n = n*pi/(b-a).
    a_inner : float
        Inner interval offset a'.
    a_outer : float
        Outer interval offset a.
    x_lo, x_hi : float
        Integration limits.

    Returns
    -------
    np.ndarray of shape (N_inner,)
    """
    phi_plus = -omega * a_inner - nu_n * a_outer
    phi_minus = -omega * a_inner + nu_n * a_outer
    p_plus = omega + nu_n
    p_minus = omega - nu_n
    return 0.5 * (_F(p_plus, phi_plus, x_lo, x_hi)
                  + _F(p_minus, phi_minus, x_lo, x_hi))


def _Is(omega: np.ndarray, nu_n: float,
        a_inner: float, a_outer: float,
        x_lo: float, x_hi: float) -> np.ndarray:
    """
    I_{k,n}^s = integral_{x_lo}^{x_hi}
                  sin(omega_k*(x - a_inner)) * cos(nu_n*(x - a_outer)) dx

    Using product-to-sum:
      = 0.5 * G(omega_k + nu_n, -omega_k*a_inner - nu_n*a_outer)
      + 0.5 * G(omega_k - nu_n, -omega_k*a_inner + nu_n*a_outer)
    """
    phi_plus = -omega * a_inner - nu_n * a_outer
    phi_minus = -omega * a_inner + nu_n * a_outer
    p_plus = omega + nu_n
    p_minus = omega - nu_n
    return 0.5 * (_G(p_plus, phi_plus, x_lo, x_hi)
                  + _G(p_minus, phi_minus, x_lo, x_hi))


def _Io(nu_n: float, a_outer: float,
        b_outer: float, x_star: float) -> float:
    """
    I_n^o = integral_{x_star}^{b_outer} cos(nu_n*(x - a_outer)) dx

    For n=0 (nu_n=0): b_outer - x_star
    For n>0: (1/nu_n)*[sin(nu_n*(b_outer-a_outer)) - sin(nu_n*(x_star-a_outer))]
    """
    if abs(nu_n) < 1e-14:
        return b_outer - x_star
    return (
        np.sin(nu_n * (b_outer - a_outer))
        - np.sin(nu_n * (x_star - a_outer))
    ) / nu_n


# ---------------------------------------------------------------------------
# Truncation interval construction
# ---------------------------------------------------------------------------

def build_cos_intervals(
    x0: float,
    stage_cumulants: list,
    L: float = 10.0,
) -> list:
    """
    Build COS truncation intervals by forward cumulant propagation.

    Starting from [x0, x0], propagate forward using each stage's cumulants:
      d_i = L * sqrt(c2_i + sqrt(|c4_i|))
      [a_{i+1}, b_{i+1}] = [a_i + c1_i - d_i, b_i + c1_i + d_i]

    Parameters
    ----------
    x0 : float
        Initial log-price.
    stage_cumulants : list of (c1, c2, c4)
        One tuple per stage, ordered from first to last stage.
    L : float
        Truncation multiplier (8 to 12 typical).

    Returns
    -------
    list of (a_i, b_i)
        One interval per stage endpoint.
    """
    intervals = []
    a, b = x0, x0
    for (c1, c2, c4) in stage_cumulants:
        d = L * np.sqrt(c2 + np.sqrt(abs(c4)))
        a_new = a + c1 - d
        b_new = b + c1 + d
        intervals.append((a_new, b_new))
        a, b = a_new, b_new
    return intervals


# ---------------------------------------------------------------------------
# Inner option: trigonometric representation
# ---------------------------------------------------------------------------

def build_inner_trig_coeffs(
    H_inner: np.ndarray,
    cf_inner: Callable,
    discount_inner: float,
    a_inner: float, b_inner: float,
) -> tuple:
    """
    Build trigonometric coefficients A_k, B_k for the inner COS approximation.

    V_inner(x) = sum_k' [A_k cos(omega_k*(x-a')) - B_k sin(omega_k*(x-a'))]

    where:
      omega_k = k*pi/(b'-a')
      A_k = discount * Re{CF(omega_k)} * H_k
      B_k = discount * Im{CF(omega_k)} * H_k

    Prime weighting (k=0 gets factor 0.5) is applied in v_inner_cos, not here.

    Parameters
    ----------
    H_inner : np.ndarray
        COS payoff coefficients of the next stage, shape (N,).
    cf_inner : callable
        CF of log-price increment for inner stage: u -> phi(u), complex array.
    discount_inner : float
        exp(-rho * tau_inner).
    a_inner : float
        Lower bound of inner truncation interval a'.
    b_inner : float
        Upper bound of inner truncation interval b'.

    Returns
    -------
    (omega, A, B) : each np.ndarray of shape (N,)
    """
    N = len(H_inner)
    k = np.arange(N, dtype=float)
    omega = k * np.pi / (b_inner - a_inner)

    phi_vals = cf_inner(omega)  # complex, shape (N,)

    A = discount_inner * np.real(phi_vals) * H_inner
    B = discount_inner * np.imag(phi_vals) * H_inner

    return omega, A, B


def v_inner_cos(x: float, omega: np.ndarray,
                A: np.ndarray, B: np.ndarray,
                a_inner: float) -> float:
    """
    Evaluate inner COS continuation value at a single log-price x.

    V(x) = 0.5*A[0] + sum_{k=1}^{N-1} [A_k*cos(omega_k*(x-a')) - B_k*sin(omega_k*(x-a'))]

    Parameters
    ----------
    x : float
        Log-price evaluation point.
    omega : np.ndarray
        Frequencies omega_k.
    A, B : np.ndarray
        Trig coefficients.
    a_inner : float
        Inner interval lower bound a'.

    Returns
    -------
    float
    """
    dx = x - a_inner
    val = A[0] * 0.5  # prime weighting k=0
    if len(omega) > 1:
        cos_terms = np.cos(omega[1:] * dx)
        sin_terms = np.sin(omega[1:] * dx)
        val += np.dot(A[1:], cos_terms) - np.dot(B[1:], sin_terms)
    return float(val)


# ---------------------------------------------------------------------------
# Exercise boundary solver
# ---------------------------------------------------------------------------

def find_exercise_boundary(
    K_strike: float,
    omega: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    a_inner: float,
    b_outer: float,
    a_outer: float,
    tol: float = 1e-12,
    max_expand: int = 30,
) -> tuple:
    """
    Solve x* from V_inner(x*) = K_strike using Brent's method.

    Automatically expands the search bracket if no sign change is found.

    Parameters
    ----------
    K_strike : float
        Compound option strike to equate against.
    omega, A, B : np.ndarray
        Inner trig coefficients.
    a_inner : float
        Inner interval lower bound (for v_inner_cos).
    b_outer : float
        Initial bracket upper end.
    a_outer : float
        Initial bracket lower end.
    tol : float
        Absolute and relative tolerance for brentq.
    max_expand : int
        Maximum bracket expansion steps.

    Returns
    -------
    (x_star, residual) : (float, float)
    """
    def f(x: float) -> float:
        return v_inner_cos(x, omega, A, B, a_inner) - K_strike

    lo, hi = a_outer, b_outer
    f_lo, f_hi = f(lo), f(hi)

    width = hi - lo
    for _ in range(max_expand):
        if f_lo < 0 < f_hi:
            break
        if f_hi <= 0:
            hi += 0.5 * width
            f_hi = f(hi)
        if f_lo >= 0:
            lo -= 0.5 * width
            f_lo = f(lo)
        width = hi - lo

    x_star = brentq(f, lo, hi, xtol=tol, rtol=tol, maxiter=2000)
    residual = abs(f(x_star))
    return x_star, residual


# ---------------------------------------------------------------------------
# Analytic outer payoff coefficients
# ---------------------------------------------------------------------------

def analytic_outer_coeffs(
    K_strike: float,
    x_star: float,
    omega: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    a_inner: float,
    a_outer: float, b_outer: float,
    N_outer: int,
) -> np.ndarray:
    """
    Compute outer COS payoff coefficients H_n^out analytically.

    H_n = 2/(b-a) * integral_{x*}^{b}
              (V_inner(x) - K) * cos(nu_n*(x-a)) dx

    With V_inner(x) = sum_k' [A_k cos(omega_k*(x-a')) - B_k sin(omega_k*(x-a'))],
    substituting into the integral yields:

      H_n = 2/(b-a) * {sum_k' [A_k * I_{k,n}^c - B_k * I_{k,n}^s] - K * I_n^o}

    All three integral types are evaluated in closed form via _F, _G, _Io.

    Parameters
    ----------
    K_strike : float
        Compound strike K1.
    x_star : float
        Exercise boundary (lower integration limit).
    omega : np.ndarray
        Inner COS frequencies omega_k = k*pi/(b'-a'), shape (N_inner,).
    A, B : np.ndarray
        Inner trig coefficients, shape (N_inner,).
    a_inner : float
        Inner interval lower bound a'.
    a_outer : float
        Outer interval lower bound a.
    b_outer : float
        Outer interval upper bound b.
    N_outer : int
        Number of outer COS terms.

    Returns
    -------
    np.ndarray of shape (N_outer,)
    """
    scale = 2.0 / (b_outer - a_outer)
    N_inner = len(omega)

    # Prime weighting mask for inner sum
    prime_w = np.ones(N_inner)
    prime_w[0] = 0.5

    wA = prime_w * A
    wB = prime_w * B

    H_out = np.zeros(N_outer)

    for n in range(N_outer):
        nu_n = n * np.pi / (b_outer - a_outer)

        I_o = _Io(nu_n, a_outer, b_outer, x_star)

        Ic = _Ic(omega, nu_n, a_inner, a_outer, x_star, b_outer)
        Is = _Is(omega, nu_n, a_inner, a_outer, x_star, b_outer)

        inner_sum = np.dot(wA, Ic) - np.dot(wB, Is)
        H_out[n] = scale * (inner_sum - K_strike * I_o)

    return H_out


# ---------------------------------------------------------------------------
# Outer COS pricing
# ---------------------------------------------------------------------------

def outer_cos_price(
    x0: float,
    H_out: np.ndarray,
    cf_outer: Callable,
    discount_outer: float,
    a_outer: float, b_outer: float,
) -> float:
    """
    Compute option price via the outer COS sum.

    V(x0) = discount_outer * sum_n' Re{CF_outer(nu_n) * exp(i*nu_n*(x0-a))} * H_n

    Parameters
    ----------
    x0 : float
        Current log-price.
    H_out : np.ndarray
        Outer payoff coefficients, shape (N,).
    cf_outer : callable
        CF of log-price increment for the outer (first) stage: u -> phi(u).
    discount_outer : float
        Discount factor exp(-rho * T1).
    a_outer : float
        Outer interval lower bound.
    b_outer : float
        Outer interval upper bound.

    Returns
    -------
    float
        Compound option price.
    """
    N = len(H_out)
    n = np.arange(N, dtype=float)
    nu = n * np.pi / (b_outer - a_outer)

    phi_vals = cf_outer(nu)
    summand = np.real(phi_vals * np.exp(1j * nu * (x0 - a_outer))) * H_out

    summand[0] *= 0.5  # prime weighting: n=0 gets factor 0.5

    return float(discount_outer * np.sum(summand))


# ---------------------------------------------------------------------------
# Vectorised multi-stage outer coefficient computation
# ---------------------------------------------------------------------------

def analytic_outer_coeffs_vectorised(
    K_strike: float,
    x_star: float,
    omega: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    a_inner: float,
    a_outer: float, b_outer: float,
    N_outer: int,
) -> np.ndarray:
    """
    Vectorised version of analytic_outer_coeffs over the outer index n.

    For large N, builds all nu_n values at once and uses broadcasting.

    Same interface as analytic_outer_coeffs but avoids a Python loop over n.
    """
    scale = 2.0 / (b_outer - a_outer)
    N_inner = len(omega)

    prime_w = np.ones(N_inner)
    prime_w[0] = 0.5
    wA = prime_w * A  # shape (N_inner,)
    wB = prime_w * B

    n_arr = np.arange(N_outer, dtype=float)
    nu = n_arr * np.pi / (b_outer - a_outer)  # shape (N_outer,)

    # Broadcast: nu shape (N_outer,), omega shape (N_inner,)
    # p_plus[n, k] = omega[k] + nu[n]
    nu_2d = nu[:, np.newaxis]        # (N_outer, 1)
    omega_2d = omega[np.newaxis, :]  # (1, N_inner)

    p_plus = omega_2d + nu_2d   # (N_outer, N_inner)
    p_minus = omega_2d - nu_2d  # (N_outer, N_inner)

    phi_plus = -omega_2d * a_inner - nu_2d * a_outer   # (N_outer, N_inner)
    phi_minus = -omega_2d * a_inner + nu_2d * a_outer  # (N_outer, N_inner)

    # _F, _G broadcasted
    tol = 1e-14

    def F_vec(p, phi):
        small = np.abs(p) < tol
        p_safe = np.where(small, 1.0, p)
        return np.where(
            small,
            (b_outer - x_star) * np.cos(phi),
            (np.sin(p_safe * b_outer + phi) - np.sin(p_safe * x_star + phi)) / p_safe
        )

    def G_vec(p, phi):
        small = np.abs(p) < tol
        p_safe = np.where(small, 1.0, p)
        return np.where(
            small,
            (b_outer - x_star) * np.sin(phi),
            (-np.cos(p_safe * b_outer + phi) + np.cos(p_safe * x_star + phi)) / p_safe
        )

    # Ic[n, k], Is[n, k]
    Ic_mat = 0.5 * (F_vec(p_plus, phi_plus) + F_vec(p_minus, phi_minus))
    Is_mat = 0.5 * (G_vec(p_plus, phi_plus) + G_vec(p_minus, phi_minus))

    # inner sum over k: wA[k]*Ic[n,k] - wB[k]*Is[n,k]
    inner_sum = Ic_mat @ wA - Is_mat @ wB  # (N_outer,)

    # I_o[n]
    abs_nu = np.abs(nu)
    I_o = np.where(
        abs_nu < tol,
        b_outer - x_star,
        (np.sin(nu * (b_outer - a_outer)) - np.sin(nu * (x_star - a_outer)))
        / np.where(abs_nu < tol, 1.0, nu)
    )

    H_out = scale * (inner_sum - K_strike * I_o)
    return H_out
