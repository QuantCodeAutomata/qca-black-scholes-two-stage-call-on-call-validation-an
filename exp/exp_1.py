"""
Experiment 1: Black-Scholes Two-Stage Call-on-Call Validation.

Validates the analytic recursive COS method against Geske's closed-form solution.
Studies convergence as N increases and compares analytic vs. quadrature-based
outer-coefficient construction.

Contract parameters:
  S0=100, K1=10, K2=80, T1=1.0, T2=2.0, r=0.02, sigma=0.40
Benchmark: Geske price = 24.944697282
"""
from __future__ import annotations

import sys
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Allow imports from src/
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

# ============================================================
# Contract and model parameters
# ============================================================
S0 = 100.0
K1 = 10.0
K2 = 80.0
T1 = 1.0
T2 = 2.0
r = 0.02
sigma = 0.40
GESKE_REF = 24.944697282
L = 10.0      # truncation multiplier


def price_two_stage_cos(N: int, r: float = r, sigma: float = sigma,
                         K1: float = K1, K2: float = K2,
                         T1: float = T1, T2: float = T2,
                         S0: float = S0, L: float = L) -> tuple:
    """
    Price a two-stage European call-on-call via the analytic COS method.

    Returns (price, x_star, residual, (a1,b1), (a2,b2))
    """
    x0 = np.log(S0)
    tau1 = T1
    tau2 = T2 - T1

    # Stage cumulants
    c1_1, c2_1, c4_1 = cumulants_gbm(tau1, r, sigma)
    c1_2, c2_2, c4_2 = cumulants_gbm(tau2, r, sigma)

    intervals = build_cos_intervals(
        x0, [(c1_1, c2_1, c4_1), (c1_2, c2_2, c4_2)], L=L
    )
    (a1, b1), (a2, b2) = intervals

    # Inner stage: terminal call on [a2, b2]
    H_inner = vanilla_call_cos_coeffs(K2, a2, b2, N)
    cf_inner = lambda u: cf_gbm(u, tau2, r, sigma)
    disc_inner = np.exp(-r * tau2)
    omega, A, B = build_inner_trig_coeffs(H_inner, cf_inner, disc_inner, a2, b2)

    # Exercise boundary at T1
    x_star, residual = find_exercise_boundary(K1, omega, A, B, a2, b1, a1)

    # Outer payoff coefficients (analytic)
    H_out = analytic_outer_coeffs(K1, x_star, omega, A, B, a2, a1, b1, N)

    # Time-0 price
    cf_outer = lambda u: cf_gbm(u, tau1, r, sigma)
    disc_outer = np.exp(-r * tau1)
    price = outer_cos_price(x0, H_out, cf_outer, disc_outer, a1, b1)

    return price, x_star, residual, (a1, b1), (a2, b2)


# ============================================================
# Experiment 1a: Convergence as N increases
# ============================================================
def run_convergence_table() -> list:
    print("\n" + "=" * 65)
    print("Exp 1a: Convergence of COS prices as N increases")
    print(f"Geske reference: {GESKE_REF:.9f}")
    print("=" * 65)
    print(f"{'N':>6}  {'COS Price':>16}  {'Abs Error':>12}")
    print("-" * 45)

    N_values = [32, 64, 128, 256]
    rows = []
    for N in N_values:
        price, x_star, residual, (a1, b1), (a2, b2) = price_two_stage_cos(N)
        err = abs(price - GESKE_REF)
        print(f"{N:>6}  {price:>16.9f}  {err:>12.4e}")
        rows.append({'N': N, 'price': price, 'error': err,
                     'x_star': x_star, 'residual': residual})
    return rows


# ============================================================
# Experiment 1b: Analytic vs. Quadrature outer coefficients
# ============================================================
def run_analytic_vs_quadrature(N: int = 64,
                                nq_list: list = None,
                                n_timing_runs: int = 10) -> list:
    if nq_list is None:
        nq_list = [160, 640, 5120]

    print("\n" + "=" * 75)
    print(f"Exp 1b: Analytic vs. Quadrature outer coefficients (N={N})")
    print("=" * 75)
    print(f"{'Method':>28}  {'Nq':>6}  {'Price':>16}  {'Error':>12}  {'CPU(s)':>10}")
    print("-" * 78)

    rows = []

    # --- Analytic method ---
    times = []
    for _ in range(n_timing_runs):
        t0 = time.perf_counter()
        price_an, x_star, residual, (a1, b1), (a2, b2) = price_two_stage_cos(N)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    err_an = abs(price_an - GESKE_REF)
    cpu_an = np.mean(times)
    print(f"{'Analytic COS':>28}  {'—':>6}  {price_an:>16.9f}  {err_an:>12.4e}  {cpu_an:>10.4e}")
    rows.append({'method': 'Analytic', 'N': N, 'nq': None,
                 'price': price_an, 'error': err_an, 'cpu': cpu_an})

    # Pre-compute inner trig coefficients needed for quadrature loop
    x0 = np.log(S0)
    tau1, tau2 = T1, T2 - T1
    c1_1, c2_1, c4_1 = cumulants_gbm(tau1, r, sigma)
    c1_2, c2_2, c4_2 = cumulants_gbm(tau2, r, sigma)
    intervals = build_cos_intervals(
        x0, [(c1_1, c2_1, c4_1), (c1_2, c2_2, c4_2)], L=L
    )
    (a1, b1), (a2, b2) = intervals
    H_inner = vanilla_call_cos_coeffs(K2, a2, b2, N)
    cf_inner = lambda u: cf_gbm(u, tau2, r, sigma)
    disc_inner = np.exp(-r * tau2)
    omega, A, B = build_inner_trig_coeffs(H_inner, cf_inner, disc_inner, a2, b2)
    x_star, _ = find_exercise_boundary(K1, omega, A, B, a2, b1, a1)
    v_fn = lambda x: v_inner_cos(x, omega, A, B, a2)
    cf_outer = lambda u: cf_gbm(u, tau1, r, sigma)
    disc_outer = np.exp(-r * tau1)

    # --- Quadrature methods ---
    for nq in nq_list:
        times = []
        for _ in range(n_timing_runs):
            t0 = time.perf_counter()
            H_out_q = quadrature_outer_coeffs(K1, x_star, v_fn, a1, b1, N, nq=nq)
            price_q = outer_cos_price(x0, H_out_q, cf_outer, disc_outer, a1, b1)
            t1 = time.perf_counter()
            times.append(t1 - t0)
        err_q = abs(price_q - GESKE_REF)
        cpu_q = np.mean(times)
        print(f"{'Quadrature COS':>28}  {nq:>6}  {price_q:>16.9f}  {err_q:>12.4e}  {cpu_q:>10.4e}")
        rows.append({'method': 'Quadrature', 'N': N, 'nq': nq,
                     'price': price_q, 'error': err_q, 'cpu': cpu_q})

    return rows


# ============================================================
# Plotting helpers
# ============================================================
def make_convergence_plot(conv_rows: list, save_dir: str) -> None:
    N_vals = [r['N'] for r in conv_rows]
    errs = [r['error'] for r in conv_rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(N_vals, errs, 'bo-', markersize=8, linewidth=1.5)
    ax.set_xlabel('COS terms N', fontsize=12)
    ax.set_ylabel('Absolute error vs. Geske', fontsize=12)
    ax.set_title('Exp 1: COS Convergence for Two-Stage Call-on-Call', fontsize=13)
    ax.set_xticks(N_vals)
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'exp1_convergence.png')
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"\n[Saved] {path}")


def make_runtime_plot(runtime_rows: list, save_dir: str) -> None:
    analytic = [r for r in runtime_rows if r['method'] == 'Analytic']
    quad = [r for r in runtime_rows if r['method'] == 'Quadrature']

    labels = ['Analytic'] + [f"Quad nq={r['nq']}" for r in quad]
    cpus = [analytic[0]['cpu']] + [r['cpu'] for r in quad]
    errs = [analytic[0]['error']] + [r['error'] for r in quad]
    colors = ['steelblue'] + ['tomato'] * len(quad)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(labels, cpus, color=colors)
    axes[0].set_ylabel('Average CPU time (s)', fontsize=11)
    axes[0].set_title('Runtime Comparison (N=64)', fontsize=12)
    axes[0].tick_params(axis='x', rotation=20)

    axes[1].bar(labels, errs, color=colors)
    axes[1].set_yscale('log')
    axes[1].set_ylabel('Absolute error vs. Geske', fontsize=11)
    axes[1].set_title('Accuracy Comparison (N=64)', fontsize=12)
    axes[1].tick_params(axis='x', rotation=20)

    plt.tight_layout()
    path = os.path.join(save_dir, 'exp1_runtime_accuracy.png')
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"[Saved] {path}")


# ============================================================
# Save results to RESULTS.md
# ============================================================
def save_results(conv_rows: list, runtime_rows: list, results_dir: str) -> None:
    md_path = os.path.join(results_dir, 'RESULTS.md')
    mode = 'a' if os.path.exists(md_path) else 'w'
    with open(md_path, mode) as f:
        f.write("\n\n## Experiment 1: Two-Stage Call-on-Call COS Validation\n\n")
        f.write(f"**Contract**: S0={S0}, K1={K1}, K2={K2}, T1={T1}, T2={T2}\n")
        f.write(f"**Model**: GBM, r={r}, sigma={sigma}\n")
        f.write(f"**Geske benchmark**: {GESKE_REF}\n\n")

        f.write("### Convergence Table\n\n")
        f.write("| N | COS Price | Abs Error |\n")
        f.write("|---|-----------|-----------|\n")
        for row in conv_rows:
            f.write(f"| {row['N']} | {row['price']:.9f} | {row['error']:.4e} |\n")

        f.write("\n### Runtime and Accuracy Table (N=64)\n\n")
        f.write("| Method | Nq | Price | Abs Error | CPU (s) |\n")
        f.write("|--------|-----|-------|-----------|----------|\n")
        for row in runtime_rows:
            nq_str = str(row['nq']) if row['nq'] is not None else '—'
            f.write(f"| {row['method']} | {nq_str} | {row['price']:.9f}"
                    f" | {row['error']:.4e} | {row['cpu']:.4e} |\n")

    print(f"[Saved] {md_path}")


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    results_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Compute and print Geske benchmark
    geske_price = geske_call_on_call(S0, K1, K2, T1, T2, r, sigma)
    print(f"\nGeske closed-form price: {geske_price:.9f}")
    print(f"Reference value:         {GESKE_REF:.9f}")
    print(f"Deviation:               {abs(geske_price - GESKE_REF):.4e}")

    conv_rows = run_convergence_table()
    runtime_rows = run_analytic_vs_quadrature(N=64)

    make_convergence_plot(conv_rows, results_dir)
    make_runtime_plot(runtime_rows, results_dir)
    save_results(conv_rows, runtime_rows, results_dir)

    # Validate boundary residuals
    print("\n--- Exercise boundary residuals ---")
    for N in [64, 128]:
        _, x_star, residual, _, _ = price_two_stage_cos(N)
        print(f"N={N}: x_star={x_star:.8f}, residual={residual:.4e}")

    print("\n[Experiment 1 complete]")
