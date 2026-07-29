"""
Experiment 2: Two-Stage Pharmaceutical R&D Compound Option.

Prices a two-stage real option under:
  Case A: GBM on both stages
  Case B: GBM outer stage, Merton (positive jumps) inner stage
  Case C: GBM outer stage, Merton (negative jumps) inner stage
  Case D: GBM outer stage, Q-Hawkes (positive jumps) inner stage
  Case E: GBM outer stage, Q-Hawkes (negative jumps) inner stage

Contract parameters:
  S0=150, K1=58.37, K2=197.22, T1=5, T2=9
  mu=0.05, rho=0.10, sigma=0.25
"""
from __future__ import annotations

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from characteristic_functions import (
    cf_gbm, cf_merton, cf_qhawkes,
    cumulants_gbm, cumulants_merton, cumulants_qhawkes_numerical,
)
from cos_payoff import vanilla_call_cos_coeffs
from compound_cos import (
    build_cos_intervals,
    build_inner_trig_coeffs,
    find_exercise_boundary,
    analytic_outer_coeffs_vectorised as analytic_outer_coeffs,
    outer_cos_price,
    v_inner_cos,
)

# ============================================================
# Contract and common model parameters
# ============================================================
S0 = 150.0
K1 = 58.37
K2 = 197.22
T1 = 5.0
T2 = 9.0
mu = 0.05
rho = 0.10
sigma = 0.25
N = 1024      # COS terms (converged level)
L = 10.0      # truncation multiplier

# Merton clinical-stage parameters
LAM_MERTON = 0.30
SIGMA_J_MERTON = 0.25
# mu_J_MERTON = ±0.25

# Q-Hawkes clinical-stage parameters (matched expected jump count)
LAM_STAR_QHAWKES = 0.274
ALPHA_QHAWKES = 0.20
BETA_QHAWKES = 2.0
SIGMA_J_QHAWKES = 0.25
# mu_J_QHAWKES = ±0.25

# Expected benchmark values from the paper
BENCHMARKS = {
    'GBM': 15.44,
    'Merton+': 45.57,
    'Merton-': 7.70,
    'QHawkes+': 47.30,
    'QHawkes-': 7.86,
}


def price_two_stage(cf_stage2_fn, cums_stage2, case_label: str,
                    N: int = N, L: float = L) -> dict:
    """
    Price the two-stage compound option for a given inner-stage model.

    Stage 1 (outer): [0, T1] GBM
    Stage 2 (inner): [T1, T2] with model specified by cf_stage2_fn

    Parameters
    ----------
    cf_stage2_fn : callable
        CF for the inner stage increment: u -> phi(u).
    cums_stage2 : (c1, c2, c4)
        Cumulants for the inner stage.
    case_label : str
        Descriptive label for printing.
    N : int
        COS terms.
    L : float
        Truncation multiplier.

    Returns
    -------
    dict with keys: label, price, x_star, residual
    """
    x0 = np.log(S0)
    tau1 = T1
    tau2 = T2 - T1

    c1_1, c2_1, c4_1 = cumulants_gbm(tau1, mu, sigma)
    c1_2, c2_2, c4_2 = cums_stage2

    intervals = build_cos_intervals(
        x0, [(c1_1, c2_1, c4_1), (c1_2, c2_2, c4_2)], L=L
    )
    (a1, b1), (a2, b2) = intervals

    # Inner: terminal European call on [a2, b2]
    H_inner = vanilla_call_cos_coeffs(K2, a2, b2, N)
    disc_inner = np.exp(-rho * tau2)
    omega, A, B = build_inner_trig_coeffs(H_inner, cf_stage2_fn, disc_inner, a2, b2)

    # Exercise boundary at T1
    x_star, residual = find_exercise_boundary(K1, omega, A, B, a2, b1, a1)

    # Outer payoff coefficients (analytic)
    H_out = analytic_outer_coeffs(K1, x_star, omega, A, B, a2, a1, b1, N)

    # Time-0 price
    cf_stage1 = lambda u: cf_gbm(u, tau1, mu, sigma)
    disc_outer = np.exp(-rho * tau1)
    price = outer_cos_price(x0, H_out, cf_stage1, disc_outer, a1, b1)

    print(f"  {case_label:<28}: price={price:10.4f}, x_star={x_star:.5f}, "
          f"residual={residual:.2e}")
    return {'label': case_label, 'price': price, 'x_star': x_star,
            'residual': residual}


def verify_matched_jump_counts(tau: float = 4.0) -> None:
    """
    Verify that Merton and Q-Hawkes have approximately matched expected jump counts.

    For Merton: E[N(tau)] = lambda * tau
    For Q-Hawkes (q0=0 = baseline start): E[N(tau)] = lambda* * tau / (1 - alpha/beta)
    """
    merton_count = LAM_MERTON * tau
    rho_hawkes = ALPHA_QHAWKES / BETA_QHAWKES
    hawkes_count = LAM_STAR_QHAWKES * tau / (1 - rho_hawkes)

    print("\n--- Expected Jump Count Validation ---")
    print(f"  Merton:   lambda * tau = {LAM_MERTON} * {tau} = {merton_count:.4f}")
    print(f"  Q-Hawkes: lambda* * tau / (1 - alpha/beta) = "
          f"{LAM_STAR_QHAWKES} * {tau} / {1-rho_hawkes:.4f} = {hawkes_count:.4f}")
    print(f"  Match: {abs(merton_count - hawkes_count):.4f} difference")


def run_all_cases() -> list:
    tau2 = T2 - T1

    print("\n" + "=" * 65)
    print("Exp 2: Two-Stage Pharmaceutical R&D Real Option")
    print(f"N={N}, S0={S0}, K1={K1}, K2={K2}, T1={T1}, T2={T2}")
    print(f"mu={mu}, rho={rho}, sigma={sigma}, L={L}")
    print("=" * 65)

    results = []

    # Case A: GBM on both stages
    cf_A = lambda u: cf_gbm(u, tau2, mu, sigma)
    cums_A = cumulants_gbm(tau2, mu, sigma)
    results.append(price_two_stage(cf_A, cums_A, 'Case A: GBM'))

    # Case B: Merton positive jumps
    mu_J_pos = 0.25
    cf_B = lambda u: cf_merton(u, tau2, mu, sigma,
                                LAM_MERTON, mu_J_pos, SIGMA_J_MERTON)
    cums_B = cumulants_merton(tau2, mu, sigma, LAM_MERTON, mu_J_pos, SIGMA_J_MERTON)
    results.append(price_two_stage(cf_B, cums_B, 'Case B: Merton mu_J=+0.25'))

    # Case C: Merton negative jumps
    mu_J_neg = -0.25
    cf_C = lambda u: cf_merton(u, tau2, mu, sigma,
                                LAM_MERTON, mu_J_neg, SIGMA_J_MERTON)
    cums_C = cumulants_merton(tau2, mu, sigma, LAM_MERTON, mu_J_neg, SIGMA_J_MERTON)
    results.append(price_two_stage(cf_C, cums_C, 'Case C: Merton mu_J=-0.25'))

    # Case D: Q-Hawkes positive jumps
    cf_D = lambda u: cf_qhawkes(u, tau2, mu, sigma,
                                 LAM_STAR_QHAWKES, ALPHA_QHAWKES, BETA_QHAWKES,
                                 mu_J_pos, SIGMA_J_QHAWKES, q0=0.0)
    cums_D = cumulants_qhawkes_numerical(
        tau2, mu, sigma, LAM_STAR_QHAWKES, ALPHA_QHAWKES, BETA_QHAWKES,
        mu_J_pos, SIGMA_J_QHAWKES, q0=0.0
    )
    results.append(price_two_stage(cf_D, cums_D, 'Case D: Q-Hawkes mu_J=+0.25'))

    # Case E: Q-Hawkes negative jumps
    cf_E = lambda u: cf_qhawkes(u, tau2, mu, sigma,
                                 LAM_STAR_QHAWKES, ALPHA_QHAWKES, BETA_QHAWKES,
                                 mu_J_neg, SIGMA_J_QHAWKES, q0=0.0)
    cums_E = cumulants_qhawkes_numerical(
        tau2, mu, sigma, LAM_STAR_QHAWKES, ALPHA_QHAWKES, BETA_QHAWKES,
        mu_J_neg, SIGMA_J_QHAWKES, q0=0.0
    )
    results.append(price_two_stage(cf_E, cums_E, 'Case E: Q-Hawkes mu_J=-0.25'))

    return results


def print_comparison_table(results: list) -> None:
    bench_list = [
        BENCHMARKS['GBM'],
        BENCHMARKS['Merton+'],
        BENCHMARKS['Merton-'],
        BENCHMARKS['QHawkes+'],
        BENCHMARKS['QHawkes-'],
    ]
    print("\n" + "=" * 65)
    print("Model Comparison Table")
    print(f"{'Case':<32} {'Price':>10} {'Benchmark':>10} {'|Diff|':>10}")
    print("-" * 65)
    for r, b in zip(results, bench_list):
        diff = abs(r['price'] - b)
        print(f"{r['label']:<32} {r['price']:>10.4f} {b:>10.2f} {diff:>10.4f}")

    # Check orderings
    prices = [r['price'] for r in results]
    print("\n--- Ordering checks ---")
    print(f"  Positive jumps > GBM:  Merton+ > GBM = {prices[1] > prices[0]}")
    print(f"  GBM > Negative jumps:  GBM > Merton- = {prices[0] > prices[2]}")
    print(f"  Q-Hawkes+ > Merton+:   {prices[3] > prices[1]}")
    print(f"  Q-Hawkes- > Merton-:   {prices[4] > prices[2]}")


def make_barplot(results: list, save_dir: str) -> None:
    labels = [r['label'].replace('Case ', '').replace(': ', '\n') for r in results]
    prices = [r['price'] for r in results]
    bench_list = list(BENCHMARKS.values())

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, prices, width, label='COS (N=1024)',
                   color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + width / 2, bench_list, width, label='Benchmark',
                   color='coral', alpha=0.85)

    ax.set_ylabel('Option Value', fontsize=12)
    ax.set_title('Exp 2: Two-Stage Pharma R&D Real Option', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, 'exp2_model_comparison.png')
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"\n[Saved] {path}")


def save_results(results: list, results_dir: str) -> None:
    md_path = os.path.join(results_dir, 'RESULTS.md')
    mode = 'a' if os.path.exists(md_path) else 'w'
    bench_list = [
        BENCHMARKS['GBM'],
        BENCHMARKS['Merton+'],
        BENCHMARKS['Merton-'],
        BENCHMARKS['QHawkes+'],
        BENCHMARKS['QHawkes-'],
    ]
    with open(md_path, mode) as f:
        f.write("\n\n## Experiment 2: Two-Stage Pharmaceutical R&D Real Option\n\n")
        f.write(f"**Contract**: S0={S0}, K1={K1}, K2={K2}, T1={T1}, T2={T2}\n")
        f.write(f"**Parameters**: mu={mu}, rho={rho}, sigma={sigma}, N={N}\n\n")
        f.write("### Model Comparison Table\n\n")
        f.write("| Case | Price | Benchmark | |Diff| |\n")
        f.write("|------|-------|-----------|-------|\n")
        for r, b in zip(results, bench_list):
            diff = abs(r['price'] - b)
            f.write(f"| {r['label']} | {r['price']:.4f} | {b:.2f} | {diff:.4f} |\n")
    print(f"[Saved] {md_path}")


if __name__ == '__main__':
    results_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(results_dir, exist_ok=True)

    verify_matched_jump_counts(tau=T2 - T1)
    results = run_all_cases()
    print_comparison_table(results)
    make_barplot(results, results_dir)
    save_results(results, results_dir)

    print("\n[Experiment 2 complete]")
