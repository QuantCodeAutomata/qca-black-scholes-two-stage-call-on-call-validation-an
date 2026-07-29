"""
Experiment 3: Multi-Stage Pharmaceutical R&D Real Option.

Prices a five-stage compound option with four intermediate continuation
decisions and a final commercialization payoff.

Decision dates: T1=1, T2=2, T3=3, T4=4, terminal T=5
Stage costs: K1=15, K2=20, K3=30, K4=45, terminal K_term=190

Cases:
  A: All-GBM
  B: GBM stages 1-4, Merton (mu_J=+0.35) final stage
  C: GBM stages 1-4, Merton (mu_J=-0.35) final stage
  D: GBM stages 1-4, Q-Hawkes (mu_J=+0.35) final stage
  E: GBM stages 1-4, Q-Hawkes (mu_J=-0.35) final stage

Target benchmarks: GBM 0.678, Merton+ 6.751, Merton- 0.135,
                   QHawkes+ 6.937, QHawkes- 0.138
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
# Contract and model parameters
# ============================================================
S0 = 150.0
mu = 0.05
rho = 0.10
sigma = 0.25
N = 1024
L = 10.0

# Decision dates and stage costs
DATES = [0, 1, 2, 3, 4, 5]   # T0=0, T1..T4=decision, T5=5 terminal
K_COSTS = [15.0, 20.0, 30.0, 45.0]   # K1..K4 at T1..T4
K_TERM = 190.0                          # terminal commercialization cost

# Merton final-stage (stage 5, [T4,T5]) parameters
LAM_MERTON = 0.60
SIGMA_J_MERTON = 0.25

# Q-Hawkes final-stage parameters
LAM_STAR_QHAWKES = 0.583
ALPHA_QHAWKES = 0.10
BETA_QHAWKES = 2.0
SIGMA_J_QHAWKES = 0.25

# Expected benchmarks
BENCHMARKS = {
    'GBM': 0.678,
    'Merton+': 6.751,
    'Merton-': 0.135,
    'QHawkes+': 6.937,
    'QHawkes-': 0.138,
}


def price_multistage(
    cf_final_fn,
    cums_final: tuple,
    case_label: str,
    N: int = N,
    L: float = L,
) -> dict:
    """
    Price the five-stage compound option via backward analytic COS induction.

    Stage order (backward from T5 to T0):
      Stage 5 [T4→T5]: final stage (model varies by case)
      Stage 4 [T3→T4]: GBM
      Stage 3 [T2→T3]: GBM
      Stage 2 [T1→T2]: GBM
      Stage 1 [T0→T1]: GBM (outermost)

    Parameters
    ----------
    cf_final_fn : callable
        CF for final stage [T4→T5]: u -> phi(u).
    cums_final : (c1, c2, c4)
        Cumulants for the final stage.
    case_label : str
        Label for printing.

    Returns
    -------
    dict with price and boundary/residual info.
    """
    x0 = np.log(S0)
    n_stages = 5  # T0→T1→T2→T3→T4→T5

    # Build cumulants per stage (stages 1..4 are GBM with tau=1)
    tau_gbm = 1.0
    cums_gbm_stage = cumulants_gbm(tau_gbm, mu, sigma)

    stage_cumulants = [cums_gbm_stage] * 4 + [cums_final]  # 5 stages

    # Build truncation intervals by forward propagation
    intervals = build_cos_intervals(x0, stage_cumulants, L=L)
    # intervals[i] = (a_{i+1}, b_{i+1}), i=0..4

    # ---- Step 1: Terminal payoff coefficients at T5 ----
    a5, b5 = intervals[4]
    H_curr = vanilla_call_cos_coeffs(K_TERM, a5, b5, N)

    boundaries = []  # x_star at T4, T3, T2, T1 (backward)
    residuals = []

    # ---- Steps 2–5: Backward recursion from stage 5 to stage 1 ----
    # stage_idx goes 4, 3, 2, 1 (0-indexed from the intervals list)
    for stage_idx in range(3, -1, -1):
        # Current stage is stage_idx+1 (1-indexed: 4, 3, 2, 1)
        a_next, b_next = intervals[stage_idx + 1]  # inner interval
        a_curr, b_curr = intervals[stage_idx]       # outer interval

        tau_stage = DATES[stage_idx + 2] - DATES[stage_idx + 1]

        # Select CF for this stage
        if stage_idx == 3:
            # Final stage (4→5): use provided cf_final_fn
            cf_stage = cf_final_fn
        else:
            # Earlier stages: GBM
            cf_stage = lambda u, t=tau_stage: cf_gbm(u, t, mu, sigma)

        disc = np.exp(-rho * tau_stage)
        omega, A, B = build_inner_trig_coeffs(
            H_curr, cf_stage, disc, a_next, b_next
        )

        # Exercise boundary at this decision date
        K_cost = K_COSTS[stage_idx]  # K4, K3, K2, K1
        x_star, residual = find_exercise_boundary(
            K_cost, omega, A, B, a_next, b_curr, a_curr
        )
        boundaries.append(x_star)
        residuals.append(residual)

        # Outer payoff coefficients (analytic)
        H_curr = analytic_outer_coeffs(
            K_cost, x_star, omega, A, B, a_next, a_curr, b_curr, N
        )

    # ---- Step 6: Time-0 price via GBM outer stage ----
    a1, b1 = intervals[0]
    cf_stage1 = lambda u: cf_gbm(u, DATES[1] - DATES[0], mu, sigma)
    disc_outer = np.exp(-rho * (DATES[1] - DATES[0]))
    price = outer_cos_price(x0, H_curr, cf_stage1, disc_outer, a1, b1)

    max_residual = max(residuals)
    print(f"  {case_label:<30}: price={price:10.4f}, max_res={max_residual:.2e}")

    return {
        'label': case_label,
        'price': price,
        'boundaries': boundaries,
        'residuals': residuals,
        'max_residual': max_residual,
    }


def verify_matched_jump_counts(tau: float = 1.0) -> None:
    """Verify Merton and Q-Hawkes have matched expected jump counts for [T4, T5]."""
    merton_count = LAM_MERTON * tau
    rho_hawkes = ALPHA_QHAWKES / BETA_QHAWKES
    hawkes_count = LAM_STAR_QHAWKES * tau / (1 - rho_hawkes)
    print("\n--- Expected Jump Count Validation (final stage tau=1) ---")
    print(f"  Merton:   {LAM_MERTON} * {tau} = {merton_count:.4f}")
    print(f"  Q-Hawkes: {LAM_STAR_QHAWKES} / {1-rho_hawkes:.4f} = {hawkes_count:.4f}")
    print(f"  Difference: {abs(merton_count - hawkes_count):.5f}")


def run_all_cases() -> list:
    tau_final = DATES[5] - DATES[4]  # = 1

    print("\n" + "=" * 70)
    print("Exp 3: Multi-Stage Pharmaceutical R&D Real Option (5 stages)")
    print(f"N={N}, S0={S0}, K_term={K_TERM}, mu={mu}, rho={rho}, sigma={sigma}")
    print(f"Stage costs: {K_COSTS}")
    print("=" * 70)

    results = []

    # Case A: All GBM
    cf_A = lambda u: cf_gbm(u, tau_final, mu, sigma)
    cums_A = cumulants_gbm(tau_final, mu, sigma)
    results.append(price_multistage(cf_A, cums_A, 'Case A: All GBM'))

    # Case B: Merton positive final stage
    mu_J_pos = 0.35
    cf_B = lambda u: cf_merton(u, tau_final, mu, sigma,
                                LAM_MERTON, mu_J_pos, SIGMA_J_MERTON)
    cums_B = cumulants_merton(tau_final, mu, sigma, LAM_MERTON, mu_J_pos, SIGMA_J_MERTON)
    results.append(price_multistage(cf_B, cums_B, 'Case B: Merton mu_J=+0.35'))

    # Case C: Merton negative final stage
    mu_J_neg = -0.35
    cf_C = lambda u: cf_merton(u, tau_final, mu, sigma,
                                LAM_MERTON, mu_J_neg, SIGMA_J_MERTON)
    cums_C = cumulants_merton(tau_final, mu, sigma, LAM_MERTON, mu_J_neg, SIGMA_J_MERTON)
    results.append(price_multistage(cf_C, cums_C, 'Case C: Merton mu_J=-0.35'))

    # Case D: Q-Hawkes positive final stage
    cf_D = lambda u: cf_qhawkes(u, tau_final, mu, sigma,
                                 LAM_STAR_QHAWKES, ALPHA_QHAWKES, BETA_QHAWKES,
                                 mu_J_pos, SIGMA_J_QHAWKES, q0=0.0)
    cums_D = cumulants_qhawkes_numerical(
        tau_final, mu, sigma, LAM_STAR_QHAWKES, ALPHA_QHAWKES, BETA_QHAWKES,
        mu_J_pos, SIGMA_J_QHAWKES, q0=0.0
    )
    results.append(price_multistage(cf_D, cums_D, 'Case D: Q-Hawkes mu_J=+0.35'))

    # Case E: Q-Hawkes negative final stage
    cf_E = lambda u: cf_qhawkes(u, tau_final, mu, sigma,
                                 LAM_STAR_QHAWKES, ALPHA_QHAWKES, BETA_QHAWKES,
                                 mu_J_neg, SIGMA_J_QHAWKES, q0=0.0)
    cums_E = cumulants_qhawkes_numerical(
        tau_final, mu, sigma, LAM_STAR_QHAWKES, ALPHA_QHAWKES, BETA_QHAWKES,
        mu_J_neg, SIGMA_J_QHAWKES, q0=0.0
    )
    results.append(price_multistage(cf_E, cums_E, 'Case E: Q-Hawkes mu_J=-0.35'))

    return results


def print_comparison_table(results: list) -> None:
    bench_list = list(BENCHMARKS.values())
    print("\n" + "=" * 70)
    print("Multi-Stage Model Comparison Table")
    print(f"{'Case':<32} {'Price':>10} {'Benchmark':>10} {'|Diff|':>10}")
    print("-" * 70)
    for r, b in zip(results, bench_list):
        diff = abs(r['price'] - b)
        print(f"{r['label']:<32} {r['price']:>10.4f} {b:>10.3f} {diff:>10.4f}")

    prices = [r['price'] for r in results]
    print("\n--- Ordering checks ---")
    print(f"  Merton+ > GBM:     {prices[1] > prices[0]}")
    print(f"  GBM > Merton-:     {prices[0] > prices[2]}")
    print(f"  Q-Hawkes+ > GBM:   {prices[3] > prices[0]}")
    print(f"  GBM > Q-Hawkes-:   {prices[0] > prices[4]}")
    print(f"  Q-Hawkes+ > Merton+:  {prices[3] > prices[1]}")
    print(f"  Q-Hawkes- > Merton-:  {prices[4] > prices[2]}")


def make_barplot(results: list, save_dir: str) -> None:
    labels = [r['label'].replace('Case ', '').replace(': ', '\n') for r in results]
    prices = [r['price'] for r in results]
    bench_list = list(BENCHMARKS.values())

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, prices, width, label='COS (N=1024)',
           color='steelblue', alpha=0.85)
    ax.bar(x + width / 2, bench_list, width, label='Benchmark',
           color='coral', alpha=0.85)

    ax.set_ylabel('Option Value', fontsize=12)
    ax.set_title('Exp 3: Multi-Stage Pharma R&D Real Option (5 stages)', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, 'exp3_model_comparison.png')
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"\n[Saved] {path}")


def save_results(results: list, results_dir: str) -> None:
    md_path = os.path.join(results_dir, 'RESULTS.md')
    mode = 'a' if os.path.exists(md_path) else 'w'
    bench_list = list(BENCHMARKS.values())
    with open(md_path, mode) as f:
        f.write("\n\n## Experiment 3: Multi-Stage Pharmaceutical R&D Real Option\n\n")
        f.write(f"**Contract**: S0={S0}, K_costs={K_COSTS}, K_term={K_TERM}\n")
        f.write(f"**Dates**: {DATES}\n")
        f.write(f"**Parameters**: mu={mu}, rho={rho}, sigma={sigma}, N={N}\n\n")
        f.write("### Model Comparison Table\n\n")
        f.write("| Case | Price | Benchmark | |Diff| | Max Residual |\n")
        f.write("|------|-------|-----------|-------|-------------|\n")
        for r, b in zip(results, bench_list):
            diff = abs(r['price'] - b)
            f.write(f"| {r['label']} | {r['price']:.4f} | {b:.3f} | {diff:.4f}"
                    f" | {r['max_residual']:.2e} |\n")
    print(f"[Saved] {md_path}")


if __name__ == '__main__':
    results_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(results_dir, exist_ok=True)

    verify_matched_jump_counts(tau=DATES[5] - DATES[4])
    results = run_all_cases()
    print_comparison_table(results)
    make_barplot(results, results_dir)
    save_results(results, results_dir)

    print("\n[Experiment 3 complete]")
