# AGENTS.md — Repository Knowledge Base

## Repository Purpose
Implements the analytic recursive COS (Fourier-cosine) method for pricing multi-stage
compound options (call-on-call) under Black-Scholes, Merton jump-diffusion, and
Q-Hawkes (compound Hawkes) dynamics.

## Directory Structure
```
src/                  Core modules
  characteristic_functions.py  CFs for GBM, Merton, Q-Hawkes; cumulant helpers
  cos_payoff.py                Analytic vanilla call COS coefficients (chi/psi)
  compound_cos.py              COS interval construction, outer coefficients, pricing
  benchmarks.py                Geske closed-form, quadrature-COS comparator
exp/
  exp_1.py   BS two-stage call-on-call: COS convergence + analytic-vs-quadrature
  exp_2.py   Two-stage pharma R&D under GBM / Merton / Q-Hawkes
  exp_3.py   Five-stage pharma R&D (GBM early stages, final-stage model choice)
tests/       56 pytest tests (unit + integration)
results/     PNG plots + RESULTS.md (auto-updated by exp scripts)
```

## Key Implementation Decisions

### COS Method
- **Prime weighting**: k=0 term gets weight 1/2 in all COS sums.
- **Truncation intervals**: forward cumulant propagation from [x0, x0]; L=10.
- **Analytic outer coefficients**: closed-form integrals via chi/psi building blocks
  (Appendix A/B of the paper) — no quadrature in the production recursion path.
- **Exercise boundary**: `scipy.optimize.brentq` with tol=1e-12; bracket is
  enlarged automatically until a sign change is found.

### Q-Hawkes Characteristic Function (Critical Fix)
The correct affine Hawkes ODE coefficient is **c(v) = α·ψ_Y(v) − β**,
**not** α·(ψ_Y(v)−1) − β. Using the wrong formula gives E[N(τ)] ≈ 0.48
instead of the correct ≈ 1.20.

Closed-form solution to the affine ODE B′(s) = (α·ψ_Y−β)·B + (ψ_Y−1):
```
c = α*ψ_Y(v) - β
B_M(τ) = (ψ_Y-1)/c * (exp(c*τ)-1)
A_M(τ) = λ*·(ψ_Y-1)·τ + λ*·α·ψ_Y·(ψ_Y-1)/c² * (exp(c*τ)-1-c*τ)
```

At v=0: c(0)=α−β<0, B_M=0, A_M=0 → CF(0)=1 ✓.  
For real v: Re(c) ≤ α−β < 0, so exp(c·τ) is always bounded ✓.

### Q-Hawkes Cumulant Numerical Differentiation (Critical Fix)
- **c1**: Use `Im[log_cf(h)] / h` with **real** h. The complex-step formula
  `Im[log_cf(i·h)] / h` gives 0 for all h because the Laplace transform is real-valued.
- **c4**: Use step h=1e-3, **not** h=1e-5. At h=1e-5 the 5-point 4th-difference
  numerator is ~c4·h⁴~1e-20, below float64 machine epsilon, causing catastrophic
  cancellation (observed: c4=−155431 instead of ~0.075).

### Merton Cumulants
Analytic formulas (uncompensated jump specification):
```
c1 = (μ - 0.5σ² + λ·μ_J)·τ
c2 = (σ² + λ·(σ_J² + μ_J²))·τ
c4 = λ·(3σ_J⁴ + 6μ_J²σ_J² + μ_J⁴)·τ
```

## Benchmark Values (Paper)
| Experiment | Case | Expected Price |
|-----------|------|---------------|
| Exp 1 (BS) | N=32 | 20.921940671 |
| Exp 1 (BS) | N=64 | 24.944708625 |
| Exp 1 (BS) | N≥128 | 24.944697282 (Geske) |
| Exp 2 | GBM | 15.44 |
| Exp 2 | Merton+ | 45.57 |
| Exp 2 | Merton− | 7.70 |
| Exp 2 | Q-Hawkes+ | 47.30 (affine CF gives 47.10, ~0.4% below) |
| Exp 2 | Q-Hawkes− | 7.86 |
| Exp 3 | GBM | 0.678 |
| Exp 3 | Merton+ | 6.751 |
| Exp 3 | Merton− | 0.135 |
| Exp 3 | Q-Hawkes+ | 6.937 (affine gives 6.931) |
| Exp 3 | Q-Hawkes− | 0.138 |

## Tests
- **56 tests** across 4 files; run with `pytest tests/ -v`.
- Boundary residual threshold relaxed to 5e-10 (N=32 coarser trig sum gives ~1.6e-10).
- Q-Hawkes tests verify CF(0)=1, |CF|≤1, c2>0, stationarity assertion.

## Running Experiments
```bash
python exp/exp_1.py   # ~30s
python exp/exp_2.py   # ~30s
python exp/exp_3.py   # ~60s
pytest tests/ -v       # ~50s
```
Results (plots + RESULTS.md) are written to `results/`.
