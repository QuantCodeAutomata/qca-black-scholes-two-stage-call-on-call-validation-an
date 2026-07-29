# Black-Scholes Two-Stage Call-on-Call Validation and Analytic-vs-Quadrature COS Comparison

Implementation of the analytic recursive COS (Fourier-Cosine Series) method for pricing
multi-stage compound options under GBM, Merton jump-diffusion, and Q-Hawkes clustered-jump dynamics.

## Experiments

### Exp 1: Two-Stage Call-on-Call (Black-Scholes)
- Validates analytic outer COS coefficients against Geske's closed-form formula
- Studies convergence as N ∈ {32, 64, 128, 256}
- Compares analytic vs. quadrature-based outer coefficient construction
- Expected: N=64 error ~1.1e-5, N≥128 machine-precision agreement

### Exp 2: Two-Stage Pharmaceutical R&D Real Option
- GBM, Merton positive/negative jumps, Q-Hawkes positive/negative clustered jumps
- Clinical stage [T1,T2] uses alternative jump models; outer stage is always GBM
- Expected: GBM 15.44, Merton± 45.57/7.70, Q-Hawkes± 47.30/7.86

### Exp 3: Multi-Stage Pharmaceutical R&D Real Option (5 stages)
- Four intermediate continuation decisions with a final commercialization option
- All-GBM, Merton/Q-Hawkes on final stage only
- Expected: GBM 0.678, Merton± 6.751/0.135, Q-Hawkes± 6.937/0.138

## Repository Structure

```
├── data/              # (no empirical data required; all synthetic)
├── src/               # Core implementation
│   ├── characteristic_functions.py  # GBM, Merton, Q-Hawkes CFs and cumulants
│   ├── cos_payoff.py                # Analytic COS vanilla call coefficients
│   ├── compound_cos.py              # Recursive COS compound pricing
│   └── benchmarks.py               # Geske formula and quadrature comparator
├── exp/               # Experiment driver scripts
│   ├── exp_1.py       # Black-Scholes two-stage validation
│   ├── exp_2.py       # Two-stage pharma R&D
│   └── exp_3.py       # Multi-stage pharma R&D
├── tests/             # Pytest tests
│   ├── test_characteristic_functions.py
│   ├── test_cos_payoff.py
│   ├── test_compound_cos.py
│   └── test_experiments.py
└── results/
    ├── RESULTS.md     # Experiment summaries
    └── *.png          # Plots
```

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# Run experiments (populates results/)
python exp/exp_1.py
python exp/exp_2.py
python exp/exp_3.py
```

## Method

The analytic recursive COS method:
1. Defines log-state increments and their characteristic functions
2. Builds COS truncation intervals via forward cumulant propagation
3. Computes terminal payoff coefficients analytically (Fang-Oosterlee)
4. Propagates backward via closed-form outer coefficient integrals
5. Solves exercise boundaries using Brent's method
6. Prices via outer COS sum with prime weighting

No intermediate numerical quadrature is used in the production recursion.
