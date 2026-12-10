# Goal-Oriented Adaptive Resolvent Computation

**Reproducible research prototype — version 0.2.0**  
**Author:** Olaf Bochmann  
**Date:** 9 December 2026

This repository contains a sparse, frequency-dependent solver prototype for
the input-output transfer operator

$$
H(z)=C(zI-A)^{-1}B+D,
$$

without explicitly forming the state-space resolvent. Its focus is the integration of a frequency-shared reduced model, online residual-correction enrichment, output-oriented transfer-error monitoring, and mixed-precision shifted solves with high-precision residual checks.

> **Research status:** this is a reproducible prototype and benchmark study, not a claim that the underlying Krylov, model-reduction, dual-indicator, or mixed-precision techniques are new. Algorithmic novelty and general superiority have not been established.

## What is included

- `src/sparse_frequency_resolvent/adaptive_resolvent.py` — matrix-free primal/adjoint shifted solves, FP64 and complex64 iterative refinement, a condition-surrogate precision selector, conditional residual bounds, and online block-basis enrichment.
- `src/sparse_frequency_resolvent/benchmark_models.py` — deterministic synthetic dissipative non-normal chain model.
- `src/sparse_frequency_resolvent/run_final_experiment.py` — full numerical study, direct FP64 reference, validation grids, small high-precision reference, and figures/CSV/JSON outputs.
- `src/sparse_frequency_resolvent/repeat_timing_benchmark_matched.py` — five-run matched-workload timing comparison.
- `src/sparse_frequency_resolvent/high_precision_reference.py` — `mpmath` reference calculation for a reduced-size problem.
- `src/sparse_frequency_resolvent/verified_resolvent_bounds.py` — new outward-rounded approximate-inverse and Hermitian-part certificates for frequency-dependent lower bounds.
- `examples/verify_demo.py` — reproducible 5,000-state sparse frequency-bound example.
- `examples/validate_with_mpmath.py` — independent 90-digit validation of 60 small complex matrices.
- `examples/plot_frequency_certificates.py` — plot of certified intervals against a small dense SVD reference.
- `data/frequency_bound_demo_n5000.json` — 80-digit verification output for the 5,000-state chain.
- `data/mpmath_validation.json` — 60-matrix high-precision spot-check record.
- `paper/verified_bounds/` — mathematical note (PDF and LaTeX) for the new verifier.
- `tests/` — 24 automated tests (11 original solver tests and 13 verified-bound tests).
- `data/n5000/` — numerical results, raw timing records and CSV data for the 5,000-state experiment.
- `data/figures/` — gain, enrichment and timing plots.
- `paper/final_research_contribution.pdf` and `.tex` — research report and editable source.
- `legacy/` — selected files and metadata from the preceding independent/GCROT prototype, retained for provenance.
- `ENVIRONMENT.md` — versions and compute environment for the recorded timing run.

## Main result

The primary benchmark is a deterministic 5,000-state sparse upper-bidiagonal non-normal chain

$$
A=-4I+3S,
$$

where `S` is the first-superdiagonal shift. The matrix has 9,999 nonzeros, three input channels and three output channels. The input/output channels are separated along the chain. For imaginary-axis frequencies, the Hermitian part of `zI-A` has the analytic lower bound `beta = damping - coupling = 1`.

The training grid is `{0, 0.5, 1, 2, 4}` and the validation grid contains 21 points on `[0, 4]`. The target relative transfer-gain error is `1e-6` and the target shifted-solve residual is `1e-11`.

### Five-run matched-workload timing

The independent FP64 baseline solves the 22 unique frequencies in the union of the training and validation grids once. The adaptive methods include both training and validation-refinement phases. All shifted solves use the same configured target relative residual.

| Method | Median | Range | Relative speedup |
|---|---:|---:|---:|
| Independent FP64, 22 frequencies | 1.999 s | 1.841–2.048 s | 1.00× |
| Adaptive FP64, training + validation | 1.239 s | 1.143–1.343 s | 1.61× |
| Adaptive automatic precision, training + validation | 1.044 s | 0.946–1.073 s | 1.91× |

These wall times are from one container environment with three CPUs visible to the process. They are descriptive, not portable performance claims. No GPU was used.

### Work and accuracy

- The adaptive reduced basis reaches dimension 42.
- Adaptive FP64 uses 42 basis-generation products plus 2,666 high-precision operator products: 2,708 counted products versus 4,040 for the independent FP64 baseline, approximately 33.0% fewer in this benchmark.
- Automatic precision uses 42 basis-generation products, 2,749 complex64 products and 186 complex128 products. Products at different precisions should not be treated as equal-cost work. The high-precision product count is reduced by approximately 95.4% relative to the direct baseline, with the additional low-precision products.
- Maximum observed relative gain difference from the independent FP64 reference is approximately `2.261e-10`.
- Maximum reported relative conditional bound on the reused validation grid is approximately `4.132e-7`, below the `1e-6` target.
- The reduced-size 36-state `mpmath` reference at 50 and 70 decimal digits agrees to a maximum absolute difference of approximately `4.0e-51`. This high-precision calculation is not a reference for the 5,000-state system.
- The condition-surrogate policy selects mixed precision on the benign chain and falls back to FP64 on a separate near-boundary probe.

See `data/results/n5000/research_summary.json` and `data/results/n5000/timing_matched_workload.json` for machine-readable details.

## Mathematical error monitoring

For an approximate state response $\widehat X$, define

$$
F=B-(zI-A)\widehat X.
$$

Then

$$
H(z)-\widehat H(z)=C(zI-A)^{-1}F.
$$

If a positive lower bound $\beta \leq \sigma_{\min}(zI-A)$ is available, then

$$
\|H-\widehat H\|_2\leq \frac{\|C\|_2\|F\|_F}{\beta}.
$$

If an approximate correction $\widetilde{\Delta X}$ has residual

$$
G=F-(zI-A)\widetilde{\Delta X},
$$

then a sharper conditional bound is

$$
\|H-\widehat H\|_2\leq
\|C\widetilde{\Delta X}\|_2+
\frac{\|C\|_2\|G\|_F}{\beta}.
$$

The code converts an absolute singular-value error bound $\epsilon$ to a bound relative to the unknown true gain using $\epsilon / (\widehat{\gamma} - \epsilon)$, provided $\epsilon < \widehat{\gamma}$.

**Important distinction:** the original adaptive sweep in `src/sparse_frequency_resolvent/adaptive_resolvent.py` still uses conditional floating-point residual/Gershgorin estimates; those are not machine-verified certificates. Version 0.2 adds a separate module, `src/sparse_frequency_resolvent/verified_resolvent_bounds.py`, which computes explicit outward-rounded lower bounds for the shifted smallest singular value. The new module's guarantees and limitations are documented in `paper/verified_bounds/frequency_dependent_lower_bounds.pdf`. Do not conflate the original solver's conditional estimates with the new module's verified certificates.

The dual-weighted scalar is also reported as a directional diagnostic. It is not a bound on the full transfer-operator norm and is not the current stopping criterion; the stopping criterion uses the output-oriented transfer norm estimate.

## Installation and tests

Python 3.10 or later is required.

```bash
python -m pip install -e ".[test]"
python -m pytest -q tests
```

The current test record is **24 passed** (11 original solver tests and 13 verified-bound tests).

## Reproduce the main experiment

From the repository root:

```bash
sparse-frequency-resolvent \
  --n 5000 --channels 3 --damping 4 --coupling 3 \
  --separation 30 --gain-tolerance 1e-6 \
  --solve-rtol 1e-11 --output data/results/n5000/recomputed
```

This produces a fresh experiment summary, frequency CSVs, plots and a high-precision small reference in `data/results/n5000/recomputed/`.

To repeat the matched-workload timings (five repetitions):

```bash
sparse-frequency-resolvent-timings
```

This updates `data/results/n5000/timing_matched_workload.json`.

## Related work and novelty boundary

The following prior work is directly relevant to the components used here:

- Druskin and Simoncini, *Adaptive rational Krylov subspaces for large-scale dynamical systems*, 2011, [DOI 10.1016/j.sysconle.2011.04.013](https://doi.org/10.1016/j.sysconle.2011.04.013).
- Römer et al., *An adaptive sparse grid rational Arnoldi method for uncertainty quantification of dynamical systems in the frequency domain*, 2021, [DOI 10.1002/nme.6761](https://doi.org/10.1002/nme.6761).
- Buttari, Liu, Mary and Vieublé, *Mixed precision strategies for preconditioned GMRES: a comprehensive analysis*, published 30 November 2026, [DOI 10.1093/imanum/drag071](https://doi.org/10.1093/imanum/drag071).
- S. M. Rump, *Verified Error Bounds for Sparse Systems Part I: The Splitting of a Matrix into Two Factors*, SIAM Journal on Matrix Analysis and Applications, 47(4), 1739--1784, 2026, [DOI 10.1137/25M1722573](https://doi.org/10.1137/25M1722573). The current module does not implement Rump's factor-splitting algorithm; it provides an independently auditable approximate-inverse certificate and an adapter for external verified anchor bounds.

These sources establish that adaptive Krylov reduction, dual error indicators in frequency sweeps and mixed-precision GMRES are active and established topics. The archive makes no first-of-kind claim. A publication would require stronger comparison with established rational-Arnoldi/model-reduction implementations, verified error control, and validation on physically grounded models.

## License status

This project is licensed under the [MIT License](LICENSE). Third-party dependencies remain subject to their own licenses.
