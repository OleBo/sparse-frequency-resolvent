# Sparse frequency-dependent resolvent solver

A reproducible research prototype for

$$
H(z)=C(zI-A)^{-1}B+D,
$$

with **no explicit formation of the resolvent**. The code applies both
$H(z)v$ and $H(z)^*w$ through sparse shifted solves, estimates the
leading singular triplet with a matrix-free Krylov SVD, monitors primal and
adjoint residuals, and compares independent GMRES solves against recycled
GCROT(m,k) solves over a frequency sweep.

## Relationship to the book

This research prototype grew from the computational direction of the
conceptual chapter “The Resolvent: From Interaction Networks to Spectral
Response,” associated with *Resolvent Geometry of Complex Systems*. The
book's public educational companion resources are available at the
[Spectral Methods companion site](https://olebo.github.io/Spectral-Methods/).
This repository is the standalone home for the solver, experiments, tests,
and numerical results.

## Contents

- `src/sparse_frequency_resolvent/resolvent_sparse.py`: solver, matrix-free transfer actions, Krylov SVD,
  residual monitoring, goal-oriented residual correction.
- `src/sparse_frequency_resolvent/benchmark_models.py`: deterministic sparse non-normal benchmark model.
- `src/sparse_frequency_resolvent/high_precision_reference.py`: reduced-size mpmath reference calculation.
- `src/sparse_frequency_resolvent/run_experiment.py`: full reproducible experiment and plots/CSVs/JSON.
- `tests/test_resolvent_sparse.py`, `tests/test_block_krylov.py`: mathematical and numerical tests.
- `src/sparse_frequency_resolvent/block_krylov.py`: frequency-shared block Arnoldi projection and reduced transfer actions.

## Install

```bash
python -m pip install -e .
```

## Run tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Run the experiment

```bash
sparse-frequency-resolvent
```

The default benchmark uses a sparse state matrix with 1,200 states and an
8-input/8-output transfer map, evaluated at 9 frequencies. It compares:

1. independent restarted GMRES solves at each frequency;
2. GCROT(m,k) with separate primal and adjoint recycle spaces retained across
   frequency shifts.

Both use the same Jacobi preconditioner, inner relative tolerance and outer
singular-value tolerance. The benchmark reports sparse matrix-vector counts,
Krylov work estimates, wall time, true shifted-system residuals and singular
triplet residuals. Wall-clock time is descriptive and hardware-dependent;
matvec counts and residuals are the more reproducible comparison.

The high-precision reference uses `mpmath` at 60 and 80 decimal digits on a
reduced 56-state instance. This is intentionally separate from the larger
sparse sweep: dense arbitrary-precision factorization is a verification tool,
not the scalable algorithm. The agreement between the two mpmath precisions
checks that the reference itself has stabilized.


## Measured default benchmark (9 December 2026)

The default 1,200-state synthetic benchmark has 7,185 nonzeros in `A`, 8
inputs, 8 outputs and 9 frequency samples. The following results were
recorded in the supplied environment; wall times are not portable.

| Method | Sparse operator products | Wall time | Maximum true shifted-system residual | Maximum relative gain difference vs. GMRES |
|---|---:|---:|---:|---:|
| Independent GMRES + matrix-free SVD | 9,305 | 2.095 s | 1.995e-10 | reference |
| GCROT(m,k) recycling | 10,432 | 6.595 s | 1.994e-10 | 8.14e-11 |
| Shared block Arnoldi, basis dimension 176, including validation/correction | 1,926 | 0.701 s | 1.967e-10 | 8.95e-7 |

For the selected block-Arnoldi execution path, this is about 4.83 times fewer
counted sparse products and about 2.99 times lower measured wall time than
the independent GMRES baseline. The gain discrepancy meets the requested
`1e-6` benchmark target. GCROT recycling did not improve this larger case; it
used more sparse products and more wall time. A smaller 420-state run is
provided in `data/results/n420/` and demonstrates that the relative performance of
GCROT can change with problem size and implementation conditions.

**Important qualification:** selecting basis dimension 176 took an additional
1.12 seconds in an offline sweep over candidate dimensions. That sweep used
the independent GMRES gains as the comparison reference. Its time is not
included in the 0.701-second selected-basis execution result, and its
operator-product count is not included in the 1,926 products. Therefore the
current experiment demonstrates an efficient *selected reduced-model
evaluation and validation path*, not yet a fully automatic, one-pass adaptive
algorithm that discovers its own basis dimension without a reference sweep.
Goal-oriented adaptive enrichment is the next algorithmic task.

A separate 56-state, 5-input/5-output calculation used `mpmath` LU solves at
60 and 80 decimal digits. The two references agreed to a maximum absolute
gain difference of `3.58e-60`; the FP64 GMRES results differed from the
80-digit reference by at most `8.62e-15` relative. This is a reduced-size
precision check, not a high-precision reference for the 1,200-state problem.

The full numerical tables are in `data/results/default/`; the report is available in
[paper/sparse_frequency_resolvent_method.pdf](paper/sparse_frequency_resolvent_method.pdf).

## Mathematical details

For the primal action, solve

$$
(zI-A)x=Bv,\qquad H(z)v=Cx+Dv.
$$

For the adjoint action, solve

$$
(\bar z I-A^*)q=C^*w,\qquad H(z)^*w=B^*q+D^*w.
$$

For an approximate block solution $\widehat X$, define

$$
F=B-(zI-A)\widehat X.
$$

Then

$$
H-\widehat H=C(zI-A)^{-1}F.
$$

The prototype estimates this output error by solving the correction systems
$(zI-A)\Delta X=F$ and measuring $\|C\Delta X\|_2$. This is a
goal-oriented a-posteriori estimator. It is not a mathematically verified
certificate unless errors in the correction solves are also bounded.

The dual-weighted indicator for candidate singular vectors $u,v$ uses

$$
M(z)^*y=C^*u,\qquad u^*(H-\widehat H)v=y^*Fv,
$$

when the adjoint equation is solved exactly. The program reports the adjoint
residual separately; the scalar is therefore treated as an estimator, not a
certified bound.

## Recycled Krylov detail

The recycled run uses SciPy's `gcrotmk`. Separate primal and adjoint recycle
banks are maintained. The stored solution-space vectors are retained between
shifted systems, while their operator images are discarded and recomputed for
the new shift (`discard_C=True`). This avoids reusing stale products from the
previous frequency.

## Limitations

- The benchmark is synthetic and uses a stable directed acyclic coupling
  matrix with spectrum exactly at -1; it is not a calibrated physical system.
- The current singular-triplet estimate relies on inexact inner solves. Tight
  inner tolerances and explicit singular residual checks mitigate, but do not
  completely remove, inexact-Krylov effects.
- The `goal_oriented_transfer_correction` routine forms the small transfer
  matrix via block solves and performs correction solves. It does not form the
  state-space resolvent.
- No adaptive mixed precision is implemented yet. The high-precision
  reference is established first so that a later lower-precision method can
  be judged against it.
- The current implementation is a prototype, not yet a production solver.

## Frequency-shared block Arnoldi experiment

In addition to GCROT shift recycling, the experiment builds a single block
Arnoldi basis generated by the input map `B` and reuses it across the entire
frequency sweep.  With `V` orthonormal, the reduced model is

$$
H_m(z)=CV(zI-V^*AV)^{-1}V^*B+D.
$$

The state-space resolvent is still never formed.  The reduced shifted system
has dimension equal to the selected Krylov basis size, independent of the
original state dimension.  The projection is a standard block-Krylov
reduced-order model; this benchmark tests its accuracy/work trade-off, not a
new projection algorithm.

The default run tests block dimensions 80, 112, 144, 176, 208 and 240. The
program searches the requested `--basis-dims` and selects the smallest
basis whose maximum relative leading-gain difference from the independent
GMRES baseline is at most `--gain-target`.  This basis search is an offline
benchmark calibration and its time is reported separately.  In an actual
application, the dimension would be chosen using the goal-oriented residual
monitor and/or a prescribed validation policy rather than an expensive GMRES
reference sweep.

For each selected reduced result, the experiment checks the approximate
singular modes against full sparse primal and adjoint actions.  It also
computes the dual-weighted residual indicator

$$
\eta_{u,v}(z)=|y^*Fv|, \qquad
(zI-A)^*y=C^*u,
$$

for the reduced dominant singular vectors.  At the frequency of maximum
gain, it additionally solves the block correction systems

$$
(zI-A)\Delta X=F,
\qquad \Delta H=C\Delta X,
$$

and reports `||DeltaH||_2`.  Since

$$
H(z)-H_m(z)=C(zI-A)^{-1}F,
$$

this correction norm bounds the absolute change in the leading singular
value in exact arithmetic.  In the prototype, correction solves are carried
out to a tight residual tolerance but are not interval-certified, so the
reported quantity is an a-posteriori numerical estimator rather than a
formal proof certificate.

## Expected interpretation of the current experiment

The default synthetic run is intended to demonstrate the complete workflow.
It is not evidence that the same speedup will occur on every sparse physical
operator.  In particular, the block Krylov basis is generated from the
specified input space `B`; it is naturally suited to input-output analysis
for that actuator model, not to approximating the full intrinsic resolvent
on arbitrary right-hand sides.


## Quick smaller run

```bash
sparse-frequency-resolvent --n 420 --nfreq 11 --omega-max 4 \
  --basis-dims 48 64 80 96 112 128 --output data/results/n420
```

## License

No software license has been assigned yet; all rights are reserved.
