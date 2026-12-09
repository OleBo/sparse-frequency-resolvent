#!/usr/bin/env python3
"""Matched-workload timing comparison for adaptive resolvent sweeps.

The independent FP64 baseline evaluates the union of the training and
validation frequency sets once. Adaptive models evaluate the training set,
then refine the validation set, and finally replay the validation grid.
All shifted solves use target_rtol=1e-11. Timings are local descriptive data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .adaptive_resolvent import OnlineAdaptiveResolvent, ShiftedSystemSolver
from .benchmark_models import make_dissipative_nonnormal_chain


def direct_sweep(A, B, C, D, frequencies, target_rtol=1e-11):
    solver = ShiftedSystemSolver(A, mode="fp64", target_rtol=target_rtol, restart=40, maxiter=120)
    gains = {}
    t0 = perf_counter()
    for omega in frequencies:
        X, _, _ = solver.solve_block(1j * float(omega), B.astype(np.complex128))
        H = C @ X + D
        gains[float(omega)] = float(np.linalg.svd(H, compute_uv=False)[0])
    seconds = perf_counter() - t0
    return gains, seconds, solver.total_high_matvecs


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    n, channels, damping, coupling, separation = 5000, 3, 4.0, 3.0, 30
    train = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    validation = np.linspace(0.0, 4.0, 21)
    union = np.unique(np.concatenate([train, validation]))
    A, B, C, D = make_dissipative_nonnormal_chain(n, channels, damping, coupling, separation)
    beta_map = {1j * float(w): damping - coupling for w in union}

    records = {"direct_fp64_union": [], "adaptive_fp64": [], "adaptive_auto_precision": []}
    counts = {}
    repetitions = 5
    for rep in range(repetitions):
        direct_gains, direct_seconds, direct_matvecs = direct_sweep(A, B, C, D, union)
        records["direct_fp64_union"].append(direct_seconds)
        counts["direct_fp64_union"] = {
            "frequencies": len(union), "high_precision_matvecs": direct_matvecs,
            "all_union_gains": {str(k): v for k, v in direct_gains.items()},
        }

        for precision, label in (("fp64", "adaptive_fp64"), ("adaptive", "adaptive_auto_precision")):
            model = OnlineAdaptiveResolvent(
                A, B, C, D, max_basis_dim=90, precision=precision,
                solve_rtol=1e-11, low_rtol=2e-3, max_refinement_steps=8,
                beta_lower_bounds=beta_map,
            )
            t0 = perf_counter()
            train_result = model.run(train, relative_tolerance=1e-6, max_adaptive_iterations=24)
            validation_result = model.run(validation, relative_tolerance=1e-6, max_adaptive_iterations=24)
            train_validate_seconds = perf_counter() - t0
            t1 = perf_counter()
            reuse_result = model.run(validation, relative_tolerance=1e-6, max_adaptive_iterations=24)
            reuse_seconds = perf_counter() - t1

            val_errors = []
            for point in validation_result.points:
                w = float(np.imag(point.z))
                ref = direct_gains[w]
                val_errors.append(abs(point.gain_reduced - ref) / max(abs(ref), 1e-300))

            records[label].append({
                "train_plus_validation_seconds": train_validate_seconds,
                "reuse_seconds": reuse_seconds,
            })
            counts[label] = {
                "basis_dimension": model.basis_dimension,
                "basis_matvecs": model.basis_matvecs,
                "low_precision_matvecs": model.solver.total_low_matvecs,
                "high_precision_matvecs": model.solver.total_high_matvecs,
                "training_converged": train_result.converged,
                "validation_converged": validation_result.converged,
                "reuse_converged": reuse_result.converged,
                "max_relative_gain_difference_vs_direct_fp64": max(val_errors),
                "max_relative_bound_on_reuse": max(p.relative_error_estimate for p in reuse_result.points),
                "precision_methods": sorted({
                    d.method for p in validation_result.points for d in p.correction_solves
                }),
            }

    summary = {
        "description": "Matched-workload comparison: direct FP64 evaluates the unique union of requested train and validation frequencies once; adaptive methods run training plus validation refinement. All shifted solves use target_rtol=1e-11.",
        "model": {"n": n, "channels": channels, "nnz_A": int(A.nnz), "damping": damping,
                  "coupling": coupling, "separation": separation,
                  "training_frequencies": train.tolist(),
                  "validation_frequencies": validation.tolist(),
                  "unique_union_frequencies": union.tolist(),
                  "union_count": int(union.size), "gain_tolerance": 1e-6,
                  "linear_solve_target_rtol": 1e-11},
        "repetitions": repetitions,
        "raw_times": records,
        "median_seconds": {
            "direct_fp64_union": median(records["direct_fp64_union"]),
            "adaptive_fp64_train_plus_validation": median(x["train_plus_validation_seconds"] for x in records["adaptive_fp64"]),
            "adaptive_auto_precision_train_plus_validation": median(x["train_plus_validation_seconds"] for x in records["adaptive_auto_precision"]),
            "adaptive_fp64_reuse": median(x["reuse_seconds"] for x in records["adaptive_fp64"]),
            "adaptive_auto_precision_reuse": median(x["reuse_seconds"] for x in records["adaptive_auto_precision"]),
        },
        "counts": counts,
        "notes": [
            "Wall times are three local single-process measurements on one shared compute environment; they are descriptive and not portable.",
            "Direct FP64 solves the union of requested frequencies once; adaptive runs training and then validation refinement, so this is a matched output-workload comparison, not identical algorithmic work.",
            "The automatic precision mode chooses complex64 iterative refinement only when its condition surrogate passes a heuristic threshold; true complex128 residual checks and FP64 fallback remain active.",
            "Low-precision and high-precision sparse products are reported separately and must not be added as equal-cost operations.",
        ],
    }
    project_root = Path(__file__).resolve().parents[2]
    out = project_root / "data" / "results" / "n5000" / "timing_matched_workload.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
