#!/usr/bin/env python3
"""Run the sparse frequency-sweep and high-precision reference experiments."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

import mpmath as mp
from sparse_frequency_resolvent.benchmark_models import make_sparse_dag_system
from sparse_frequency_resolvent.block_krylov import FrequencySharedBlockArnoldi
from sparse_frequency_resolvent.high_precision_reference import high_precision_gain
from sparse_frequency_resolvent.resolvent_sparse import (
    SolverConfig,
    SparseResolventTransfer,
    run_triplet_sweep,
)


def _summary(records):
    if not records:
        return {
            "solves": 0,
            "sparse_matvecs": 0,
            "krylov_steps": 0,
            "seconds": 0.0,
            "max_relative_residual": 0.0,
            "mean_relative_residual": 0.0,
        }
    return {
        "solves": len(records),
        "sparse_matvecs": int(sum(r.sparse_matvecs for r in records)),
        "krylov_steps": int(sum(r.krylov_steps for r in records)),
        "seconds": float(sum(r.elapsed_seconds for r in records)),
        "max_relative_residual": float(max(r.relative_residual for r in records)),
        "mean_relative_residual": float(np.mean([r.relative_residual for r in records])),
    }


def _build_system(n, p, q, seed, method, rtol, maxiter, restart, recycle_dim, m):
    A, B, C, D = make_sparse_dag_system(n=n, n_inputs=p, n_outputs=q, seed=seed)
    config = SolverConfig(
        method=method,
        rtol=rtol,
        atol=0.0,
        maxiter=maxiter,
        restart=restart,
        recycle_dim=recycle_dim,
        gcrot_m=m,
        use_jacobi=True,
    )
    return SparseResolventTransfer(A, B, C, D, config), (A, B, C, D)


def run_sparse_sweep(args, output_dir: Path):
    frequencies = np.linspace(args.omega_min, args.omega_max, args.nfreq)
    result_rows = []
    all_runs = {}

    # Baseline: a matrix-free outer Krylov SVD, with independent inner GMRES
    # shifted solves at each frequency.
    A, B, C, D = make_sparse_dag_system(
        n=args.n,
        n_inputs=args.channels,
        n_outputs=args.channels,
        seed=args.seed,
    )
    for label, method in (("independent_gmres", "gmres"), ("recycled_gcrotmk", "gcrotmk")):
        config = SolverConfig(
            method=method,
            rtol=args.inner_rtol,
            maxiter=args.maxiter,
            restart=args.restart,
            gcrot_m=args.gcrot_m,
            recycle_dim=args.recycle_dim,
            use_jacobi=True,
        )
        system = SparseResolventTransfer(A, B, C, D, config)
        start = perf_counter()
        triplets = run_triplet_sweep(
            system,
            frequencies,
            svd_tol=args.svd_tol,
            svd_maxiter=args.svd_maxiter,
            seed=args.seed + 500,
        )
        wall = perf_counter() - start
        solve_summary = _summary(system.solve_records)
        all_runs[label] = {
            "system": system,
            "triplets": triplets,
            "wall_seconds": wall,
            "solve_summary": solve_summary,
        }
        for omega, triplet in zip(frequencies, triplets):
            result_rows.append(
                {
                    "method": label,
                    "omega": float(omega),
                    "sigma_max": triplet.sigma,
                    "left_singular_residual": triplet.relative_left_residual,
                    "right_singular_residual": triplet.relative_right_residual,
                    "svd_seconds": triplet.svd_seconds,
                    "block_residual_frobenius": np.nan,
                }
            )
        print(
            f"{label}: wall={wall:.3f}s, solves={solve_summary['solves']}, "
            f"sparse_matvecs={solve_summary['sparse_matvecs']}, "
            f"Krylov_steps={solve_summary['krylov_steps']}, "
            f"max true relative residual={solve_summary['max_relative_residual']:.3e}"
        )

    gm = all_runs["independent_gmres"]["triplets"]
    rc = all_runs["recycled_gcrotmk"]["triplets"]
    comparison_rows = []
    for omega, a, b in zip(frequencies, gm, rc):
        comparison_rows.append(
            {
                "omega": float(omega),
                "gmres_gain": a.sigma,
                "gcrotmk_gain": b.sigma,
                "absolute_gain_difference": abs(a.sigma - b.sigma),
                "relative_gain_difference": abs(a.sigma - b.sigma) / max(abs(a.sigma), 1e-30),
                "gmres_left_residual": a.relative_left_residual,
                "gcrotmk_left_residual": b.relative_left_residual,
                "gmres_right_residual": a.relative_right_residual,
                "gcrotmk_right_residual": b.relative_right_residual,
            }
        )
    compare_path = output_dir / "independent_vs_gcrotmk.csv"
    with compare_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    # Frequency-shared block Arnoldi: one input-generated basis is reused at
    # every frequency.  Select the smallest tested dimension that meets the
    # prescribed gain tolerance relative to the converged independent-GMRES
    # baseline. This is an offline benchmark selection, not an online error
    # certificate; the goal-oriented residual monitoring below is separate.
    baseline_gains = np.asarray([t.sigma for t in gm])
    basis_rows = []
    basis_search_start = perf_counter()
    candidates = sorted(set(int(x) for x in args.basis_dims))
    projection_cache = {}
    chosen_dim = None
    for dim in candidates:
        projection = FrequencySharedBlockArnoldi(A, B, C, D, max_basis_dim=dim)
        reduced_results = [projection.evaluate(1j * float(w)) for w in frequencies]
        gains = np.asarray([r.sigma for r in reduced_results])
        rel_errors = np.abs(gains - baseline_gains) / np.maximum(np.abs(baseline_gains), 1e-30)
        max_error = float(np.max(rel_errors))
        basis_rows.append(
            {
                "basis_dimension_requested": dim,
                "basis_dimension_actual": projection.basis_dimension,
                "basis_sparse_matvecs": projection.basis_matvecs,
                "build_seconds": projection.build_seconds,
                "max_relative_gain_error_vs_gmres": max_error,
                "mean_relative_gain_error_vs_gmres": float(np.mean(rel_errors)),
                "meets_gain_target": bool(max_error <= args.gain_target),
            }
        )
        projection_cache[dim] = (projection, reduced_results, rel_errors)
        print(
            f"block Arnoldi r={projection.basis_dimension}: build={projection.build_seconds:.3f}s, "
            f"basis sparse matvecs={projection.basis_matvecs}, "
            f"max relative gain difference={max_error:.3e}"
        )
        if chosen_dim is None and max_error <= args.gain_target:
            chosen_dim = dim

    basis_search_seconds = perf_counter() - basis_search_start
    if chosen_dim is None:
        chosen_dim = candidates[-1]
        print(
            f"WARNING: no tested basis dimension met gain target {args.gain_target:.3e}; "
            f"using largest tested dimension {chosen_dim}."
        )
    projection, reduced_results, rel_errors = projection_cache[chosen_dim]
    with (output_dir / "block_basis_selection.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(basis_rows[0].keys()))
        writer.writeheader()
        writer.writerows(basis_rows)

    # Full-system checks of the reduced singular vectors and dual-weighted
    # residuals.  These checks use independent GMRES and are counted as
    # validation work, not hidden inside the reduced-order sweep.
    validation_config = SolverConfig(
        method="gmres",
        rtol=args.validation_rtol,
        maxiter=args.maxiter,
        restart=args.restart,
        use_jacobi=True,
    )
    validation_system = SparseResolventTransfer(A, B, C, D, validation_config)
    block_rows = []
    block_start = perf_counter()
    for omega, reduced in zip(frequencies, reduced_results):
        z = 1j * float(omega)
        full_Hv = validation_system.apply_H(z, reduced.right)
        full_Hstar_u = validation_system.apply_H_adjoint(z, reduced.left)
        full_left_residual = float(np.linalg.norm(full_Hv - reduced.sigma * reduced.left))
        full_right_residual = float(np.linalg.norm(full_Hstar_u - reduced.sigma * reduced.right))
        dual_value, dual_abs, _ = validation_system.dual_weighted_residual_indicator(
            z,
            reduced.left,
            reduced.right,
            reduced.block_residual,
            adjoint_state=validation_system.last_adjoint_state,
        )
        block_rows.append(
            {
                "omega": float(omega),
                "sigma_block_arnoldi": reduced.sigma,
                "sigma_gmres_baseline": float(baseline_gains[len(block_rows)]),
                "relative_gain_error_vs_gmres": float(rel_errors[len(block_rows)]),
                "block_residual_frobenius": reduced.block_residual_frobenius,
                "full_left_singular_residual": full_left_residual,
                "full_right_singular_residual": full_right_residual,
                "dual_weighted_residual_indicator_abs": dual_abs,
                "dual_weighted_residual_indicator_real": float(dual_value.real),
                "dual_weighted_residual_indicator_imag": float(dual_value.imag),
            }
        )
        result_rows.append(
            {
                "method": "frequency_shared_block_arnoldi",
                "omega": float(omega),
                "sigma_max": reduced.sigma,
                "left_singular_residual": full_left_residual / max(reduced.sigma, 1e-30),
                "right_singular_residual": full_right_residual / max(reduced.sigma, 1e-30),
                "svd_seconds": reduced.reduced_solve_seconds,
                "block_residual_frobenius": reduced.block_residual_frobenius,
            }
        )

    # At the frequency of maximum gain, solve correction systems M DeltaX=F.
    # This gives the output-oriented transfer correction C DeltaX.  The
    # spectral norm of that matrix bounds the singular-value change, up to
    # the numerical accuracy of these correction solves.
    idx_star = int(np.argmax([r.sigma for r in reduced_results]))
    omega_star = float(frequencies[idx_star])
    selected = reduced_results[idx_star]
    correction_start_records = len(validation_system.solve_records)
    deltaH, eta_gain, correction_records = validation_system.goal_oriented_transfer_correction(
        1j * omega_star,
        selected.state_approximation,
        selected.block_residual,
    )
    corrected_transfer = selected.transfer + deltaH
    corrected_gain = float(np.linalg.svd(corrected_transfer, compute_uv=False)[0])
    goal_info = {
        "omega": omega_star,
        "selected_basis_dimension": projection.basis_dimension,
        "block_residual_frobenius": selected.block_residual_frobenius,
        "goal_oriented_transfer_correction_norm": eta_gain,
        "uncorrected_projected_gain": selected.sigma,
        "corrected_gain_from_residual_correction": corrected_gain,
        "gain_change_after_correction": abs(corrected_gain - selected.sigma),
        "inequality_check_gain_change_leq_correction_norm": bool(abs(corrected_gain - selected.sigma) <= eta_gain * (1.0 + 1e-7) + 1e-13),
        "max_correction_solve_relative_residual": max(r.relative_residual for r in correction_records) if correction_records else 0.0,
        "note": (
            "The correction norm ||C M(z)^(-1) F||_2 is an a-posteriori estimate "
            "of the transfer-operator error. The singular-value perturbation inequality "
            "bounds the gain change by this norm if the correction is exact; here the "
            "correction solves are numerically accurate but not formally interval-certified."
        ),
    }
    validation_and_correction_wall = perf_counter() - block_start
    projection_evaluation_wall = sum(r.reduced_solve_seconds for r in reduced_results)
    block_wall = projection.build_seconds + projection_evaluation_wall + validation_and_correction_wall

    # Count the complete block approach: basis A-products, residual formation
    # A-products, full-system vector checks, and correction solves.
    validation_summary = _summary(validation_system.solve_records)
    projection_residual_matvecs = len(frequencies) * args.channels
    block_total_matvecs = projection.basis_matvecs + projection_residual_matvecs + validation_summary["sparse_matvecs"]
    block_summary = {
        "wall_seconds_including_validation": block_wall,
        "projection_build_seconds": projection.build_seconds,
        "projection_frequency_evaluation_seconds": projection_evaluation_wall,
        "validation_and_correction_seconds": validation_and_correction_wall,
        "offline_basis_search_seconds_not_included": basis_search_seconds,
        "basis_dimension": projection.basis_dimension,
        "basis_sparse_matvecs": projection.basis_matvecs,
        "residual_formation_sparse_matvecs": projection_residual_matvecs,
        "validation_and_correction_sparse_matvecs": validation_summary["sparse_matvecs"],
        "total_sparse_matvecs_including_validation": int(block_total_matvecs),
        "validation_solves": validation_summary["solves"],
        "validation_max_true_relative_residual": validation_summary["max_relative_residual"],
        "gain_target": args.gain_target,
        "max_relative_gain_error_vs_gmres_baseline": float(np.max(rel_errors)),
        "meets_gain_target_vs_gmres_baseline": bool(np.max(rel_errors) <= args.gain_target),
    }
    with (output_dir / "block_arnoldi_frequency_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(block_rows[0].keys()))
        writer.writeheader()
        writer.writerows(block_rows)
    with (output_dir / "goal_oriented_residual.json").open("w", encoding="utf-8") as f:
        json.dump(goal_info, f, indent=2)

    csv_path = output_dir / "frequency_sweep_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result_rows[0].keys()))
        writer.writeheader()
        writer.writerows(result_rows)

    # Comparison plot: gains and sparse matrix-vector work.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].plot(frequencies, baseline_gains, "o-", label="Independent GMRES + matrix-free SVD")
    axes[0].plot(frequencies, [r.sigma for r in rc], "s--", label="GCROT(m,k) recycle")
    axes[0].plot(frequencies, [r.sigma for r in reduced_results], "d-.", label=f"Shared block Arnoldi r={projection.basis_dimension}")
    axes[0].set_xlabel(r"Frequency $\omega$")
    axes[0].set_ylabel(r"Leading gain $\sigma_{\max}(H(i\omega))$")
    axes[0].set_title("Frequency-dependent input-output gain")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)

    gm_matvecs = all_runs["independent_gmres"]["solve_summary"]["sparse_matvecs"]
    rc_matvecs = all_runs["recycled_gcrotmk"]["solve_summary"]["sparse_matvecs"]
    labels = ["Independent GMRES", "Recycled GCROT", "Shared block Arnoldi\n(incl. validation)"]
    values = [gm_matvecs, rc_matvecs, block_total_matvecs]
    axes[1].bar(np.arange(3), values)
    axes[1].set_xticks(np.arange(3), labels)
    axes[1].set_ylabel("Sparse matrix-vector products")
    axes[1].set_title("Counted sparse operator work")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.savefig(output_dir / "frequency_sweep_comparison.png", dpi=180)
    plt.close(fig)

    summary = {
        "configuration": {
            "n": args.n,
            "channels": args.channels,
            "nnz_A": int(A.nnz),
            "frequencies": frequencies.tolist(),
            "inner_rtol": args.inner_rtol,
            "svd_tol": args.svd_tol,
            "maxiter": args.maxiter,
            "restart_or_m": args.restart,
            "recycle_dim": args.recycle_dim,
            "gain_target": args.gain_target,
            "tested_basis_dimensions": candidates,
        },
        "runs": {
            label: {
                "wall_seconds": data["wall_seconds"],
                **data["solve_summary"],
            }
            for label, data in all_runs.items()
        },
        "frequency_shared_block_arnoldi": block_summary,
        "goal_oriented": goal_info,
        "gain_comparison": {
            "gcrotmk_max_relative_difference_vs_gmres": max(r["relative_gain_difference"] for r in comparison_rows),
            "block_arnoldi_max_relative_difference_vs_gmres": float(np.max(rel_errors)),
            "block_arnoldi_gain_target_met": bool(np.max(rel_errors) <= args.gain_target),
        },
    }
    with (output_dir / "sparse_sweep_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary, all_runs, frequencies

def run_high_precision_reference(args, output_dir: Path):
    n = args.reference_n
    A, B, C, D = make_sparse_dag_system(
        n=n,
        n_inputs=args.reference_channels,
        n_outputs=args.reference_channels,
        seed=args.seed,
    )
    freqs = np.asarray(args.reference_frequencies, dtype=float)
    rows = []

    # High-precision LU/SVD is deliberately applied to a reduced instance.
    # The reference is computed at two precisions to test stabilization.
    fp64_system = SparseResolventTransfer(
        A,
        B,
        C,
        D,
        SolverConfig(method="gmres", rtol=1e-13, maxiter=150, restart=32, use_jacobi=True),
    )
    reference_projection = FrequencySharedBlockArnoldi(
        A, B, C, D, max_basis_dim=min(args.reference_basis_dim, n)
    )
    for omega in freqs:
        Hhat, Xhat, F = fp64_system.transfer_matrix_by_block_solves(1j * float(omega))
        fp64_gain = float(np.linalg.svd(Hhat, compute_uv=False)[0])
        projected = reference_projection.evaluate(1j * float(omega))
        ref70, ref70_text = high_precision_gain(A, B, C, D, float(omega), dps=args.reference_dps)
        ref90, ref90_text = high_precision_gain(A, B, C, D, float(omega), dps=args.reference_dps + 20)
        mp_ctx = mp.mp.clone()
        mp_ctx.dps = args.reference_dps + 30
        mp_agreement = abs(mp_ctx.mpf(ref70_text) - mp_ctx.mpf(ref90_text))
        rows.append(
            {
                "omega": float(omega),
                "fp64_block_gain": fp64_gain,
                "block_arnoldi_gain": projected.sigma,
                "block_arnoldi_basis_dimension": reference_projection.basis_dimension,
                "block_arnoldi_relative_error_vs_mp": abs(projected.sigma - ref90) / max(abs(ref90), 1e-300),
                "mp_gain_dps_low": ref70,
                "mp_gain_dps_high": ref90,
                "mp_low_precision_string": ref70_text,
                "mp_high_precision_string": ref90_text,
                "fp64_abs_error_vs_high_mp": abs(fp64_gain - ref90),
                "fp64_rel_error_vs_high_mp": abs(fp64_gain - ref90) / max(abs(ref90), 1e-300),
                "mp_precision_agreement": float(mp_agreement),
                "block_residual_frobenius": float(np.linalg.norm(F, ord="fro")),
                "projection_residual_frobenius": projected.block_residual_frobenius,
            }
        )

    with (output_dir / "high_precision_reference.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "reference_dimension": n,
        "channels": args.reference_channels,
        "dps_low": args.reference_dps,
        "dps_high": args.reference_dps + 20,
        "max_precision_agreement": max(r["mp_precision_agreement"] for r in rows),
        "max_fp64_relative_error": max(r["fp64_rel_error_vs_high_mp"] for r in rows),
        "mean_fp64_relative_error": float(np.mean([r["fp64_rel_error_vs_high_mp"] for r in rows])),
        "max_block_arnoldi_relative_error": max(r["block_arnoldi_relative_error_vs_mp"] for r in rows),
        "mean_block_arnoldi_relative_error": float(np.mean([r["block_arnoldi_relative_error_vs_mp"] for r in rows])),
        "block_arnoldi_basis_matvecs": int(reference_projection.basis_matvecs),
        "note": "mpmath dense LU and small transfer-matrix SVD; reduced-size reference only, not a scalable computation.",
    }
    with (output_dir / "high_precision_reference_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "results" / "default",
    )
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--nfreq", type=int, default=9)
    parser.add_argument("--omega-min", type=float, default=0.0)
    parser.add_argument("--omega-max", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--inner-rtol", type=float, default=2e-10)
    parser.add_argument("--svd-tol", type=float, default=2e-7)
    parser.add_argument("--svd-maxiter", type=int, default=250)
    parser.add_argument("--maxiter", type=int, default=60)
    parser.add_argument("--restart", type=int, default=24)
    parser.add_argument("--gcrot-m", type=int, default=24)
    parser.add_argument("--recycle-dim", type=int, default=12)
    parser.add_argument("--validation-rtol", type=float, default=2e-10)
    parser.add_argument("--gain-target", type=float, default=1e-6)
    parser.add_argument("--basis-dims", type=int, nargs="+", default=[80, 112, 144, 176, 208, 240])
    parser.add_argument("--reference-n", type=int, default=56)
    parser.add_argument("--reference-channels", type=int, default=5)
    parser.add_argument("--reference-dps", type=int, default=60)
    parser.add_argument("--reference-basis-dim", type=int, default=40)
    parser.add_argument("--reference-frequencies", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0])
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print("Running sparse frequency sweep...")
    sparse_summary, _, _ = run_sparse_sweep(args, args.output)
    print("Running high-precision reference...")
    hp_summary = run_high_precision_reference(args, args.output)
    combined = {"sparse_sweep": sparse_summary, "high_precision_reference": hp_summary}
    with (args.output / "experiment_summary.json").open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    print("\nHigh-precision reference:")
    print(json.dumps(hp_summary, indent=2))
    print(f"\nResults written to: {args.output}")


if __name__ == "__main__":
    main()
