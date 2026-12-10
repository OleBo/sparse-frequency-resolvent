#!/usr/bin/env python3
"""Run the final online-adaptive resolvent and precision-policy study."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import mpmath as mp

from .adaptive_resolvent import OnlineAdaptiveResolvent, ShiftedSystemSolver
from .benchmark_models import make_dissipative_nonnormal_chain
from .high_precision_reference import high_precision_gain


def direct_fp64_sweep(A, B, C, D, frequencies, target_rtol=1e-12):
    solver = ShiftedSystemSolver(A, mode="fp64", target_rtol=target_rtol, restart=40, maxiter=120)
    gains, transfer = [], []
    t0 = perf_counter()
    per_freq = []
    for omega in frequencies:
        X, _, diags = solver.solve_block(1j * float(omega), B.astype(np.complex128))
        H = C @ X + D
        gain = float(np.linalg.svd(H, compute_uv=False)[0])
        gains.append(gain)
        transfer.append(H)
        per_freq.append({
            "omega": float(omega),
            "gain": gain,
            "max_rhs_relative_residual": max(d.relative_residual for d in diags),
            "matvecs": sum(d.high_precision_matvecs for d in diags),
        })
    return {
        "gains": np.asarray(gains),
        "transfer": transfer,
        "seconds": perf_counter() - t0,
        "high_matvecs": solver.total_high_matvecs,
        "per_frequency": per_freq,
    }


def point_rows(result):
    rows = []
    for p in result.points:
        rows.append({
            "omega": float(np.imag(p.z)),
            "gain_reduced": p.gain_reduced,
            "correction_norm": p.correction_norm,
            "remainder_bound": p.remainder_bound,
            "total_error_bound": p.total_error_bound,
            "relative_error_estimate": p.relative_error_estimate,
            "beta_lower_bound": p.beta_lower_bound,
            "primal_residual_frobenius": p.primal_residual_frobenius,
            "dual_weighted_indicator": p.dual_weighted_indicator,
            "dual_relative_residual": p.dual_relative_residual,
            "basis_dimension": p.basis_dimension,
            "correction_solves": [d.__dict__ for d in p.correction_solves],
            "bound_kind": p.bound_kind,
        })
    return rows


def run_adaptive_mode(precision, A, B, C, D, train_freqs, validation_freqs, args):
    beta_map = {1j * float(w): args.damping - args.coupling for w in np.unique(np.concatenate([train_freqs, validation_freqs]))}
    model = OnlineAdaptiveResolvent(
        A, B, C, D,
        max_basis_dim=args.max_basis_dim,
        precision=precision,
        solve_rtol=args.solve_rtol,
        low_rtol=args.low_rtol,
        max_refinement_steps=args.max_refinement_steps,
        beta_lower_bounds=beta_map,
    )

    phases = {}
    for phase, frequencies in (("training", train_freqs), ("validation_refinement", validation_freqs), ("validation_reuse", validation_freqs)):
        low_before = model.solver.total_low_matvecs
        high_before = model.solver.total_high_matvecs
        basis_before = model.basis_matvecs
        t0 = perf_counter()
        result = model.run(
            frequencies,
            relative_tolerance=args.gain_tolerance,
            max_adaptive_iterations=args.max_adaptive_iterations,
        )
        phases[phase] = {
            "converged": result.converged,
            "stopping_reason": result.stopping_reason,
            "basis_dimension": result.basis_dimension,
            "basis_matvecs_delta": model.basis_matvecs - basis_before,
            "low_precision_matvecs_delta": model.solver.total_low_matvecs - low_before,
            "high_precision_matvecs_delta": model.solver.total_high_matvecs - high_before,
            "seconds": perf_counter() - t0,
            "max_relative_error_estimate": max(p.relative_error_estimate for p in result.points),
            "iterations": [it.__dict__ for it in result.iterations],
            "points": point_rows(result),
        }
        if not result.converged:
            break
    return model, phases


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    train_freqs = np.asarray(args.training_frequencies, dtype=float)
    validation_freqs = np.linspace(args.omega_min, args.omega_max, args.validation_count)
    A, B, C, D = make_dissipative_nonnormal_chain(
        n=args.n,
        channels=args.channels,
        damping=args.damping,
        coupling=args.coupling,
        separation=args.separation,
    )
    beta_analytic = args.damping - args.coupling

    # Independent high-accuracy FP64 baseline for the dense validation sweep.
    direct = direct_fp64_sweep(A, B, C, D, validation_freqs, target_rtol=1e-12)

    modes = {}
    for precision in ("fp64", "mixed_ir", "adaptive"):
        model, phases = run_adaptive_mode(
            precision, A, B, C, D, train_freqs, validation_freqs, args
        )
        final_phase = phases.get("validation_reuse", phases[list(phases.keys())[-1]])
        final_points = final_phase["points"]
        gains = np.asarray([p["gain_reduced"] for p in final_points])
        abs_errors = np.abs(gains - direct["gains"])
        rel_errors = abs_errors / np.maximum(np.abs(direct["gains"]), np.finfo(float).tiny)
        bound_checks = []
        for p, err in zip(final_points, abs_errors):
            bnd = p["total_error_bound"]
            bound_checks.append(None if bnd is None else bool(err <= bnd * (1.0 + 1e-7) + 2e-13))
        modes[precision] = {
            "phases": phases,
            "basis_dimension_final": model.basis_dimension,
            "basis_matvecs_total": model.basis_matvecs,
            "low_precision_matvecs_total": model.solver.total_low_matvecs,
            "high_precision_matvecs_total": model.solver.total_high_matvecs,
            "effective_operator_products_sum": model.basis_matvecs + model.solver.total_low_matvecs + model.solver.total_high_matvecs,
            "max_actual_relative_gain_error_vs_direct_fp64": float(np.max(rel_errors)),
            "mean_actual_relative_gain_error_vs_direct_fp64": float(np.mean(rel_errors)),
            "all_conditional_bounds_cover_actual_gain_error": all(x is True for x in bound_checks),
            "bound_checks": bound_checks,
            "actual_relative_gain_errors": rel_errors.tolist(),
            "precision_decisions": model.solver.precision_decisions,
            "total_seconds": sum(x["seconds"] for x in phases.values()),
        }

    # High-precision reduced problem: two mpmath precisions check stabilization.
    Aref, Bref, Cref, Dref = make_dissipative_nonnormal_chain(
        n=args.reference_n,
        channels=args.reference_channels,
        damping=args.damping,
        coupling=args.coupling,
        separation=min(args.separation, max(1, args.reference_n // 3)),
    )
    ref_freqs = np.asarray(args.reference_frequencies, dtype=float)
    hp_rows = []
    for omega in ref_freqs:
        gain50, text50 = high_precision_gain(Aref, Bref, Cref, Dref, float(omega), dps=args.reference_dps)
        gain70, text70 = high_precision_gain(Aref, Bref, Cref, Dref, float(omega), dps=args.reference_dps + 20)
        ctx = mp.mp.clone(); ctx.dps = args.reference_dps + 30
        agreement = abs(ctx.mpf(text50) - ctx.mpf(text70))
        hp_rows.append({
            "omega": float(omega),
            "gain_dps_low": gain50,
            "gain_dps_high": gain70,
            "gain_dps_low_text": text50,
            "gain_dps_high_text": text70,
            "precision_agreement_abs": str(agreement),
        })

    # Compare FP64, fixed mixed IR and automatic precision policy against the
    # high-precision reference on exactly the same reduced systems.
    precision_small = {}
    for mode in ("fp64", "mixed_ir", "adaptive"):
        solver = ShiftedSystemSolver(
            Aref,
            mode=mode,
            target_rtol=args.solve_rtol,
            low_rtol=args.low_rtol,
            max_refinement_steps=args.max_refinement_steps,
        )
        t0 = perf_counter()
        rows = []
        for omega, hp in zip(ref_freqs, hp_rows):
            X, _, diags = solver.solve_block(1j * float(omega), Bref.astype(np.complex128))
            H = Cref @ X + Dref
            gain = float(np.linalg.svd(H, compute_uv=False)[0])
            ref = float(hp["gain_dps_high"])
            rows.append({
                "omega": float(omega),
                "gain": gain,
                "relative_error_vs_mpmath": abs(gain-ref)/max(abs(ref), 1e-300),
                "max_true_linear_solve_relative_residual": max(d.relative_residual for d in diags),
                "solver_modes": sorted(set(d.method for d in diags)),
                "low_precision_matvecs_cumulative": solver.total_low_matvecs,
                "high_precision_matvecs_cumulative": solver.total_high_matvecs,
            })
        precision_small[mode] = {
            "seconds": perf_counter() - t0,
            "low_precision_matvecs": solver.total_low_matvecs,
            "high_precision_matvecs": solver.total_high_matvecs,
            "max_relative_gain_error_vs_mpmath": max(r["relative_error_vs_mpmath"] for r in rows),
            "rows": rows,
            "precision_decisions": solver.precision_decisions,
        }

    # Demonstrate the adaptive policy avoiding mixed precision when its
    # condition surrogate is unsafe. This is a policy test, not a performance
    # benchmark.
    Aill, Bill, _, _ = make_dissipative_nonnormal_chain(
        n=48, channels=2, damping=1.0, coupling=0.99999
    )
    policy_probe = ShiftedSystemSolver(Aill, mode="adaptive", target_rtol=1e-10)
    _, _, policy_diag = policy_probe.solve(0.0j, Bill[:, 0])

    summary = {
        "metadata": {
            "title": "Online goal-oriented adaptive resolvent computation with mixed-precision refinement",
            "author": "Olaf Bochmann",
            "date": "2026-12-09",
            "status": "reproducible research prototype; algorithmic novelty not established",
            "seed": "deterministic chain model; no random component",
        },
        "configuration": {
            "n": args.n,
            "channels": args.channels,
            "nnz_A": int(A.nnz),
            "damping": args.damping,
            "coupling": args.coupling,
            "channel_separation": args.separation,
            "analytic_sigma_min_lower_bound_for_imaginary_axis": beta_analytic,
            "training_frequencies": train_freqs.tolist(),
            "validation_frequencies": validation_freqs.tolist(),
            "gain_tolerance": args.gain_tolerance,
            "solve_rtol": args.solve_rtol,
            "low_rtol": args.low_rtol,
            "max_basis_dim": args.max_basis_dim,
        },
        "direct_fp64_validation_reference": {
            "seconds": direct["seconds"],
            "high_precision_matvecs": direct["high_matvecs"],
            "gains": direct["gains"].tolist(),
            "per_frequency": direct["per_frequency"],
        },
        "adaptive_methods": modes,
        "high_precision_reference": {
            "dimension": args.reference_n,
            "dps_low": args.reference_dps,
            "dps_high": args.reference_dps + 20,
            "rows": hp_rows,
            "max_precision_agreement_abs": max(float(x["precision_agreement_abs"]) for x in hp_rows),
        },
        "small_problem_precision_comparison": precision_small,
        "adaptive_precision_policy_ill_conditioned_probe": {
            "decision": policy_probe.precision_decisions,
            "observed_mode": policy_diag.method,
        },
        "interpretation": (
            "Synthetic dissipative non-normal upper-bidiagonal chain. For z=i*omega, "
            "Herm(zI-A) has the analytically known lower bound damping-coupling. "
            "The residual-correction bound is conditional on this lower bound and "
            "the exact-arithmetic derivation; floating-point operations are not "
            "interval-certified. Mixed precision is accepted only after FP64 true "
            "residual checks; adaptive mode uses a condition-surrogate policy and "
            "falls back to FP64 when the low-precision safety indicator is too large."
        ),
    }
    (output / "research_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Flat tables for reproducibility.
    with (output / "validation_gain_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["omega", "direct_fp64_gain", "adaptive_fp64_gain", "adaptive_mixed_ir_gain", "adaptive_auto_gain", "fp64_actual_rel_error", "mixed_actual_rel_error", "auto_actual_rel_error", "fp64_bound", "mixed_bound", "auto_bound"])
        for i, omega in enumerate(validation_freqs):
            phases = {m: data["phases"]["validation_reuse"]["points"][i] for m, data in modes.items()}
            w.writerow([
                omega, direct["gains"][i],
                phases["fp64"]["gain_reduced"], phases["mixed_ir"]["gain_reduced"], phases["adaptive"]["gain_reduced"],
                modes["fp64"]["actual_relative_gain_errors"][i], modes["mixed_ir"]["actual_relative_gain_errors"][i], modes["adaptive"]["actual_relative_gain_errors"][i],
                phases["fp64"]["total_error_bound"], phases["mixed_ir"]["total_error_bound"], phases["adaptive"]["total_error_bound"],
            ])
    with (output / "high_precision_reference.csv").open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(hp_rows[0].keys())); w.writeheader(); w.writerows(hp_rows)
    for mode, data in precision_small.items():
        with (output / f"precision_{mode}.csv").open("w", newline="", encoding="utf-8") as f:
            w=csv.DictWriter(f, fieldnames=list(data["rows"][0].keys())); w.writeheader(); w.writerows(data["rows"])
    with (output / "adaptive_iterations.csv").open("w", newline="", encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["method","phase","iteration","basis_before","basis_after","enrichment_frequency_index","remaining_worst_frequency_index","selected_bound_kind","selected_correction_norm","selected_remainder_bound","selected_dual_weighted_indicator","selected_dual_relative_residual","max_rel_error_bound","low_matvecs","high_matvecs","enrichment_rank","seconds"])
        for method, data in modes.items():
            for phase, phase_data in data["phases"].items():
                for it in phase_data["iterations"]:
                    w.writerow([method,phase,it["iteration"],it["basis_dimension"],it["basis_dimension_after"],it["worst_frequency_index"],it["remaining_worst_frequency_index"],it["selected_bound_kind"],it["selected_correction_norm"],it["selected_remainder_bound"],it["selected_dual_weighted_indicator"],it["selected_dual_relative_residual"],it["max_relative_error_estimate"],it["total_low_precision_matvecs"],it["total_high_precision_matvecs"],it["enrichment_rank"],it["elapsed_seconds"]])

    # Figures.
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    for name in ("fp64", "mixed_ir", "adaptive"):
        it = modes[name]["phases"]["validation_refinement"]["iterations"]
        ax.semilogy([x["iteration"] for x in it], [max(x["max_relative_error_estimate"], 1e-16) for x in it], "o-", label=name)
    ax.axhline(args.gain_tolerance, linestyle="--", linewidth=1.2, label="target")
    ax.set_xlabel("Online enrichment iteration")
    ax.set_ylabel("Maximum relative transfer-error bound")
    ax.set_title("Adaptive refinement on the validation frequency grid")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.savefig(output / "adaptive_convergence.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ax.plot(validation_freqs, direct["gains"], "k-", linewidth=2, label="Independent FP64 reference")
    for name, style in (("fp64","o--"),("mixed_ir","s-.",),("adaptive","d:")):
        ax.plot(validation_freqs, [p["gain_reduced"] for p in modes[name]["phases"]["validation_reuse"]["points"]], style, label=name)
    ax.set_xlabel("Frequency omega"); ax.set_ylabel("Leading transfer gain")
    ax.set_title("Validation of the reduced transfer response")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.savefig(output / "validation_gain_comparison.png", dpi=180); plt.close(fig)

    print(json.dumps({
        "direct_fp64_validation": {"seconds": direct["seconds"], "high_matvecs": direct["high_matvecs"]},
        "adaptive_modes": {
            name: {
                "training_basis": data["phases"]["training"]["basis_dimension"],
                "final_basis": data["basis_dimension_final"],
                "training_converged": data["phases"]["training"]["converged"],
                "validation_converged": data["phases"]["validation_refinement"]["converged"],
                "reuse_converged": data["phases"]["validation_reuse"]["converged"],
                "validation_reuse_iterations": len(data["phases"]["validation_reuse"]["iterations"]),
                "seconds_total": data["total_seconds"],
                "basis_products": data["basis_matvecs_total"],
                "low_products": data["low_precision_matvecs_total"],
                "high_products": data["high_precision_matvecs_total"],
                "effective_counted_products": data["effective_operator_products_sum"],
                "max_actual_relative_error": data["max_actual_relative_gain_error_vs_direct_fp64"],
                "bounds_cover": data["all_conditional_bounds_cover_actual_gain_error"],
            } for name, data in modes.items()
        },
        "precision_small_problem": {
            m: {k: v for k,v in d.items() if k != "rows" and k != "precision_decisions"}
            for m,d in precision_small.items()
        },
        "policy_probe": summary["adaptive_precision_policy_ill_conditioned_probe"],
    }, indent=2))
    return summary


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "results" / "recomputed",
    )
    p.add_argument("--n", type=int, default=180)
    p.add_argument("--channels", type=int, default=3)
    p.add_argument("--damping", type=float, default=4.0)
    p.add_argument("--coupling", type=float, default=3.0)
    p.add_argument("--separation", type=int, default=30)
    p.add_argument("--training-frequencies", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0])
    p.add_argument("--omega-min", type=float, default=0.0)
    p.add_argument("--omega-max", type=float, default=4.0)
    p.add_argument("--validation-count", type=int, default=21)
    p.add_argument("--gain-tolerance", type=float, default=1e-6)
    p.add_argument("--solve-rtol", type=float, default=1e-11)
    p.add_argument("--low-rtol", type=float, default=2e-3)
    p.add_argument("--max-refinement-steps", type=int, default=8)
    p.add_argument("--max-basis-dim", type=int, default=90)
    p.add_argument("--max-adaptive-iterations", type=int, default=24)
    p.add_argument("--reference-n", type=int, default=36)
    p.add_argument("--reference-channels", type=int, default=3)
    p.add_argument("--reference-dps", type=int, default=50)
    p.add_argument("--reference-frequencies", type=float, nargs="+", default=[0.0, 0.5, 2.0, 4.0])
    return p.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
