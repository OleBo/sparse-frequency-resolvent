"""Reproducible demo for frequency-dependent verified lower bounds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from sparse_frequency_resolvent.verified_resolvent_bounds import (
    certify_all_real_frequencies_from_hermitian_part,
    certify_frequency_interval,
    certify_frequency_band,
)


def make_chain(n: int, damping: float, coupling: float):
    A = -damping * sp.eye(n, format="csr") + coupling * sp.diags(
        np.ones(n - 1), 1, shape=(n, n), format="csr"
    )
    return A.tocsr(), sp.eye(n, format="csr")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--damping", type=float, default=4.0)
    parser.add_argument("--coupling", type=float, default=3.0)
    parser.add_argument("--precision", type=int, default=80)
    parser.add_argument("--output", type=Path, default=Path("results/frequency_bound_demo.json"))
    args = parser.parse_args()

    A, E = make_chain(args.n, args.damping, args.coupling)
    global_cert = certify_all_real_frequencies_from_hermitian_part(
        A, E, precision_digits=args.precision
    )
    interval_specs = [(-1.0, 0.5), (0.0, 0.5), (1.0, 0.5), (2.0, 0.5), (3.0, 0.5), (4.0, 0.5)]
    band = certify_frequency_band(
        A, E, interval_specs, precision_digits=args.precision
    )
    # The interval route uses a diagonal block-Jacobi inverse. For this chain,
    # it is sparse and the residual has the same bidiagonal sparsity pattern.
    output = {
        "n": args.n,
        "nnz_A": int(A.nnz),
        "damping": args.damping,
        "coupling": args.coupling,
        "precision_digits": args.precision,
        "global_hermitian_part_certificate": {
            "verified": global_cert.verified,
            "delta_lower": global_cert.delta_lower,
            "minimum_gershgorin_lower": global_cert.minimum_gershgorin_lower,
            "message": global_cert.message,
        },
        "frequency_intervals": [
            {
                "center": c.omega_center,
                "radius": c.radius,
                "certified": c.certified,
                "beta_anchor_lower": c.beta_anchor_lower,
                "norm_E2_upper": c.norm_E2_upper,
                "beta_interval_lower": c.beta_interval_lower,
                "eta_anchor_upper": c.anchor_certificate.eta_upper,
                "message": c.message,
            }
            for c in band.intervals
        ],
        "band": {
            "certified": band.certified,
            "coverage_ok": band.coverage_ok,
            "omega_min": band.omega_min,
            "omega_max": band.omega_max,
            "message": band.message,
        },
        "interpretation": (
            "The Hermitian-part certificate applies to every real frequency. "
            "The anchor-based certificates additionally demonstrate the generic "
            "frequency perturbation extension."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
