"""Independent high-precision spot checks for small dense complex matrices.

This is validation evidence, not the proof of the certificates. The proof is
provided by outward-rounded interval arithmetic in the main module.
"""
from __future__ import annotations

import json
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy.sparse as sp

from sparse_frequency_resolvent.verified_resolvent_bounds import (
    certify_frequency_interval,
    verify_left_inverse_lower_bound,
)


def main(output: str = "results/mpmath_validation.json") -> None:
    mp.mp.dps = 90
    rng = np.random.default_rng(20261209)
    records = []
    min_ratio = 1.0
    max_beta_error = 0.0
    for n in range(2, 8):
        for trial in range(10):
            M = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.2
            M += (2.5 + 0.1j) * np.eye(n)
            X = np.linalg.inv(M)
            cert = verify_left_inverse_lower_bound(
                sp.csr_matrix(M), sp.csr_matrix(X), precision_digits=110
            )
            if not cert.verified:
                raise RuntimeError(f"certificate failed for n={n}, trial={trial}: {cert.message}")
            M_mp = mp.matrix([
                [mp.mpc(float(v.real), float(v.imag)) for v in row] for row in M
            ])
            singular_values = mp.svd(M_mp, compute_uv=False)
            sigma_min = singular_values[singular_values.rows - 1]
            beta = mp.mpf(cert.beta_lower)
            if beta > sigma_min:
                raise AssertionError(
                    f"invalid lower bound for n={n}, trial={trial}: beta={beta}, sigma={sigma_min}"
                )
            ratio = float(beta / sigma_min)
            min_ratio = min(min_ratio, ratio)
            records.append({
                "n": n,
                "trial": trial,
                "beta_lower": str(beta),
                "sigma_min_mpmath": mp.nstr(sigma_min, 30),
                "beta_over_sigma_min": ratio,
                "eta_upper": cert.eta_upper,
            })

    # Also validate frequency-interval extensions for genuinely complex,
    # generally non-Hermitian descriptor matrices E. A full small block is
    # used only to generate a candidate inverse; the interval verifier checks
    # the exact shifted operator independently.
    interval_records = []
    for n in range(2, 6):
        for trial in range(3):
            Arand = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.06
            Arand += -2.0 * np.eye(n)
            Erand = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.04
            Erand += np.eye(n)
            A_sp = sp.csr_matrix(Arand)
            E_sp = sp.csr_matrix(Erand)
            omega0, radius = 0.35, 0.04
            cert = certify_frequency_interval(
                A_sp, E_sp, omega0, radius, block_size=n, precision_digits=110
            )
            if not cert.certified:
                raise RuntimeError(
                    f"frequency interval certificate failed for n={n}, trial={trial}: {cert.message}"
                )
            beta_i = mp.mpf(cert.beta_interval_lower)
            for w in np.linspace(omega0 - radius, omega0 + radius, 5):
                M = 1j * float(w) * Erand - Arand
                M_mp = mp.matrix([
                    [mp.mpc(float(v.real), float(v.imag)) for v in row] for row in M
                ])
                singular_values = mp.svd(M_mp, compute_uv=False)
                sigma_min = singular_values[singular_values.rows - 1]
                if beta_i > sigma_min:
                    raise AssertionError(
                        f"invalid interval beta for n={n}, trial={trial}, omega={w}: "
                        f"beta={beta_i}, sigma={sigma_min}"
                    )
            interval_records.append({
                "n": n,
                "trial": trial,
                "omega_center": omega0,
                "radius": radius,
                "beta_interval_lower": cert.beta_interval_lower,
                "sample_frequencies_checked": 5,
            })

    report = {
        "seed": 20261209,
        "mpmath_digits": mp.mp.dps,
        "certificate_decimal_digits": 110,
        "anchor_matrices_checked": len(records),
        "minimum_beta_over_true_sigma_min": min_ratio,
        "frequency_intervals_checked": len(interval_records),
        "frequency_sample_points_checked": sum(r["sample_frequencies_checked"] for r in interval_records),
        "all_certificates_validated": True,
        "anchor_records": records,
        "frequency_interval_records": interval_records,
        "note": "Independent numerical spot checks; interval-arithmetic proof is in the implementation.",
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
