"""Plot exact small-chain singular values against verified lower bounds."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

from sparse_frequency_resolvent.verified_resolvent_bounds import (
    certify_all_real_frequencies_from_hermitian_part,
    certify_frequency_band,
)


def main():
    n = 80
    A = -4.0 * sp.eye(n, format="csr") + 3.0 * sp.diags(
        np.ones(n - 1), 1, shape=(n, n), format="csr"
    )
    E = sp.eye(n, format="csr")
    specs = [(-1.0, 0.5), (0.0, 0.5), (1.0, 0.5), (2.0, 0.5), (3.0, 0.5), (4.0, 0.5)]
    band = certify_frequency_band(A, E, specs)
    herm = certify_all_real_frequencies_from_hermitian_part(A, E)
    if not band.certified or not herm.verified:
        raise RuntimeError("The expected certificates did not verify")

    omega = np.linspace(-1.5, 4.5, 121)
    exact = []
    Ad = A.toarray()
    for w in omega:
        M = 1j * w * np.eye(n) - Ad
        exact.append(np.linalg.svd(M, compute_uv=False)[-1])

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(omega, exact, label=r"actual $\sigma_{\min}(i\omega I-A)$ (80 states)")
    for item in band.intervals:
        lo = item.omega_center - item.radius
        hi = item.omega_center + item.radius
        beta = float(item.beta_interval)
        ax.hlines(beta, lo, hi, linewidth=4, alpha=0.65)
    ax.axhline(float(herm.beta), linestyle="--", label="global verified Hermitian-part bound")
    ax.set_xlabel(r"frequency $\omega$")
    ax.set_ylabel(r"lower bound / $\sigma_{\min}$")
    ax.set_title("Verified lower bounds across frequency intervals")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    out = Path("results/figures/frequency_interval_certificates.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(out)


if __name__ == "__main__":
    main()
