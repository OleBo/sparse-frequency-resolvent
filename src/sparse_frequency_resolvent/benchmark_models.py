"""Deterministic sparse benchmark systems for resolvent experiments."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def make_dissipative_nonnormal_chain(
    n: int = 180,
    channels: int = 3,
    damping: float = 4.0,
    coupling: float = 3.0,
    separation: int = 30,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Upper-bidiagonal non-normal chain with a positive Hermitian-part bound.

    A = -d I + k S, where S has ones on its first superdiagonal. For z=i*w,
    Herm(zI-A) = dI - (k/2)(S+S*) and its Gershgorin lower bound is d-k.
    Thus d>k gives sigma_min(zI-A) >= d-k for every real frequency.

    Inputs and outputs are point actuators/sensors at separated locations.
    This is a controlled synthetic benchmark, not a calibrated physical model.
    """
    if n < max(12, 4 * channels) or channels < 1:
        raise ValueError("n must be >= max(12, 4*channels) and channels positive")
    if damping <= coupling or coupling <= 0:
        raise ValueError("require damping > coupling > 0 for the stated bound")

    A = (-damping * sp.eye(n, format="csr", dtype=np.float64)
         + coupling * sp.diags(np.ones(n - 1), offsets=1, shape=(n, n), format="csr"))

    # Put actuators towards the right of their corresponding sensors so that
    # the directed chain supports nontrivial input-output propagation.
    sensor = np.linspace(2, n - 2, channels, dtype=int)
    if separation < 1:
        raise ValueError("separation must be positive")
    actuator = np.minimum(n - 1, sensor + int(separation))
    B = np.zeros((n, channels), dtype=np.float64)
    C = np.zeros((channels, n), dtype=np.float64)
    for j in range(channels):
        B[actuator[j], j] = 1.0
        C[j, sensor[j]] = 1.0
    D = 0.005 * np.eye(channels)
    return A.tocsr(), B, C, D
