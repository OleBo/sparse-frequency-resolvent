"""Reproducible sparse non-normal benchmark models."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def make_sparse_dag_system(
    n: int = 420,
    n_inputs: int = 8,
    n_outputs: int = 8,
    degree: int = 5,
    coupling: float = 0.92,
    seed: int = 20261209,
):
    """Create a stable, sparse, strongly non-normal directed system.

    A = -I + U, where U is strictly upper triangular and sparse.  Thus every
    eigenvalue of A is exactly -1, while U can create substantial non-normal
    amplification.  Each source column connects to a handful of earlier
    states with total incoming-to-earlier weight near ``coupling``.

    The matrix is intentionally synthetic: it provides a reproducible
    algorithm benchmark with a known spectrum, not a calibrated physical
    model.  Inputs and outputs are sparse, spatially separated channel maps.
    """
    if n < max(n_inputs, n_outputs) + 4:
        raise ValueError("n is too small for the requested channels")
    if degree < 1 or coupling <= 0:
        raise ValueError("degree and coupling must be positive")

    rng = np.random.default_rng(seed)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for j in range(1, n):
        lo = max(0, j - 3 * degree)
        candidates = np.arange(lo, j)
        k = min(degree, candidates.size)
        chosen = rng.choice(candidates, size=k, replace=False)
        weights = rng.uniform(0.65, 1.35, size=k)
        weights = coupling * weights / np.mean(weights) / k
        rows.extend(chosen.tolist())
        cols.extend([j] * k)
        data.extend(weights.tolist())

    U = sp.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64).tocsr()
    A = (-sp.eye(n, format="csr", dtype=np.float64) + U).tocsr()

    # Input and output channels are sparse and distributed across the DAG.
    # Their supports differ, so the transfer map probes directed propagation
    # as well as local/direct transmission; H(z) is not merely diagonal.
    B = np.zeros((n, n_inputs), dtype=np.float64)
    C = np.zeros((n_outputs, n), dtype=np.float64)
    for j in range(n_inputs):
        start = max(0, n - 1 - int((j + 0.5) * n / n_inputs))
        support = np.unique(np.clip(start + rng.integers(-4, 5, size=6), 0, n - 1))
        vals = rng.normal(size=support.size)
        vals /= np.linalg.norm(vals)
        B[support, j] = vals
    for i in range(n_outputs):
        start = min(n - 1, int((i + 0.5) * n / n_outputs))
        support = np.unique(np.clip(start + rng.integers(-4, 5, size=6), 0, n - 1))
        vals = rng.normal(size=support.size)
        vals /= np.linalg.norm(vals)
        C[i, support] = vals

    # Small direct term avoids accidental rank loss but does not dominate the
    # network-mediated transfer response.
    D = 0.015 * np.eye(n_outputs, n_inputs)
    return A, B, C, D
