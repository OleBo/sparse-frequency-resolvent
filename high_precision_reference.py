"""High-precision dense reference for reduced-size benchmark instances.

This is deliberately a small-problem reference, not a scalable solver.  It
uses mpmath LU solves at elevated precision and an mpmath SVD of the small
transfer matrix.  No inverse is formed.
"""

from __future__ import annotations

import mpmath as mp
import numpy as np
import scipy.sparse as sp


def _mp_matrix_from_numpy(a: np.ndarray, mp_ctx: mp.ctx_mp.MPContext):
    rows, cols = a.shape
    out = mp_ctx.matrix(rows, cols)
    for i in range(rows):
        for j in range(cols):
            value = complex(a[i, j])
            out[i, j] = mp_ctx.mpc(value.real, value.imag)
    return out


def high_precision_gain(
    A: sp.spmatrix,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    omega: float,
    dps: int = 70,
) -> tuple[float, str]:
    """Return largest singular value of H(i omega) using ``dps`` digits."""
    ctx = mp.mp.clone()
    ctx.dps = int(dps)
    A_dense = np.asarray(A.toarray(), dtype=np.complex128)
    A_mp = _mp_matrix_from_numpy(A_dense, ctx)
    B_mp = _mp_matrix_from_numpy(np.asarray(B, dtype=np.complex128), ctx)
    C_mp = _mp_matrix_from_numpy(np.asarray(C, dtype=np.complex128), ctx)
    D_mp = _mp_matrix_from_numpy(np.asarray(D, dtype=np.complex128), ctx)
    n = A_dense.shape[0]
    z = ctx.mpc(0, float(omega))
    M = z * ctx.eye(n) - A_mp
    # Factor once per spectral parameter and solve all input columns using
    # the same high-precision LU factors. mpmath's public lu_solve accepts a
    # vector RHS, so perform the triangular solves column by column.
    LU, piv = ctx.LU_decomp(M)
    X = ctx.matrix(n, B_mp.cols)
    for j in range(B_mp.cols):
        rhs = ctx.matrix([B_mp[i, j] for i in range(n)])
        y = ctx.L_solve(LU, rhs, piv)
        xj = ctx.U_solve(LU, y)
        for i in range(n):
            X[i, j] = xj[i]
    H = C_mp * X + D_mp
    singular_values = ctx.svd(H, compute_uv=False)
    sigma = max(singular_values)
    return float(sigma), ctx.nstr(sigma, n=ctx.dps)
