from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from sparse_frequency_resolvent.block_krylov import FrequencySharedBlockArnoldi


def test_full_block_krylov_space_reproduces_transfer():
    A = sp.csr_matrix(np.array([[-1.0, 0.4, 0.0], [0.0, -1.0, 0.2], [0.0, 0.0, -0.5]]))
    B = np.array([[0.0], [0.0], [1.0]])
    C = np.array([[1.0, 0.0, 0.0]])
    D = np.array([[0.1]])
    reduced = FrequencySharedBlockArnoldi(A, B, C, D, max_basis_dim=3)
    assert reduced.basis_dimension == 3
    for z in (0.4j, 0.2 + 1.0j):
        got = reduced.evaluate(z).transfer
        expected = C @ np.linalg.solve(z * np.eye(3) - A.toarray(), B) + D
        assert np.linalg.norm(got - expected) < 1e-12


def test_projected_adjoint_identity():
    A = sp.csr_matrix(np.array([[-1.0, 0.2, 0.0], [0.0, -1.0, 0.3], [0.0, 0.0, -1.0]]))
    B = np.array([[0.0, 0.1], [0.5, 0.0], [1.0, 0.4]])
    C = np.array([[1.0, 0.0, 0.2], [0.1, 0.5, 0.0]])
    D = np.array([[0.1, 0.0], [0.0, 0.2]])
    reduced = FrequencySharedBlockArnoldi(A, B, C, D, max_basis_dim=3)
    z = 0.3 + 0.7j
    rng = np.random.default_rng(42)
    v = rng.normal(size=2) + 1j * rng.normal(size=2)
    w = rng.normal(size=2) + 1j * rng.normal(size=2)
    lhs = np.vdot(w, reduced.apply_H(z, v))
    rhs = np.vdot(reduced.apply_H_adjoint(z, w), v)
    assert abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs)) < 1e-12
