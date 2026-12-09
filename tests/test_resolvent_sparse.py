from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from sparse_frequency_resolvent.resolvent_sparse import SolverConfig, SparseResolventTransfer


def test_adjoint_identity():
    A = csr_matrix(np.array([[-1.0, 2.0, 0.0], [0.1, -1.5, 0.7], [0.0, -0.2, -0.8]]))
    B = np.array([[1.0, 0.2], [0.0, 1.0], [0.3, -0.4]])
    C = np.array([[0.5, 1.0, 0.0], [0.0, 0.4, 1.0]])
    D = np.array([[0.1, 0.0], [0.0, 0.2]])
    system = SparseResolventTransfer(A, B, C, D, SolverConfig(method="gmres", rtol=1e-13, maxiter=20, restart=10))
    z = 0.3 + 0.8j
    rng = np.random.default_rng(4)
    v = rng.normal(size=2) + 1j * rng.normal(size=2)
    w = rng.normal(size=2) + 1j * rng.normal(size=2)
    lhs = np.vdot(w, system.apply_H(z, v))
    rhs = np.vdot(system.apply_H_adjoint(z, w), v)
    assert abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs)) < 1e-11


def test_transfer_correction_identity():
    A = csr_matrix(np.array([[-1.0, 0.4, 0.0], [0.0, -1.0, 0.3], [0.0, 0.0, -1.0]]))
    B = np.array([[0.0, 0.2], [0.5, 0.0], [1.0, 0.4]])
    C = np.array([[1.0, 0.0, 0.2], [0.1, 0.5, 0.0]])
    D = np.zeros((2, 2))
    system = SparseResolventTransfer(A, B, C, D, SolverConfig(method="gmres", rtol=1e-13, maxiter=30, restart=10))
    z = 0.0 + 1j
    Hhat, Xhat, F = system.transfer_matrix_by_block_solves(z)
    deltaH, eta, _ = system.goal_oriented_transfer_correction(z, Xhat, F)
    Hdirect = C @ np.linalg.solve(z * np.eye(3) - A.toarray(), B) + D
    assert np.linalg.norm(Hdirect - (Hhat + deltaH), ord=2) < 1e-11
    assert eta >= 0.0


def test_recycled_solver_converges():
    A = csr_matrix(np.array([[-1.0, 0.3, 0.0], [0.0, -1.0, 0.3], [0.0, 0.0, -1.0]]))
    B = np.eye(3, 2)
    C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    D = np.zeros((2, 2))
    cfg = SolverConfig(method="gcrotmk", rtol=1e-12, maxiter=20, gcrot_m=8, recycle_dim=4)
    system = SparseResolventTransfer(A, B, C, D, cfg)
    z = 0.2j
    v = np.array([0.3 + 0.2j, 0.7 - 0.1j])
    got = system.apply_H(z, v)
    ref = C @ np.linalg.solve(z * np.eye(3) - A.toarray(), B) @ v
    assert np.linalg.norm(got - ref) < 1e-10
