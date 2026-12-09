from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from sparse_frequency_resolvent.adaptive_resolvent import (
    OnlineAdaptiveResolvent,
    ShiftedSystemSolver,
    gershgorin_resolvent_lower_bound,
    relative_gain_error_bound,
)
from sparse_frequency_resolvent.benchmark_models import make_dissipative_nonnormal_chain


def test_gershgorin_bound_is_below_smallest_singular_value():
    A, _, _, _ = make_dissipative_nonnormal_chain(24, 2, damping=4.0, coupling=3.0)
    for omega in (0.0, 0.7, 2.3):
        beta = gershgorin_resolvent_lower_bound(A, 1j * omega)
        M = 1j * omega * np.eye(A.shape[0]) - A.toarray()
        sigma_min = np.linalg.svd(M, compute_uv=False)[-1]
        assert beta is not None and beta > 0
        assert beta <= sigma_min + 1e-12


def test_mixed_ir_matches_fp64_and_meets_true_residual():
    A, B, _, _ = make_dissipative_nonnormal_chain(44, 2)
    z = 0.8j
    fp = ShiftedSystemSolver(A, mode="fp64", target_rtol=1e-11)
    mp = ShiftedSystemSolver(A, mode="mixed_ir", target_rtol=1e-11, low_rtol=2e-3)
    Xf, Rf, _ = fp.solve_block(z, B.astype(np.complex128))
    Xm, Rm, diags = mp.solve_block(z, B.astype(np.complex128))
    assert max(np.linalg.norm(Rm[:, j]) / np.linalg.norm(B[:, j]) for j in range(B.shape[1])) <= 1e-11
    assert np.linalg.norm(Xf - Xm) / np.linalg.norm(Xf) < 1e-9
    assert all(d.converged for d in diags)


def test_online_adaptive_bound_covers_direct_gain_error():
    A, B, C, D = make_dissipative_nonnormal_chain(48, 2)
    freqs = np.array([0.0, 0.6, 1.7])
    model = OnlineAdaptiveResolvent(A, B, C, D, max_basis_dim=32, precision="fp64", solve_rtol=1e-12)
    result = model.run(freqs, relative_tolerance=1e-7, max_adaptive_iterations=10)
    assert result.converged
    for omega, point in zip(freqs, result.points):
        X = np.linalg.solve(1j * omega * np.eye(A.shape[0]) - A.toarray(), B)
        H = C @ X + D
        exact_gain = np.linalg.svd(H, compute_uv=False)[0]
        assert point.total_error_bound is not None
        assert abs(exact_gain - point.gain_reduced) <= point.total_error_bound * (1 + 1e-7) + 1e-12


def test_adaptive_mixed_ir_runs_and_reports_low_precision_work():
    A, B, C, D = make_dissipative_nonnormal_chain(42, 2)
    model = OnlineAdaptiveResolvent(A, B, C, D, max_basis_dim=30, precision="mixed_ir", solve_rtol=1e-10)
    result = model.run([0.0, 1.0, 2.0], relative_tolerance=1e-6, max_adaptive_iterations=8)
    assert result.converged
    assert model.solver.total_low_matvecs > 0
    assert all(p.total_error_bound is not None for p in result.points)


def test_adaptive_precision_policy_escalates_when_bound_is_poor():
    A_safe, B_safe, _, _ = make_dissipative_nonnormal_chain(40, 2, damping=4.0, coupling=3.0)
    safe = ShiftedSystemSolver(A_safe, mode="adaptive", target_rtol=1e-10)
    _, _, diag_safe = safe.solve(0.0j, B_safe[:, 0])
    assert diag_safe.method == "adaptive->mixed_ir"

    A_hard, B_hard, _, _ = make_dissipative_nonnormal_chain(40, 2, damping=1.0, coupling=0.99999)
    hard = ShiftedSystemSolver(A_hard, mode="adaptive", target_rtol=1e-10)
    _, _, diag_hard = hard.solve(0.0j, B_hard[:, 0])
    assert diag_hard.method == "adaptive->fp64"


def test_relative_gain_bound_uses_lower_bound_on_true_gain():
    # |sigma - sigma_hat| <= eps implies sigma >= sigma_hat - eps.
    eps, sigma_hat = 0.02, 0.5
    bound = relative_gain_error_bound(eps, sigma_hat)
    assert np.isclose(bound, eps / (sigma_hat - eps))
    assert bound >= eps / sigma_hat
    assert np.isinf(relative_gain_error_bound(0.6, 0.5))
