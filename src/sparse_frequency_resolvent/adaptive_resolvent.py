"""Online goal-oriented adaptive resolvent reduction and mixed-precision solves.

This module is a research prototype for

    H(z) = C (z I - A)^{-1} B + D,

without explicitly forming the state resolvent.  It combines:

* a frequency-shared block Krylov/Galerkin model;
* online enrichment with transfer-residual correction directions;
* output-oriented transfer-error estimators;
* a conditional norm bound when a valid lower bound for sigma_min(zI-A)
  is supplied (or obtained from a conservative Gershgorin bound);
* FP64 GMRES and complex64 iterative refinement with FP64 residual checks.

No claim of a new Krylov or mixed-precision algorithm is made.  The focus is
on a goal-oriented, reproducible workflow and on measuring its behaviour.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Literal

import numpy as np
import numpy.typing as npt
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres

ComplexArray = npt.NDArray[np.complex128]


@dataclass
class LinearSolveDiagnostics:
    method: str
    z: complex
    relative_residual: float
    residual_norm: float
    low_precision_matvecs: int
    high_precision_matvecs: int
    low_precision_iterations: int
    high_precision_iterations: int
    refinement_steps: int
    fallback_to_fp64: bool
    converged: bool
    elapsed_seconds: float


@dataclass
class SweepPoint:
    z: complex
    gain_reduced: float
    correction_norm: float
    remainder_bound: float | None
    total_error_bound: float | None
    relative_error_estimate: float
    beta_lower_bound: float | None
    gershgorin_beta: float | None
    primal_residual_frobenius: float
    dual_weighted_indicator: float
    dual_relative_residual: float
    basis_dimension: int
    correction_solves: list[LinearSolveDiagnostics] = field(default_factory=list)
    enrichment_rank: int = 0
    bound_kind: str = "unavailable"


@dataclass
class AdaptiveIteration:
    iteration: int
    basis_dimension: int
    basis_dimension_after: int
    worst_frequency_index: int
    remaining_worst_frequency_index: int
    selected_bound_kind: str
    selected_correction_norm: float
    selected_remainder_bound: float | None
    selected_dual_weighted_indicator: float
    selected_dual_relative_residual: float
    max_relative_error_estimate: float
    max_relative_error_bound: float | None
    total_low_precision_matvecs: int
    total_high_precision_matvecs: int
    enrichment_rank: int
    elapsed_seconds: float


@dataclass
class AdaptiveSweepResult:
    frequencies: list[float]
    points: list[SweepPoint]
    iterations: list[AdaptiveIteration]
    converged: bool
    stopping_reason: str
    basis_dimension: int
    basis_matvecs: int
    total_seconds: float
    precision_mode: str
    error_control_mode: str


class ShiftedSystemSolver:
    """Solve (z I - A)x=b with FP64 GMRES or complex64 iterative refinement.

    Residuals are always recomputed in complex128.  The mixed mode uses
    complex64 GMRES for the initial solve and corrections, but accumulates
    the solution and forms residuals in complex128.  If refinement stagnates,
    it falls back to complex128 GMRES unless fallback is disabled.
    """

    def __init__(
        self,
        A: sp.spmatrix,
        mode: Literal["fp64", "mixed_ir", "adaptive"] = "fp64",
        target_rtol: float = 1e-10,
        low_rtol: float = 2e-3,
        max_refinement_steps: int = 6,
        restart: int = 30,
        maxiter: int = 80,
        allow_fp64_fallback: bool = True,
        mixed_precision_safety_threshold: float = 5e-2,
    ) -> None:
        if not sp.issparse(A) or A.shape[0] != A.shape[1]:
            raise ValueError("A must be a square sparse matrix")
        if mode not in ("fp64", "mixed_ir", "adaptive"):
            raise ValueError("mode must be 'fp64', 'mixed_ir' or 'adaptive'")
        self.A64 = A.astype(np.complex128).tocsr()
        self.A32 = self.A64.astype(np.complex64).tocsr()
        self.n = self.A64.shape[0]
        self.mode = mode
        self.target_rtol = float(target_rtol)
        self.low_rtol = float(low_rtol)
        self.max_refinement_steps = int(max_refinement_steps)
        self.restart = int(restart)
        self.maxiter = int(maxiter)
        self.allow_fp64_fallback = bool(allow_fp64_fallback)
        self.mixed_precision_safety_threshold = float(mixed_precision_safety_threshold)
        self.total_low_matvecs = 0
        self.total_high_matvecs = 0
        self.precision_decisions: list[dict] = []

    def _gmres64(self, z: complex, rhs: ComplexArray, x0: ComplexArray | None = None):
        count = {"mv": 0, "it": 0}

        def mv(x):
            count["mv"] += 1
            return complex(z) * x - self.A64 @ x

        M = LinearOperator((self.n, self.n), matvec=mv, dtype=np.complex128)
        diag = complex(z) - self.A64.diagonal()
        pre = None
        if np.all(np.abs(diag) > 0):
            invdiag = 1.0 / diag
            pre = LinearOperator((self.n, self.n), matvec=lambda x: invdiag * x, dtype=np.complex128)

        def cb(_):
            count["it"] += 1

        x, info = gmres(
            M,
            rhs,
            x0=x0,
            M=pre,
            rtol=self.target_rtol * 0.1,
            atol=0.0,
            restart=self.restart,
            maxiter=self.maxiter,
            callback=cb,
            callback_type="pr_norm",
        )
        self.total_high_matvecs += count["mv"]
        residual = rhs - (complex(z) * x - self.A64 @ x)
        self.total_high_matvecs += 1
        rel = float(np.linalg.norm(residual) / max(np.linalg.norm(rhs), np.finfo(float).tiny))
        return np.asarray(x, dtype=np.complex128), residual, rel, count["mv"] + 1, count["it"], int(info)

    def _gmres32(self, z: complex, rhs: ComplexArray):
        z32 = np.complex64(z)
        # Scale the right-hand side before conversion. Residual-correction
        # systems can be tiny in absolute norm even when their relative error
        # is important; unscaled complex64 GMRES may underflow its initial
        # norm and divide by zero. The solution is rescaled afterwards.
        rhs64 = np.asarray(rhs, dtype=np.complex128)
        scale = float(np.max(np.abs(rhs64))) if rhs64.size else 0.0
        if scale == 0.0:
            return np.zeros_like(rhs64), 0, 0
        rhs32 = np.asarray(rhs64 / scale, dtype=np.complex64)
        count = {"mv": 0, "it": 0}

        def mv(x):
            count["mv"] += 1
            return z32 * x - self.A32 @ x

        M = LinearOperator((self.n, self.n), matvec=mv, dtype=np.complex64)
        diag = z32 - self.A32.diagonal()
        pre = None
        if np.all(np.abs(diag) > np.finfo(np.float32).tiny):
            invdiag = np.asarray(1.0 / diag, dtype=np.complex64)
            pre = LinearOperator((self.n, self.n), matvec=lambda x: invdiag * x, dtype=np.complex64)

        def cb(_):
            count["it"] += 1

        x, info = gmres(
            M,
            rhs32,
            M=pre,
            rtol=self.low_rtol,
            atol=0.0,
            restart=self.restart,
            maxiter=self.maxiter,
            callback=cb,
            callback_type="pr_norm",
        )
        self.total_low_matvecs += count["mv"]
        if info != 0:
            # The high-precision residual/refinement phase decides whether the
            # returned iterate is usable; a low-precision nonzero info alone
            # is not fatal if its true residual is already adequate.
            pass
        return np.asarray(x, dtype=np.complex128) * scale, count["mv"], count["it"]

    def _select_precision(self, z: complex) -> tuple[str, float | None, float]:
        """Select mixed or FP64 from a conservative conditioning surrogate.

        If a positive Gershgorin bound beta <= sigma_min(zI-A) is available,
        use ||zI-A||_F / beta as an upper bound surrogate for the condition
        number. Mixed precision is selected only when this bound times unit
        roundoff of complex64 is below the configured safety threshold.
        Otherwise use FP64 directly. This is a policy heuristic, not a proof
        that iterative refinement will converge; true residual checks and the
        FP64 fallback remain authoritative.
        """
        beta = gershgorin_resolvent_lower_bound(self.A64, z)
        norm_bound = abs(complex(z)) * np.sqrt(self.n) + float(sp.linalg.norm(self.A64))
        kappa_bound = float("inf") if beta is None or beta <= 0 else norm_bound / beta
        safety_indicator = kappa_bound * np.finfo(np.float32).eps
        selected = "mixed_ir" if safety_indicator <= self.mixed_precision_safety_threshold else "fp64"
        self.precision_decisions.append({
            "z_real": float(np.real(z)),
            "z_imag": float(np.imag(z)),
            "selected": selected,
            "beta_gershgorin": beta,
            "matrix_norm_upper_bound": norm_bound,
            "condition_surrogate": kappa_bound,
            "safety_indicator": safety_indicator,
            "threshold": self.mixed_precision_safety_threshold,
        })
        return selected, beta, safety_indicator

    def solve(self, z: complex, rhs: npt.ArrayLike) -> tuple[ComplexArray, ComplexArray, LinearSolveDiagnostics]:
        b = np.asarray(rhs, dtype=np.complex128).reshape(-1)
        if b.shape != (self.n,):
            raise ValueError("rhs has incompatible shape")
        start = perf_counter()
        actual_mode = self.mode
        if self.mode == "adaptive":
            actual_mode, _, _ = self._select_precision(complex(z))
        bnorm = float(np.linalg.norm(b))
        if bnorm == 0.0:
            x = np.zeros_like(b)
            residual = np.zeros_like(b)
            label = ("adaptive->" + actual_mode) if self.mode == "adaptive" else self.mode
            diag = LinearSolveDiagnostics(label, complex(z), 0.0, 0.0, 0, 0, 0, 0, 0, False, True, perf_counter()-start)
            return x, residual, diag

        if actual_mode == "fp64":
            x, residual, rel, nmv, nit, info = self._gmres64(complex(z), b)
            converged = info == 0 and rel <= self.target_rtol
            if not converged:
                raise RuntimeError(f"FP64 GMRES failed at z={z}: info={info}, true relative residual={rel:.3e}")
            label = "adaptive->fp64" if self.mode == "adaptive" else "fp64"
            diag = LinearSolveDiagnostics(label, complex(z), rel, float(np.linalg.norm(residual)), 0, nmv, 0, nit, 0, False, True, perf_counter()-start)
            return x, residual, diag

        # Initial complex64 solve, followed by FP64 residual correction.
        x, low_mv, low_it = self._gmres32(complex(z), b)
        high_mv = 1
        residual = b - (complex(z) * x - self.A64 @ x)
        self.total_high_matvecs += 1
        rel = float(np.linalg.norm(residual) / bnorm)
        refinement_steps = 0
        converged = rel <= self.target_rtol
        previous_rel = rel
        stagnation_count = 0
        while not converged and refinement_steps < self.max_refinement_steps:
            correction, corr_mv, corr_it = self._gmres32(complex(z), residual)
            low_mv += corr_mv
            low_it += corr_it
            x += correction
            refinement_steps += 1
            residual = b - (complex(z) * x - self.A64 @ x)
            self.total_high_matvecs += 1
            high_mv += 1
            rel = float(np.linalg.norm(residual) / bnorm)
            converged = rel <= self.target_rtol
            if rel >= 0.9 * previous_rel:
                stagnation_count += 1
            else:
                stagnation_count = 0
            previous_rel = rel
            if stagnation_count >= 2:
                break

        fallback = False
        high_it = 0
        if not converged and self.allow_fp64_fallback:
            fallback = True
            x, residual, rel, nmv, high_it, info = self._gmres64(complex(z), b, x0=x)
            high_mv += nmv
            converged = info == 0 and rel <= self.target_rtol
        if not converged:
            raise RuntimeError(
                f"mixed-precision iterative refinement failed at z={z}: "
                f"true relative residual={rel:.3e}, steps={refinement_steps}, fallback={fallback}"
            )

        label = "adaptive->mixed_ir" if self.mode == "adaptive" else "mixed_ir"
        diag = LinearSolveDiagnostics(
            method=label,
            z=complex(z),
            relative_residual=rel,
            residual_norm=float(np.linalg.norm(residual)),
            low_precision_matvecs=low_mv,
            high_precision_matvecs=high_mv,
            low_precision_iterations=low_it,
            high_precision_iterations=high_it,
            refinement_steps=refinement_steps,
            fallback_to_fp64=fallback,
            converged=True,
            elapsed_seconds=perf_counter()-start,
        )
        return x, residual, diag

    def solve_block(self, z: complex, rhs: ComplexArray):
        rhs = np.asarray(rhs, dtype=np.complex128)
        X = np.empty_like(rhs)
        R = np.empty_like(rhs)
        diagnostics: list[LinearSolveDiagnostics] = []
        for j in range(rhs.shape[1]):
            X[:, j], R[:, j], info = self.solve(z, rhs[:, j])
            diagnostics.append(info)
        return X, R, diagnostics


def relative_gain_error_bound(absolute_error_bound: float, approximate_gain: float) -> float:
    """Convert an absolute singular-value error bound to a true-relative bound.

    If |sigma - sigma_hat| <= eps, then sigma >= sigma_hat - eps.  Hence,
    provided eps < sigma_hat, |sigma-sigma_hat|/sigma <= eps/(sigma_hat-eps).
    Returning infinity when eps >= sigma_hat is conservative.
    """
    eps = float(absolute_error_bound)
    sigma_hat = float(approximate_gain)
    if not np.isfinite(eps) or not np.isfinite(sigma_hat) or eps < 0.0 or sigma_hat <= eps:
        return float("inf")
    return eps / (sigma_hat - eps)


def orthonormalize_against(W: ComplexArray, V: ComplexArray, tol: float = 1e-11) -> ComplexArray:
    """Rank-revealing orthonormalization of W against V."""
    W = np.asarray(W, dtype=np.complex128)
    if W.ndim == 1:
        W = W[:, None]
    R = W.copy()
    if V.size:
        for _ in range(2):
            R -= V @ (V.conj().T @ R)
    if R.size == 0:
        return np.empty((W.shape[0], 0), dtype=np.complex128)
    U, s, _ = la.svd(R, full_matrices=False, check_finite=False)
    if s.size == 0 or s[0] == 0.0:
        return np.empty((W.shape[0], 0), dtype=np.complex128)
    rank = int(np.sum(s > tol * s[0]))
    return np.asarray(U[:, :rank], dtype=np.complex128)


def gershgorin_resolvent_lower_bound(A: sp.spmatrix, z: complex) -> float | None:
    """Conservative Gershgorin lower bound for sigma_min(zI-A).

    Let S = Herm(zI-A). If S >= beta I with beta>0, then
    sigma_min(zI-A) >= beta.  The row Gershgorin lower bound of S is

        min_i (S_ii - sum_{j != i} |S_ij|).

    A small floating-point safety deflation is applied.  This is a useful
    structural bound, but it is not interval-arithmetic verification.
    """
    A0 = A.astype(np.complex128).tocsr()
    AH = A0.getH().tocsr()
    S = (-0.5 * (A0 + AH)).tocsr()
    S = S + sp.eye(A0.shape[0], format="csr", dtype=np.complex128) * float(np.real(z))
    S.eliminate_zeros()
    diag = np.real(S.diagonal())
    abs_rowsum = np.asarray(np.abs(S).sum(axis=1)).reshape(-1)
    offsum = abs_rowsum - np.abs(S.diagonal())
    raw = float(np.min(diag - offsum))
    scale = max(1.0, float(np.max(diag + offsum)))
    safe = raw - 128.0 * np.finfo(float).eps * scale
    return safe if safe > 0.0 else None


class OnlineAdaptiveResolvent:
    """Adaptive frequency-sweep solver using residual-correction enrichment.

    The current reduced model is Galerkin projected onto V. At each frequency
    it forms the block state residual F = B - (zI-A) Xhat and solves
    (zI-A) DeltaX = F. The correction DeltaX is both (i) an output-oriented
    transfer-error estimator and (ii) an enrichment direction for V.

    If beta <= sigma_min(zI-A) is available, then for a computed correction
    DeltaX_tilde with residual G = F - (zI-A)DeltaX_tilde,

      ||H-Hhat||_2 <= ||C DeltaX_tilde||_2
                       + ||C||_2 ||G||_F / beta.

    This is a mathematical bound conditional on beta. The default
    Gershgorin beta is conservatively deflated in FP64 but not interval-
    verified. Without beta the correction norm is reported as an estimator,
    not as a certified upper bound.
    """

    def __init__(
        self,
        A: sp.spmatrix,
        B: npt.ArrayLike,
        C: npt.ArrayLike,
        D: npt.ArrayLike | None = None,
        max_basis_dim: int = 100,
        precision: Literal["fp64", "mixed_ir", "adaptive"] = "fp64",
        solve_rtol: float = 1e-10,
        low_rtol: float = 2e-3,
        max_refinement_steps: int = 6,
        beta_lower_bounds: dict[complex, float] | None = None,
    ) -> None:
        if not sp.issparse(A) or A.shape[0] != A.shape[1]:
            raise ValueError("A must be a square sparse matrix")
        self.A = A.astype(np.complex128).tocsr()
        self.n = self.A.shape[0]
        self.B = np.asarray(B, dtype=np.complex128)
        self.C = np.asarray(C, dtype=np.complex128)
        if self.B.ndim != 2 or self.B.shape[0] != self.n:
            raise ValueError("B has incompatible shape")
        if self.C.ndim != 2 or self.C.shape[1] != self.n:
            raise ValueError("C has incompatible shape")
        p, q = self.B.shape[1], self.C.shape[0]
        self.D = np.zeros((q, p), dtype=np.complex128) if D is None else np.asarray(D, dtype=np.complex128)
        if self.D.shape != (q, p):
            raise ValueError("D has incompatible shape")
        if max_basis_dim < 1:
            raise ValueError("max_basis_dim must be positive")
        self.max_basis_dim = min(int(max_basis_dim), self.n)
        self.solver = ShiftedSystemSolver(
            self.A,
            mode=precision,
            target_rtol=solve_rtol,
            low_rtol=low_rtol,
            max_refinement_steps=max_refinement_steps,
        )
        self.precision = precision
        self.beta_lower_bounds = beta_lower_bounds or {}
        self.C_norm = float(np.linalg.norm(self.C, 2))
        V0 = orthonormalize_against(self.B, np.empty((self.n, 0), dtype=np.complex128))
        if V0.shape[1] == 0:
            raise ValueError("B has zero numerical rank")
        self.V = V0[:, :self.max_basis_dim]
        self.AV = np.asarray(self.A @ self.V, dtype=np.complex128)
        self.basis_matvecs = self.V.shape[1]
        self.iterations: list[AdaptiveIteration] = []

    @property
    def basis_dimension(self) -> int:
        return self.V.shape[1]

    def _project(self):
        Hm = self.V.conj().T @ self.AV
        Bm = self.V.conj().T @ self.B
        Cm = self.C @ self.V
        return Hm, Bm, Cm

    def _beta(self, z: complex) -> tuple[float | None, float | None]:
        for key, value in self.beta_lower_bounds.items():
            if abs(complex(key) - complex(z)) <= 1e-14 * max(1.0, abs(z)):
                return float(value), None
        g = gershgorin_resolvent_lower_bound(self.A, z)
        return g, g

    def _evaluate_frequency(self, z: complex, Hm, Bm, Cm):
        """Evaluate reduced transfer and form its full-system block residual."""
        Mr = complex(z) * np.eye(self.basis_dimension, dtype=np.complex128) - Hm
        Y = np.linalg.solve(Mr, Bm)
        Xhat = self.V @ Y
        AXhat = self.AV @ Y
        Hhat = Cm @ Y + self.D
        F = self.B - (complex(z) * Xhat - AXhat)
        U, singular_values, Vh = np.linalg.svd(Hhat, full_matrices=False)
        sigma = float(singular_values[0]) if singular_values.size else 0.0
        u = U[:, 0] if singular_values.size else np.zeros(self.C.shape[0], dtype=np.complex128)
        v = Vh[0, :].conj() if singular_values.size else np.zeros(self.B.shape[1], dtype=np.complex128)
        beta, gersh = self._beta(z)

        # Cheap rigorous-in-exact-arithmetic residual bound when beta is known:
        # ||C M^{-1} F|| <= ||C|| ||F||_F / beta.
        if beta is not None and beta > 0.0:
            cheap_bound = self.C_norm * float(np.linalg.norm(F, ord="fro")) / beta
            rel_est = relative_gain_error_bound(cheap_bound, sigma)
        else:
            cheap_bound = None
            rel_est = float("inf")  # forces correction-based estimation

        point = SweepPoint(
            z=complex(z),
            gain_reduced=sigma,
            correction_norm=0.0,
            remainder_bound=None,
            total_error_bound=cheap_bound,
            relative_error_estimate=float(rel_est),
            beta_lower_bound=beta,
            gershgorin_beta=gersh,
            primal_residual_frobenius=float(np.linalg.norm(F, ord="fro")),
            dual_weighted_indicator=0.0,
            dual_relative_residual=0.0,
            basis_dimension=self.basis_dimension,
            correction_solves=[],
            bound_kind="gershgorin_residual" if beta is not None else "correction_estimator_pending",
        )
        return point, F, Hhat, u, v

    def _correct_frequency(self, point: SweepPoint, F: ComplexArray, u: ComplexArray, v: ComplexArray):
        """Tighten one frequency's residual bound and return enrichment block."""
        z = point.z
        DX, G, solve_diags = self.solver.solve_block(z, F)
        deltaH = self.C @ DX
        correction_norm = float(np.linalg.norm(deltaH, 2))
        beta = point.beta_lower_bound
        remainder = None
        total_bound = None
        if beta is not None and beta > 0.0:
            remainder = self.C_norm * float(np.linalg.norm(G, ord="fro")) / beta
            total_bound = correction_norm + remainder
            rel_est = relative_gain_error_bound(total_bound, point.gain_reduced)
        else:
            rel_est = correction_norm / max(point.gain_reduced, np.finfo(float).tiny)

        # Dual-weighted residual for the current leading singular pair:
        # M(z)^* y = C^*u, and |u^*(H-Hhat)v| = |y^* F v|.
        dual_rhs = self.C.conj().T @ u
        dual_solver = ShiftedSystemSolver(
            self.A.getH().tocsr(), mode=self.precision,
            target_rtol=self.solver.target_rtol, low_rtol=self.solver.low_rtol,
            max_refinement_steps=self.solver.max_refinement_steps,
        )
        y, dual_residual, dual_diag = dual_solver.solve(np.conjugate(z), dual_rhs)
        dual_indicator = float(abs(np.vdot(y, F @ v)))
        dual_rel = float(np.linalg.norm(dual_residual) / max(np.linalg.norm(dual_rhs), np.finfo(float).tiny))
        self.solver.total_low_matvecs += dual_solver.total_low_matvecs
        self.solver.total_high_matvecs += dual_solver.total_high_matvecs

        point.correction_norm = correction_norm
        point.remainder_bound = remainder
        point.total_error_bound = total_bound
        point.relative_error_estimate = float(rel_est)
        point.dual_weighted_indicator = dual_indicator
        point.dual_relative_residual = dual_rel
        point.correction_solves = solve_diags + [dual_diag]
        point.bound_kind = "correction_plus_remainder" if beta is not None else "correction_estimator_only"
        return DX

    def _append_enrichment(self, W: ComplexArray) -> int:
        remaining = self.max_basis_dim - self.basis_dimension
        if remaining <= 0:
            return 0
        Q = orthonormalize_against(W, self.V)
        if Q.shape[1] == 0:
            return 0
        Q = Q[:, :remaining]
        AQ = np.asarray(self.A @ Q, dtype=np.complex128)
        self.basis_matvecs += Q.shape[1]
        self.V = np.column_stack((self.V, Q))
        self.AV = np.column_stack((self.AV, AQ))
        return int(Q.shape[1])

    def run(
        self,
        frequencies: npt.ArrayLike,
        relative_tolerance: float = 1e-6,
        max_adaptive_iterations: int = 16,
        enrich_block_columns: int | None = None,
    ) -> AdaptiveSweepResult:
        freqs = np.asarray(frequencies, dtype=float).reshape(-1)
        if freqs.size == 0:
            raise ValueError("at least one frequency is required")
        # Each call is a distinct sweep; retain the basis but reset the
        # per-sweep iteration history.
        self.iterations = []
        total_start = perf_counter()
        final_points: list[SweepPoint] = []
        reason = "maximum adaptive iterations reached"
        converged = False

        for iteration in range(max_adaptive_iterations + 1):
            iter_start = perf_counter()
            basis_dim_before = self.basis_dimension
            low_before = self.solver.total_low_matvecs
            high_before = self.solver.total_high_matvecs
            Hm, Bm, Cm = self._project()
            points: list[SweepPoint] = []
            residuals: list[ComplexArray] = []
            modes: list[tuple[ComplexArray, ComplexArray]] = []
            for omega in freqs:
                point, F, _, u, v = self._evaluate_frequency(1j * float(omega), Hm, Bm, Cm)
                points.append(point)
                residuals.append(F)
                modes.append((u, v))

            # If every frequency has a positive inverse-norm bound, first
            # check the inexpensive residual bound. If it already meets the
            # target, no correction solve is needed. Otherwise correct only
            # the worst frequency and use its sharper bound; other frequencies
            # retain their conservative Gershgorin bounds. Without beta we
            # correct every frequency and report estimators, not certificates.
            all_have_beta = all(p.beta_lower_bound is not None and p.beta_lower_bound > 0.0 for p in points)
            cheap_estimates = np.asarray([p.relative_error_estimate for p in points])
            candidate = int(np.argmax(cheap_estimates))
            DX = None
            if all_have_beta:
                if float(cheap_estimates[candidate]) > relative_tolerance:
                    DX = self._correct_frequency(points[candidate], residuals[candidate], *modes[candidate])
            else:
                correction_blocks = []
                for j, point in enumerate(points):
                    correction_blocks.append(self._correct_frequency(point, residuals[j], *modes[j]))
                candidate = int(np.argmax([p.relative_error_estimate for p in points]))
                DX = correction_blocks[candidate]

            estimates = np.asarray([p.relative_error_estimate for p in points])
            worst = int(np.argmax(estimates))
            max_est = float(estimates[worst])
            all_have_bounds = all(p.total_error_bound is not None for p in points)
            max_bound = (
                max(p.total_error_bound / max(p.gain_reduced, np.finfo(float).tiny) for p in points)
                if all_have_bounds else None
            )
            low_used = self.solver.total_low_matvecs - low_before
            high_used = self.solver.total_high_matvecs - high_before
            enrichment = 0
            if max_est <= relative_tolerance:
                converged = True
                reason = "goal-oriented transfer-error criterion satisfied"
            elif self.basis_dimension >= self.max_basis_dim:
                reason = "maximum basis dimension reached before tolerance"
            elif iteration == max_adaptive_iterations:
                reason = "maximum adaptive iterations reached before tolerance"
            else:
                if DX is None:
                    reason = "no correction direction was computed despite unmet tolerance"
                else:
                    block = DX
                    if enrich_block_columns is not None:
                        block = block[:, :max(1, int(enrich_block_columns))]
                    enrichment = self._append_enrichment(block)
                if enrichment == 0:
                    reason = "no numerically independent correction directions available"

            for j, point in enumerate(points):
                point.enrichment_rank = enrichment if j == candidate else 0
            self.iterations.append(
                AdaptiveIteration(
                    iteration=iteration,
                    basis_dimension=basis_dim_before,
                    basis_dimension_after=self.basis_dimension,
                    worst_frequency_index=candidate,
                    remaining_worst_frequency_index=worst,
                    selected_bound_kind=points[candidate].bound_kind,
                    selected_correction_norm=points[candidate].correction_norm,
                    selected_remainder_bound=points[candidate].remainder_bound,
                    selected_dual_weighted_indicator=points[candidate].dual_weighted_indicator,
                    selected_dual_relative_residual=points[candidate].dual_relative_residual,
                    max_relative_error_estimate=max_est,
                    max_relative_error_bound=max_bound,
                    total_low_precision_matvecs=low_used,
                    total_high_precision_matvecs=high_used,
                    enrichment_rank=enrichment,
                    elapsed_seconds=perf_counter()-iter_start,
                )
            )
            final_points = points
            if converged or reason != "maximum adaptive iterations reached":
                break

        return AdaptiveSweepResult(
            frequencies=[float(x) for x in freqs],
            points=final_points,
            iterations=self.iterations.copy(),
            converged=converged,
            stopping_reason=reason,
            basis_dimension=self.basis_dimension,
            basis_matvecs=self.basis_matvecs,
            total_seconds=perf_counter()-total_start,
            precision_mode=self.precision,
            error_control_mode=("conditional_gershgorin_bound" if all(p.total_error_bound is not None for p in final_points) else "correction_estimator_only"),
        )
