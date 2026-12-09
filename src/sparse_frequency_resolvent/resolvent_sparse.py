#!/usr/bin/env python3
"""Sparse, frequency-dependent resolvent transfer solver.

The implementation never forms (z I - A)^{-1}.  It provides matrix-free
applications of H(z) and H(z)^*, Krylov singular-triplet estimation, primal
and adjoint residual monitoring, and optional GCROT(m,k) recycling across
related shifted systems.

The code is a research prototype.  Residual-based quantities are numerical
estimators unless accompanied by a verified bound on the inverse norm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres, gcrotmk, svds

ComplexArray = npt.NDArray[np.complex128]
FloatArray = npt.NDArray[np.float64]
SolverKind = Literal["gmres", "gcrotmk"]


@dataclass
class SolverConfig:
    method: SolverKind = "gmres"
    rtol: float = 1.0e-10
    atol: float = 0.0
    maxiter: int = 80
    restart: int = 24
    recycle_dim: int = 12
    gcrot_m: int = 24
    use_jacobi: bool = True


@dataclass
class SolveRecord:
    direction: str
    z: complex
    rhs_norm: float
    residual_norm: float
    relative_residual: float
    info: int
    sparse_matvecs: int
    krylov_steps: int
    elapsed_seconds: float


@dataclass
class ActionRecord:
    direction: str
    z: complex
    state_residual_norm: float
    state_relative_residual: float
    solve: SolveRecord


@dataclass
class SingularTriplet:
    z: complex
    sigma: float
    left: ComplexArray
    right: ComplexArray
    left_residual: float
    right_residual: float
    relative_left_residual: float
    relative_right_residual: float
    action_records: list[ActionRecord] = field(default_factory=list)
    svd_seconds: float = 0.0


class SparseResolventTransfer:
    """State-space transfer operator H(z)=C(zI-A)^(-1)B+D.

    Parameters
    ----------
    A : sparse square matrix
        State matrix.  Stored as CSR; its conjugate transpose is cached.
    B, C, D : array-like
        Input, output and direct-feedthrough matrices.
    config : SolverConfig
        Inner shifted-system solver configuration.
    input_factor : array-like, optional
        Right factor multiplying physical inputs, e.g. W_u^{-1/2}.
    output_factor : array-like, optional
        Left factor multiplying outputs, e.g. W_y^{1/2}.
        Supplying the two factors makes the implemented operator the
        corresponding weighted transfer map.

    Notes
    -----
    For gcrotmk, separate primal and adjoint recycle banks are maintained.
    The C-vectors in the GCROT recycle pairs are discarded between shifts so
    that they are recomputed for the new shifted operator; the U-vectors are
    retained.  This is important because z I - A changes with frequency.
    """

    def __init__(
        self,
        A: sp.spmatrix,
        B: npt.ArrayLike,
        C: npt.ArrayLike,
        D: npt.ArrayLike | None = None,
        config: SolverConfig | None = None,
        input_factor: npt.ArrayLike | None = None,
        output_factor: npt.ArrayLike | None = None,
    ) -> None:
        if not sp.issparse(A):
            raise TypeError("A must be a SciPy sparse matrix")
        A_csr = A.astype(np.complex128).tocsr()
        if A_csr.ndim != 2 or A_csr.shape[0] != A_csr.shape[1]:
            raise ValueError("A must be square")
        if not np.all(np.isfinite(A_csr.data)):
            raise ValueError("A contains non-finite entries")

        n = A_csr.shape[0]
        B0 = np.asarray(B, dtype=np.complex128)
        C0 = np.asarray(C, dtype=np.complex128)
        if B0.ndim != 2 or B0.shape[0] != n:
            raise ValueError("B must have shape (n, number_of_inputs)")
        if C0.ndim != 2 or C0.shape[1] != n:
            raise ValueError("C must have shape (number_of_outputs, n)")
        p, q = B0.shape[1], C0.shape[0]
        D0 = np.zeros((q, p), dtype=np.complex128) if D is None else np.asarray(D, dtype=np.complex128)
        if D0.shape != (q, p):
            raise ValueError("D must have shape (number_of_outputs, number_of_inputs)")

        Rin = np.eye(p, dtype=np.complex128) if input_factor is None else np.asarray(input_factor, dtype=np.complex128)
        Lout = np.eye(q, dtype=np.complex128) if output_factor is None else np.asarray(output_factor, dtype=np.complex128)
        if Rin.shape != (p, p):
            raise ValueError("input_factor must be square with size equal to number of inputs")
        if Lout.shape != (q, q):
            raise ValueError("output_factor must be square with size equal to number of outputs")

        self.A = A_csr
        self.AH = A_csr.getH().tocsr()
        self.B = np.asarray(B0 @ Rin, dtype=np.complex128)
        self.C = np.asarray(Lout @ C0, dtype=np.complex128)
        self.D = np.asarray(Lout @ D0 @ Rin, dtype=np.complex128)
        self.n = n
        self.p = p
        self.q = q
        self.config = config or SolverConfig()

        self._primal_CU: list[tuple[ComplexArray | None, ComplexArray]] = []
        self._adjoint_CU: list[tuple[ComplexArray | None, ComplexArray]] = []
        self.solve_records: list[SolveRecord] = []
        self.action_records: list[ActionRecord] = []
        self._last_primal: ActionRecord | None = None
        self._last_adjoint: ActionRecord | None = None
        self._last_primal_state: ComplexArray | None = None
        self._last_adjoint_state: ComplexArray | None = None
        self._last_adjoint_input: ComplexArray | None = None

    def reset_recycling(self) -> None:
        """Clear both GCROT recycle banks."""
        self._primal_CU.clear()
        self._adjoint_CU.clear()

    def reset_records(self) -> None:
        self.solve_records.clear()
        self.action_records.clear()
        self._last_primal = None
        self._last_adjoint = None
        self._last_primal_state = None
        self._last_adjoint_state = None
        self._last_adjoint_input = None

    @property
    def last_adjoint_state(self) -> ComplexArray | None:
        """Last state solving (z I - A)^* y = C^* w, if available."""
        return None if self._last_adjoint_state is None else self._last_adjoint_state.copy()

    def _shifted_operator(self, z: complex, adjoint: bool) -> tuple[LinearOperator, LinearOperator | None, npt.NDArray]:
        matrix = self.AH if adjoint else self.A
        shift = np.conjugate(z) if adjoint else z
        diagonal_A = matrix.diagonal()
        diagonal_M = shift - diagonal_A
        if np.any(np.abs(diagonal_M) == 0.0):
            raise np.linalg.LinAlgError("Jacobi preconditioner has a zero diagonal entry")

        matvec_counter = {"count": 0}

        def mv(x: ComplexArray) -> ComplexArray:
            matvec_counter["count"] += 1
            return shift * x - matrix @ x

        M_op = LinearOperator((self.n, self.n), matvec=mv, dtype=np.complex128)
        preconditioner = None
        if self.config.use_jacobi:
            inv_diag = 1.0 / diagonal_M
            preconditioner = LinearOperator(
                (self.n, self.n),
                matvec=lambda x, d=inv_diag: d * x,
                dtype=np.complex128,
            )
        return M_op, preconditioner, matvec_counter

    def _solve_shifted(self, rhs: npt.ArrayLike, z: complex, adjoint: bool = False) -> tuple[ComplexArray, SolveRecord]:
        b = np.asarray(rhs, dtype=np.complex128).reshape(-1)
        if b.shape != (self.n,):
            raise ValueError(f"rhs must have length {self.n}")
        direction = "adjoint" if adjoint else "primal"
        bnorm = float(np.linalg.norm(b))
        if bnorm == 0.0:
            zero = np.zeros_like(b)
            record = SolveRecord(direction, complex(z), 0.0, 0.0, 0.0, 0, 0, 0, 0.0)
            self.solve_records.append(record)
            return zero, record

        M_op, precond, counter = self._shifted_operator(complex(z), adjoint)
        start = perf_counter()
        method = self.config.method
        krylov_steps = 0
        if method == "gmres":
            def callback(_: object) -> None:
                nonlocal krylov_steps
                krylov_steps += 1

            x, info = gmres(
                M_op,
                b,
                M=precond,
                rtol=self.config.rtol,
                atol=self.config.atol,
                restart=self.config.restart,
                maxiter=self.config.maxiter,
                callback=callback,
                callback_type="pr_norm",
            )
        elif method == "gcrotmk":
            CU = self._adjoint_CU if adjoint else self._primal_CU

            def callback(_: object) -> None:
                nonlocal krylov_steps
                krylov_steps += self.config.gcrot_m

            x, info = gcrotmk(
                M_op,
                b,
                M=precond,
                rtol=self.config.rtol,
                atol=self.config.atol,
                maxiter=self.config.maxiter,
                m=self.config.gcrot_m,
                k=self.config.recycle_dim,
                CU=CU,
                discard_C=True,
                callback=callback,
                truncate="smallest",
            )
        else:
            raise ValueError(f"unknown solver method {method!r}")

        # Recompute the true residual using the sparse matrix, not a recursive
        # Krylov residual estimate.  This extra matvec is counted.
        residual = b - (complex(np.conjugate(z) if adjoint else z) * x - (self.AH if adjoint else self.A) @ x)
        counter["count"] += 1
        residual_norm = float(np.linalg.norm(residual))
        relative_residual = residual_norm / bnorm
        elapsed = perf_counter() - start
        record = SolveRecord(
            direction=direction,
            z=complex(z),
            rhs_norm=bnorm,
            residual_norm=residual_norm,
            relative_residual=relative_residual,
            info=int(info),
            sparse_matvecs=int(counter["count"]),
            krylov_steps=int(krylov_steps),
            elapsed_seconds=float(elapsed),
        )
        self.solve_records.append(record)
        if info != 0:
            raise RuntimeError(
                f"{method} failed for {direction} solve at z={z}: info={info}, "
                f"relative residual={relative_residual:.3e}"
            )
        # Do not silently accept a solver that claims convergence but whose
        # freshly recomputed residual is inconsistent with the requested tol.
        if relative_residual > max(50.0 * self.config.rtol, 10.0 * self.config.atol / bnorm, 5e-14):
            raise RuntimeError(
                f"true residual check failed for {direction} solve at z={z}: "
                f"relative residual={relative_residual:.3e}"
            )
        return np.asarray(x, dtype=np.complex128), record

    def apply_H(self, z: complex, v: npt.ArrayLike) -> ComplexArray:
        """Apply H(z) to v using one shifted sparse solve; no inverse is formed."""
        v0 = np.asarray(v, dtype=np.complex128).reshape(-1)
        if v0.shape != (self.p,):
            raise ValueError(f"v must have length {self.p}")
        rhs = self.B @ v0
        x, solve_record = self._solve_shifted(rhs, z, adjoint=False)
        y = self.C @ x + self.D @ v0
        resn = solve_record.residual_norm
        rec = ActionRecord("primal", complex(z), resn, resn / max(float(np.linalg.norm(rhs)), np.finfo(float).tiny), solve_record)
        self.action_records.append(rec)
        self._last_primal = rec
        self._last_primal_state = x.copy()
        return np.asarray(y, dtype=np.complex128)

    def apply_H_adjoint(self, z: complex, w: npt.ArrayLike) -> ComplexArray:
        """Apply H(z)^* to w using the adjoint shifted solve; no inverse is formed."""
        w0 = np.asarray(w, dtype=np.complex128).reshape(-1)
        if w0.shape != (self.q,):
            raise ValueError(f"w must have length {self.q}")
        rhs = self.C.conj().T @ w0
        y, solve_record = self._solve_shifted(rhs, z, adjoint=True)
        result = self.B.conj().T @ y + self.D.conj().T @ w0
        resn = solve_record.residual_norm
        rec = ActionRecord("adjoint", complex(z), resn, resn / max(float(np.linalg.norm(rhs)), np.finfo(float).tiny), solve_record)
        self.action_records.append(rec)
        self._last_adjoint = rec
        self._last_adjoint_state = y.copy()
        self._last_adjoint_input = w0.copy()
        return np.asarray(result, dtype=np.complex128)

    def linear_operator(self, z: complex) -> LinearOperator:
        """Return a matrix-free LinearOperator representing H(z)."""
        return LinearOperator(
            (self.q, self.p),
            matvec=lambda v: self.apply_H(z, v),
            rmatvec=lambda w: self.apply_H_adjoint(z, w),
            dtype=np.complex128,
        )

    def leading_singular_triplet(
        self,
        z: complex,
        svd_tol: float = 1.0e-8,
        svd_maxiter: int = 300,
        rng_seed: int = 1234,
        v0: npt.ArrayLike | None = None,
    ) -> SingularTriplet:
        """Estimate the leading singular triplet of H(z) matrix-free.

        ``v0`` is PROPACK's starting vector (a left-space vector for the
        transfer operator as exposed by SciPy).  Passing the previous
        frequency's left singular vector provides an inexpensive warm start
        for slowly varying frequency sweeps.
        """
        op = self.linear_operator(z)
        start_index = len(self.action_records)
        start = perf_counter()
        u, s, vh = svds(
            op,
            k=1,
            which="LM",
            solver="propack",
            tol=svd_tol,
            maxiter=svd_maxiter,
            return_singular_vectors=True,
            v0=None if v0 is None else np.asarray(v0, dtype=np.complex128),
            rng=np.random.default_rng(rng_seed),
        )
        elapsed = perf_counter() - start
        idx = int(np.argmax(s))
        sigma = float(np.real(s[idx]))
        left = np.asarray(u[:, idx], dtype=np.complex128)
        right = np.asarray(vh[idx, :].conj(), dtype=np.complex128)

        # Re-evaluate the two singular equations with the same matrix-free
        # actions.  These residuals include the accuracy of the inner solves.
        Hv = self.apply_H(z, right)
        Hstar_u = self.apply_H_adjoint(z, left)
        rleft = Hv - sigma * left
        rright = Hstar_u - sigma * right
        lnorm = float(np.linalg.norm(rleft))
        rnorm = float(np.linalg.norm(rright))
        action_subset = list(self.action_records[start_index:])
        return SingularTriplet(
            z=complex(z),
            sigma=sigma,
            left=left,
            right=right,
            left_residual=lnorm,
            right_residual=rnorm,
            relative_left_residual=lnorm / max(sigma, np.finfo(float).tiny),
            relative_right_residual=rnorm / max(sigma, np.finfo(float).tiny),
            action_records=action_subset,
            svd_seconds=float(elapsed),
        )

    def transfer_matrix_by_block_solves(self, z: complex) -> tuple[ComplexArray, ComplexArray, ComplexArray]:
        """Form the small transfer matrix from p shifted solves, never R(z,A).

        Returns (H_hat, X_hat, block_residual F), with
        M(z) X_hat = B - F.
        """
        X = np.empty_like(self.B)
        for j in range(self.p):
            X[:, j], _ = self._solve_shifted(self.B[:, j], z, adjoint=False)
        Hhat = self.C @ X + self.D
        F = self.B - (complex(z) * X - self.A @ X)
        return np.asarray(Hhat), np.asarray(X), np.asarray(F)

    def goal_oriented_transfer_correction(
        self,
        z: complex,
        X_hat: ComplexArray,
        block_residual: ComplexArray,
    ) -> tuple[ComplexArray, float, list[SolveRecord]]:
        """Estimate output error by solving M(z) DeltaX = F.

        Since H - H_hat = C M(z)^(-1) F, the returned correction matrix
        approximates the transfer-operator error.  Its spectral norm is an
        a-posteriori gain-error indicator.  It is not a formal certificate
        unless the correction solves are themselves rigorously bounded.
        """
        before = len(self.solve_records)
        deltaX = np.empty_like(X_hat)
        for j in range(self.p):
            deltaX[:, j], _ = self._solve_shifted(block_residual[:, j], z, adjoint=False)
        deltaH = self.C @ deltaX
        eta = float(np.linalg.norm(deltaH, ord=2))
        return np.asarray(deltaH), eta, self.solve_records[before:]

    def dual_weighted_residual_indicator(
        self,
        z: complex,
        left_mode: npt.ArrayLike,
        right_mode: npt.ArrayLike,
        block_residual: ComplexArray,
        adjoint_state: ComplexArray | None = None,
    ) -> tuple[complex, float, SolveRecord | None]:
        """Compute a dual-weighted residual indicator for a singular mode.

        For exact y solving M(z)^* y = C^* u, the projected output error is
            u^* (H-H_hat) v = y^* F v.
        The returned value uses the numerically computed adjoint solution.
        Its solve residual is returned separately; the scalar is an estimator,
        not a certified bound.
        """
        u = np.asarray(left_mode, dtype=np.complex128).reshape(-1)
        v = np.asarray(right_mode, dtype=np.complex128).reshape(-1)
        if adjoint_state is None:
            rhs = self.C.conj().T @ u
            y, record = self._solve_shifted(rhs, z, adjoint=True)
        else:
            y = np.asarray(adjoint_state, dtype=np.complex128).reshape(-1)
            if y.shape != (self.n,):
                raise ValueError("adjoint_state has incompatible length")
            record = None
        indicator = np.vdot(y, block_residual @ v)
        return complex(indicator), float(abs(indicator)), record


def run_triplet_sweep(
    system: SparseResolventTransfer,
    frequencies: npt.ArrayLike,
    svd_tol: float = 2.0e-7,
    svd_maxiter: int = 250,
    seed: int = 1234,
) -> list[SingularTriplet]:
    """Estimate leading triplets across a frequency sweep in the given order."""
    results: list[SingularTriplet] = []
    previous_left: ComplexArray | None = None
    for i, omega in enumerate(np.asarray(frequencies, dtype=float)):
        triplet = system.leading_singular_triplet(
            1j * float(omega),
            svd_tol=svd_tol,
            svd_maxiter=svd_maxiter,
            rng_seed=seed + i,
            v0=previous_left,
        )
        results.append(triplet)
        previous_left = triplet.left
    return results
