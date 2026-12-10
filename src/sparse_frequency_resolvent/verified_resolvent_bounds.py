"""Verified lower bounds for frequency-dependent sparse shifted operators.

The module certifies a lower bound for

    sigma_min(M(omega)),  M(omega) = 1j*omega*E - A,

using a sparse approximate left inverse X and outward-rounded Decimal
interval arithmetic.  It then extends an anchor-frequency bound to an entire
interval by the singular-value perturbation inequality.

The certificate is for the exact mathematical matrix whose coefficients are
the stored IEEE-754 values in A, E and X, and whose frequency/radius inputs are
the exact binary floating-point values supplied by the caller.

This is an approximate-inverse certificate.  It is not an implementation of
Rump's sparse factor-splitting algorithm; it is a simpler independently
checkable certificate which may fail (or be conservative) when a useful
sparse approximate inverse is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from typing import Iterable, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Directed-rounded real interval arithmetic
# ---------------------------------------------------------------------------


def _ctx_decimal(value: Decimal, precision: int, rounding: str) -> Decimal:
    # Unary plus applies the requested context and rounding mode.
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = rounding
        return +value


def _add_down(a: Decimal, b: Decimal, precision: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_FLOOR
        return a + b


def _add_up(a: Decimal, b: Decimal, precision: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_CEILING
        return a + b


def _sub_down(a: Decimal, b: Decimal, precision: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_FLOOR
        return a - b


def _sub_up(a: Decimal, b: Decimal, precision: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_CEILING
        return a - b


def _mul_down(a: Decimal, b: Decimal, precision: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_FLOOR
        return a * b


def _mul_up(a: Decimal, b: Decimal, precision: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_CEILING
        return a * b


def _div_down(a: Decimal, b: Decimal, precision: int) -> Decimal:
    if b <= 0:
        raise ValueError("denominator must be positive")
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.rounding = ROUND_FLOOR
        return a / b


def _sqrt_up(a: Decimal, precision: int) -> Decimal:
    if a < 0:
        raise ValueError("square root argument must be nonnegative")
    if a == 0:
        return Decimal(0)
    # Decimal.sqrt is correctly rounded using ROUND_HALF_EVEN regardless of
    # the context rounding mode. Taking next_plus() therefore gives a
    # guaranteed outward upper endpoint (at most one ulp wider than needed).
    with localcontext() as ctx:
        ctx.prec = precision
        root = a.sqrt()
        return root.next_plus(ctx)


@dataclass(frozen=True)
class _RI:
    lo: Decimal
    hi: Decimal

    @staticmethod
    def point(x: Decimal) -> "_RI":
        return _RI(x, x)


def _ri_add(a: _RI, b: _RI, p: int) -> _RI:
    return _RI(_add_down(a.lo, b.lo, p), _add_up(a.hi, b.hi, p))


def _ri_sub(a: _RI, b: _RI, p: int) -> _RI:
    return _RI(_sub_down(a.lo, b.hi, p), _sub_up(a.hi, b.lo, p))


def _ri_mul(a: _RI, b: _RI, p: int) -> _RI:
    lows = [_mul_down(x, y, p) for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
    highs = [_mul_up(x, y, p) for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
    return _RI(min(lows), max(highs))


def _ri_abs_upper(a: _RI) -> Decimal:
    return max(a.lo.copy_abs(), a.hi.copy_abs())


def _ri_square_upper(a: _RI, p: int) -> Decimal:
    m = _ri_abs_upper(a)
    return _mul_up(m, m, p)


@dataclass(frozen=True)
class _CI:
    re: _RI
    im: _RI

    @staticmethod
    def zero() -> "_CI":
        z = Decimal(0)
        return _CI(_RI.point(z), _RI.point(z))

    @staticmethod
    def point(z: complex) -> "_CI":
        # Decimal.from_float exactly represents the supplied binary64 value.
        z = complex(z)
        return _CI(
            _RI.point(Decimal.from_float(float(z.real))),
            _RI.point(Decimal.from_float(float(z.imag))),
        )


def _ci_add(a: _CI, b: _CI, p: int) -> _CI:
    return _CI(_ri_add(a.re, b.re, p), _ri_add(a.im, b.im, p))


def _ci_sub(a: _CI, b: _CI, p: int) -> _CI:
    return _CI(_ri_sub(a.re, b.re, p), _ri_sub(a.im, b.im, p))


def _ci_mul(a: _CI, b: _CI, p: int) -> _CI:
    ac = _ri_mul(a.re, b.re, p)
    bd = _ri_mul(a.im, b.im, p)
    ad = _ri_mul(a.re, b.im, p)
    bc = _ri_mul(a.im, b.re, p)
    return _CI(_ri_sub(ac, bd, p), _ri_add(ad, bc, p))


def _ci_abs_upper(a: _CI, p: int) -> Decimal:
    # The interval rectangle is enclosed by a disk of this radius.
    re2 = _ri_square_upper(a.re, p)
    im2 = _ri_square_upper(a.im, p)
    return _sqrt_up(_add_up(re2, im2, p), p)


def _real_scalar_interval(x: float) -> _RI:
    return _RI.point(Decimal.from_float(float(x)))


def _canonical_csr(M: sp.spmatrix, name: str) -> sp.csr_matrix:
    if not sp.issparse(M) or M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"{name} must be a square SciPy sparse matrix")
    out = M.astype(np.complex128).tocsr(copy=True)
    out.sum_duplicates()
    out.eliminate_zeros()
    if not np.all(np.isfinite(out.data.real)) or not np.all(np.isfinite(out.data.imag)):
        raise ValueError(f"{name} contains non-finite entries")
    return out


def _csr_rows_point(M: sp.csr_matrix) -> list[dict[int, _CI]]:
    rows: list[dict[int, _CI]] = []
    for i in range(M.shape[0]):
        row: dict[int, _CI] = {}
        for k in range(M.indptr[i], M.indptr[i + 1]):
            v = complex(M.data[k])
            if v != 0:
                row[int(M.indices[k])] = _CI.point(v)
        rows.append(row)
    return rows


def _frequency_shift_rows(
    A: sp.csr_matrix, E: sp.csr_matrix, omega: float, p: int
) -> list[dict[int, _CI]]:
    """Interval rows for the exact expression i*omega*E - A."""
    w = _real_scalar_interval(omega)
    ar = _csr_rows_point(A)
    er = _csr_rows_point(E)
    n = A.shape[0]
    result: list[dict[int, _CI]] = []
    zero = _CI.zero()
    for i in range(n):
        out: dict[int, _CI] = {}
        for j in set(ar[i]).union(er[i]):
            av = ar[i].get(j, zero)
            ev = er[i].get(j, zero)
            # i*w*(e_re + i*e_im) - (a_re + i*a_im)
            iw_e = _CI(
                _ri_mul(_RI.point(Decimal(-1)), _ri_mul(w, ev.im, p), p),
                _ri_mul(w, ev.re, p),
            )
            mv = _ci_sub(iw_e, av, p)
            if not (mv.re.lo == mv.re.hi == 0 and mv.im.lo == mv.im.hi == 0):
                out[j] = mv
        result.append(out)
    return result


def _matrix_norm_bounds_from_rows(
    rows: Sequence[dict[int, _CI]], p: int
) -> tuple[Decimal, Decimal, Decimal]:
    """Return upper bounds for ||M||_1, ||M||_inf and ||M||_2."""
    ncols = max((max(r.keys()) for r in rows if r), default=-1) + 1
    col_sums = [Decimal(0) for _ in range(ncols)]
    row_max = Decimal(0)
    for row in rows:
        rsum = Decimal(0)
        for j, value in row.items():
            mag = _ci_abs_upper(value, p)
            rsum = _add_up(rsum, mag, p)
            col_sums[j] = _add_up(col_sums[j], mag, p)
        row_max = max(row_max, rsum)
    col_max = max(col_sums, default=Decimal(0))
    norm2 = _sqrt_up(_mul_up(col_max, row_max, p), p)
    return col_max, row_max, norm2


def _point_matrix_norm_bounds(
    M: sp.csr_matrix, p: int
) -> tuple[Decimal, Decimal, Decimal]:
    return _matrix_norm_bounds_from_rows(_csr_rows_point(M), p)


def _left_residual_rows(
    M_rows: Sequence[dict[int, _CI]], X: sp.csr_matrix, p: int
) -> list[dict[int, _CI]]:
    """Compute an interval enclosure of I-XM without floating products."""
    n = X.shape[0]
    xrows = _csr_rows_point(X)
    zero = _CI.zero()
    one = _CI.point(1.0 + 0.0j)
    residual: list[dict[int, _CI]] = []
    for i in range(n):
        acc: dict[int, _CI] = {}
        for k, xik in xrows[i].items():
            if xik.re.lo == xik.re.hi == 0 and xik.im.lo == xik.im.hi == 0:
                continue
            for j, mkj in M_rows[k].items():
                term = _ci_mul(xik, mkj, p)
                acc[j] = _ci_add(acc.get(j, zero), term, p)
        # R = I - X M
        out: dict[int, _CI] = {}
        for j in set(acc).union({i}):
            value = _ci_sub(one if i == j else zero, acc.get(j, zero), p)
            if not (value.re.lo == value.re.hi == 0 and value.im.lo == value.im.hi == 0):
                out[j] = value
        residual.append(out)
    return residual


def _decimal_str(x: Decimal) -> str:
    return str(x)


@dataclass(frozen=True)
class InverseCertificate:
    """Verified certificate for sigma_min(M) >= beta_lower."""

    verified: bool
    eta_upper: str
    x_norm2_upper: str
    beta_lower: str | None
    residual_norm1_upper: str
    residual_norminf_upper: str
    x_norm1_upper: str
    x_norminf_upper: str
    precision_digits: int
    method: str
    message: str

    @property
    def beta(self) -> Decimal | None:
        return None if self.beta_lower is None else Decimal(self.beta_lower)


@dataclass(frozen=True)
class FrequencyIntervalCertificate:
    """Verified lower bound throughout [omega_center-radius, omega_center+radius]."""

    certified: bool
    omega_center: float
    radius: float
    beta_anchor_lower: str | None
    norm_E2_upper: str
    beta_interval_lower: str | None
    anchor_certificate: InverseCertificate
    message: str

    @property
    def beta_interval(self) -> Decimal | None:
        return None if self.beta_interval_lower is None else Decimal(self.beta_interval_lower)

    @property
    def left(self) -> float:
        return self.omega_center - self.radius

    @property
    def right(self) -> float:
        return self.omega_center + self.radius


@dataclass(frozen=True)
class FrequencyPerturbationCertificate:
    """Interval extension of an externally verified anchor lower bound."""

    certified: bool
    beta_anchor_lower: str
    radius: float
    norm_E2_upper: str
    beta_interval_lower: str
    precision_digits: int
    message: str

    @property
    def beta_interval(self) -> Decimal:
        return Decimal(self.beta_interval_lower)


@dataclass(frozen=True)
class BandCertificate:
    certified: bool
    omega_min: float
    omega_max: float
    intervals: tuple[FrequencyIntervalCertificate, ...]
    coverage_ok: bool
    message: str


def verify_left_inverse_lower_bound(
    M: sp.spmatrix,
    X: sp.spmatrix,
    *,
    precision_digits: int = 80,
) -> InverseCertificate:
    """Certify beta <= sigma_min(M) via an outward-rounded left residual.

    Let R = I-XM. The implementation computes interval enclosures for R
    using Decimal operations with directed rounding, then upper-bounds
    ||R||_2 by sqrt(||R||_1 ||R||_inf). It similarly upper-bounds ||X||_2.

    If eta >= ||R||_2 < 1 and mu >= ||X||_2, then

        sigma_min(M) >= (1-eta)/mu.

    A nonpositive or unavailable result is reported as failure, never as a
    certificate. The matrix X need not be an exact inverse; its stored
    floating-point coefficients are treated as exact input data.
    """
    if precision_digits < 30:
        raise ValueError("precision_digits must be at least 30")
    M_csr = _canonical_csr(M, "M")
    X_csr = _canonical_csr(X, "X")
    if X_csr.shape != M_csr.shape:
        raise ValueError("M and X must have the same square shape")

    p = int(precision_digits)
    M_rows = _csr_rows_point(M_csr)
    R_rows = _left_residual_rows(M_rows, X_csr, p)
    r1, rinf, eta = _matrix_norm_bounds_from_rows(R_rows, p)
    x1, xinf, mu = _point_matrix_norm_bounds(X_csr, p)

    if mu <= 0:
        return InverseCertificate(
            False, _decimal_str(eta), _decimal_str(mu), None,
            _decimal_str(r1), _decimal_str(rinf), _decimal_str(x1),
            _decimal_str(xinf), p, "outward-rounded approximate-left-inverse",
            "The supplied approximate inverse has zero norm.",
        )
    if eta >= 1:
        return InverseCertificate(
            False, _decimal_str(eta), _decimal_str(mu), None,
            _decimal_str(r1), _decimal_str(rinf), _decimal_str(x1),
            _decimal_str(xinf), p, "outward-rounded approximate-left-inverse",
            "The verified upper bound on ||I-XM||_2 is not below one.",
        )

    numerator = _sub_down(Decimal(1), eta, p)
    beta = _div_down(numerator, mu, p)
    if beta <= 0:
        return InverseCertificate(
            False, _decimal_str(eta), _decimal_str(mu), None,
            _decimal_str(r1), _decimal_str(rinf), _decimal_str(x1),
            _decimal_str(xinf), p, "outward-rounded approximate-left-inverse",
            "The computed lower bound is nonpositive.",
        )
    return InverseCertificate(
        True, _decimal_str(eta), _decimal_str(mu), _decimal_str(beta),
        _decimal_str(r1), _decimal_str(rinf), _decimal_str(x1),
        _decimal_str(xinf), p, "outward-rounded approximate-left-inverse",
        "Verified: sigma_min(M) is at least beta_lower.",
    )


def block_jacobi_inverse(
    M: sp.spmatrix, *, block_size: int = 1
) -> sp.csr_matrix:
    """Construct a sparse block-diagonal approximate inverse.

    Contiguous principal blocks are inverted in complex128. The resulting
    sparse X is only a candidate: no claim is made until it passes the
    outward-rounded verification in verify_left_inverse_lower_bound.
    """
    M_csr = _canonical_csr(M, "M")
    n = M_csr.shape[0]
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if int(block_size) == 1:
        diagonal = M_csr.diagonal()
        if np.any(diagonal == 0):
            raise ValueError("zero diagonal entry; diagonal inverse is unavailable")
        return sp.diags(1.0 / diagonal, format="csr", dtype=np.complex128)
    rows: list[int] = []
    cols: list[int] = []
    data: list[complex] = []
    for start in range(0, n, int(block_size)):
        stop = min(n, start + int(block_size))
        block = M_csr[start:stop, start:stop].toarray()
        try:
            inv_block = la.inv(block, check_finite=True)
        except la.LinAlgError as exc:
            raise ValueError(
                f"singular block [{start}:{stop}]; try a different block partition"
            ) from exc
        rr, cc = np.nonzero(inv_block)
        rows.extend((rr + start).tolist())
        cols.extend((cc + start).tolist())
        data.extend(inv_block[rr, cc].tolist())
    X = sp.csr_matrix((np.asarray(data, dtype=np.complex128), (rows, cols)), shape=(n, n))
    X.eliminate_zeros()
    return X


def _frequency_anchor_rows(
    A: sp.csr_matrix, E: sp.csr_matrix, omega: float, p: int
) -> list[dict[int, _CI]]:
    return _frequency_shift_rows(A, E, omega, p)


def _verify_frequency_anchor(
    A: sp.csr_matrix, E: sp.csr_matrix, omega: float, X: sp.csr_matrix,
    precision_digits: int,
) -> InverseCertificate:
    p = precision_digits
    M_rows = _frequency_anchor_rows(A, E, omega, p)
    R_rows = _left_residual_rows(M_rows, X, p)
    r1, rinf, eta = _matrix_norm_bounds_from_rows(R_rows, p)
    x1, xinf, mu = _point_matrix_norm_bounds(X, p)
    method = "outward-rounded approximate-left-inverse for i*omega*E-A"
    if mu <= 0 or eta >= 1:
        msg = "The verified approximate-inverse test did not establish eta < 1."
        beta_s = None
        ok = False
    else:
        beta = _div_down(_sub_down(Decimal(1), eta, p), mu, p)
        ok = beta > 0
        beta_s = _decimal_str(beta) if ok else None
        msg = "Verified frequency-anchor lower bound." if ok else "Nonpositive lower bound."
    return InverseCertificate(
        ok, _decimal_str(eta), _decimal_str(mu), beta_s,
        _decimal_str(r1), _decimal_str(rinf), _decimal_str(x1),
        _decimal_str(xinf), p, method, msg,
    )


def extend_verified_anchor_bound(
    beta_anchor_lower: Decimal | str | float,
    E: sp.spmatrix | None,
    radius: float,
    *,
    dimension: int | None = None,
    precision_digits: int = 80,
) -> FrequencyPerturbationCertificate:
    """Extend an externally verified anchor beta to an interval.

    This adapter allows a lower bound obtained from another verifier (for
    example, an external verified sparse-system package) to be propagated
    without requiring that verifier to expose its approximate inverse. The
    caller is responsible for ensuring that beta_anchor_lower is itself a
    valid lower bound for sigma_min(i*omega_center*E-A).

    The extension is beta_I = beta_anchor - radius*||E||_2, with the norm
    rounded upward and the result rounded downward. `dimension` is required
    only when E=None, which then denotes an identity matrix.
    """
    if precision_digits < 30:
        raise ValueError("precision_digits must be at least 30")
    radius = float(radius)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and nonnegative")
    if isinstance(beta_anchor_lower, Decimal):
        beta = beta_anchor_lower
    elif isinstance(beta_anchor_lower, str):
        beta = Decimal(beta_anchor_lower)
    else:
        beta = Decimal.from_float(float(beta_anchor_lower))
    if not beta.is_finite() or beta <= 0:
        raise ValueError("beta_anchor_lower must be finite and positive")

    if E is None:
        if dimension is None or dimension < 1:
            raise ValueError("dimension >= 1 is required when E=None")
        E_csr = sp.eye(int(dimension), format="csr", dtype=np.complex128)
    else:
        E_csr = _canonical_csr(E, "E")
        if dimension is not None and E_csr.shape != (dimension, dimension):
            raise ValueError("dimension does not match E")
    p = int(precision_digits)
    _, _, e2 = _point_matrix_norm_bounds(E_csr, p)
    variation = _mul_up(Decimal.from_float(radius), e2, p)
    beta_interval = _sub_down(beta, variation, p)
    ok = beta_interval > 0
    return FrequencyPerturbationCertificate(
        ok, str(beta), radius, _decimal_str(e2), _decimal_str(beta_interval), p,
        "Verified interval extension of the supplied anchor lower bound."
        if ok else
        "The perturbation estimate is nonpositive; subdivide or improve the anchor bound.",
    )


def certify_frequency_interval(
    A: sp.spmatrix,
    E: sp.spmatrix | None,
    omega_center: float,
    radius: float,
    *,
    X: sp.spmatrix | None = None,
    block_size: int = 1,
    precision_digits: int = 80,
) -> FrequencyIntervalCertificate:
    """Certify sigma_min(i*omega*E-A) > beta throughout an interval.

    At the anchor omega_center, a sparse approximate inverse X is verified.
    If X is omitted, a block-Jacobi inverse candidate is generated. The
    interval extension uses

        sigma_min(M(omega)) >= beta_anchor
                                  - radius * ||E||_2.

    The matrix norm ||E||_2 is bounded with outward-rounded row/column sums.
    """
    A_csr = _canonical_csr(A, "A")
    n = A_csr.shape[0]
    if E is None:
        E_csr = sp.eye(n, format="csr", dtype=np.complex128)
    else:
        E_csr = _canonical_csr(E, "E")
    if E_csr.shape != A_csr.shape:
        raise ValueError("A and E must have the same shape")
    omega_center = float(omega_center)
    radius = float(radius)
    if not np.isfinite(omega_center) or not np.isfinite(radius) or radius < 0:
        raise ValueError("omega_center must be finite and radius finite/nonnegative")
    p = int(precision_digits)
    if p < 30:
        raise ValueError("precision_digits must be at least 30")

    # Candidate generation is ordinary floating point; the candidate is not
    # trusted until its residual is enclosed with directed rounding below.
    M_candidate = (1j * omega_center) * E_csr - A_csr
    X_csr = block_jacobi_inverse(M_candidate, block_size=block_size) if X is None else _canonical_csr(X, "X")
    if X_csr.shape != A_csr.shape:
        raise ValueError("X must have the same shape as A")

    anchor = _verify_frequency_anchor(A_csr, E_csr, omega_center, X_csr, p)
    e1, einf, e2 = _point_matrix_norm_bounds(E_csr, p)
    if not anchor.verified or anchor.beta is None:
        return FrequencyIntervalCertificate(
            False, omega_center, radius, anchor.beta_lower, _decimal_str(e2),
            None, anchor, "Anchor frequency could not be certified.",
        )

    extension = extend_verified_anchor_bound(
        anchor.beta, E_csr, radius, precision_digits=p
    )
    if not extension.certified:
        return FrequencyIntervalCertificate(
            False, omega_center, radius, anchor.beta_lower, extension.norm_E2_upper,
            extension.beta_interval_lower, anchor,
            "Anchor is certified, but the interval perturbation bound is nonpositive; subdivide.",
        )
    return FrequencyIntervalCertificate(
        True, omega_center, radius, anchor.beta_lower, extension.norm_E2_upper,
        extension.beta_interval_lower, anchor,
        "Verified throughout the requested frequency interval.",
    )


def certify_frequency_band(
    A: sp.spmatrix,
    E: sp.spmatrix | None,
    intervals: Iterable[tuple[float, float]],
    *,
    approximate_inverses: Sequence[sp.spmatrix | None] | None = None,
    block_size: int = 1,
    precision_digits: int = 80,
) -> BandCertificate:
    """Certify a finite union of intervals and verify that it covers a band.

    Each input pair is (center, radius). The union must be contiguous. The
    reported omega_min/max are the outer endpoints of that union.
    """
    specs = list(intervals)
    if not specs:
        raise ValueError("at least one (center, radius) interval is required")
    if approximate_inverses is None:
        xs: list[sp.spmatrix | None] = [None] * len(specs)
    else:
        xs = list(approximate_inverses)
        if len(xs) != len(specs):
            raise ValueError("approximate_inverses must match the interval count")
    certs = tuple(
        certify_frequency_interval(
            A, E, center, radius, X=X, block_size=block_size,
            precision_digits=precision_digits,
        )
        for (center, radius), X in zip(specs, xs)
    )
    # Compare exact rational values of the binary64 inputs. This avoids
    # accidentally bridging a real one-ulp gap through rounded endpoint sums.
    endpoints = sorted(
        (Fraction.from_float(c.omega_center) - Fraction.from_float(c.radius),
         Fraction.from_float(c.omega_center) + Fraction.from_float(c.radius))
        for c in certs
    )
    lo, hi = endpoints[0][0], endpoints[-1][1]
    covered_to = endpoints[0][1]
    coverage_ok = True
    for left, right in endpoints[1:]:
        if left > covered_to:
            coverage_ok = False
            break
        covered_to = max(covered_to, right)
    coverage_ok = coverage_ok and covered_to >= hi
    all_certified = all(c.certified for c in certs)
    ok = coverage_ok and all_certified
    if not coverage_ok:
        message = "The supplied intervals do not form a contiguous cover."
    elif not all_certified:
        message = "The intervals cover the band, but at least one lower bound failed."
    else:
        message = "The complete frequency band is covered by verified positive lower bounds."
    return BandCertificate(ok, float(lo), float(hi), certs, coverage_ok, message)


@dataclass(frozen=True)
class HermitianPartCertificate:
    """Verified global-frequency bound from a positive Hermitian part."""

    verified: bool
    delta_lower: str | None
    minimum_gershgorin_lower: str
    rows: int
    precision_digits: int
    message: str

    @property
    def beta(self) -> Decimal | None:
        return None if self.delta_lower is None else Decimal(self.delta_lower)


def certify_all_real_frequencies_from_hermitian_part(
    A: sp.spmatrix,
    E: sp.spmatrix | None = None,
    *,
    precision_digits: int = 80,
) -> HermitianPartCertificate:
    """Certify sigma_min(i*omega*E-A) >= delta for every real omega.

    This structural route applies when E is exactly Hermitian (including
    E=None, interpreted as I). Then i*omega*E is skew-Hermitian and

        Herm(i*omega*E-A) = -(A+A*)/2.

    A directed-rounded Hermitian Gershgorin estimate supplies delta. If the
    minimum lower endpoint is positive, then for every x,

        ||(i*omega*E-A)x|| >= Re(x*((i*omega*E-A)x))/||x||
                           >= delta ||x||.

    Thus the bound holds for all real frequencies, not just an interval.
    The method may be conservative; failure to obtain delta>0 is not a
    statement that the shifted matrix is singular.
    """
    if precision_digits < 30:
        raise ValueError("precision_digits must be at least 30")
    A_csr = _canonical_csr(A, "A")
    n = A_csr.shape[0]
    if E is None:
        E_csr = sp.eye(n, format="csr", dtype=np.complex128)
    else:
        E_csr = _canonical_csr(E, "E")
    if E_csr.shape != A_csr.shape:
        raise ValueError("A and E must have the same shape")

    # Verify Hermitian symmetry exactly for the stored binary coefficients.
    erows_float = [
        {int(E_csr.indices[k]): complex(E_csr.data[k])
         for k in range(E_csr.indptr[i], E_csr.indptr[i + 1])}
        for i in range(n)
    ]
    for i in range(n):
        for j, value in erows_float[i].items():
            reverse = erows_float[j].get(i, 0.0 + 0.0j)
            if value != np.conjugate(reverse):
                return HermitianPartCertificate(
                    False, None, "-Infinity", n, precision_digits,
                    "E is not exactly Hermitian in its stored binary coefficients.",
                )

    p = int(precision_digits)
    arows = _csr_rows_point(A_csr)
    col_rows: list[dict[int, _CI]] = [dict() for _ in range(n)]
    for i, row in enumerate(arows):
        for j, value in row.items():
            col_rows[j][i] = value

    half_negative = _CI.point(-0.5 + 0.0j)
    zero = _CI.zero()
    min_lower: Decimal | None = None
    for i in range(n):
        indices = set(arows[i]).union(col_rows[i])
        diag_value: _CI | None = None
        radius_sum = Decimal(0)
        for j in indices:
            aij = arows[i].get(j, zero)
            aji = col_rows[i].get(j, zero)  # (A*)_ij = conj(A_ji)
            conj_aji = _CI(aji.re, _RI(-aji.im.hi, -aji.im.lo))
            herm = _ci_mul(_ci_add(aij, conj_aji, p), half_negative, p)
            if i == j:
                diag_value = herm
            else:
                radius_sum = _add_up(radius_sum, _ci_abs_upper(herm, p), p)
        if diag_value is None:
            diag_lower = Decimal(0)
        else:
            # The exact Hermitian diagonal is real; its interval real part
            # encloses that value.
            diag_lower = diag_value.re.lo
        row_lower = _sub_down(diag_lower, radius_sum, p)
        min_lower = row_lower if min_lower is None else min(min_lower, row_lower)

    if min_lower is None:
        min_lower = Decimal(0)
    verified = min_lower > 0
    return HermitianPartCertificate(
        verified, _decimal_str(min_lower) if verified else None,
        _decimal_str(min_lower), n, p,
        "Verified positive Hermitian-part Gershgorin margin for every real frequency."
        if verified else
        "The Hermitian-part Gershgorin test did not establish a positive margin.",
    )
