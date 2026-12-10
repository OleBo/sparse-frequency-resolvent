import numpy as np
import pytest
import scipy.sparse as sp

from sparse_frequency_resolvent.verified_resolvent_bounds import (
    block_jacobi_inverse,
    certify_all_real_frequencies_from_hermitian_part,
    certify_frequency_band,
    certify_frequency_interval,
    extend_verified_anchor_bound,
    verify_left_inverse_lower_bound,
)


def test_generic_complex_left_inverse_certificate_is_below_true_sigma_min():
    M = sp.csr_matrix(
        np.array([[2.0 + 1.0j, 3.0 - 0.5j], [0.2j, 1.5 - 0.1j]], dtype=np.complex128)
    )
    X = sp.csr_matrix(np.linalg.inv(M.toarray()))
    cert = verify_left_inverse_lower_bound(M, X, precision_digits=80)
    true_sigma = np.linalg.svd(M.toarray(), compute_uv=False)[-1]
    assert cert.verified
    assert float(cert.beta) > 0
    assert float(cert.beta) <= true_sigma * (1 + 1e-12)


def test_non_normal_triangular_bad_diagonal_inverse_rejected_and_block_inverse_passes():
    M = sp.csr_matrix(np.array([[1.0, 20.0], [0.0, 1.0]], dtype=np.complex128))
    X_bad = sp.eye(2, format="csr", dtype=np.complex128)
    bad = verify_left_inverse_lower_bound(M, X_bad)
    assert not bad.verified
    X_good = block_jacobi_inverse(M, block_size=2)
    good = verify_left_inverse_lower_bound(M, X_good)
    true_sigma = np.linalg.svd(M.toarray(), compute_uv=False)[-1]
    assert good.verified
    assert float(good.beta) <= true_sigma * (1 + 1e-12)


def make_chain(n=80):
    A = -4.0 * sp.eye(n, format="csr") + 3.0 * sp.diags(
        np.ones(n - 1), 1, shape=(n, n), format="csr"
    )
    E = sp.eye(n, format="csr")
    return A.tocsr(), E.tocsr()


def test_global_hermitian_part_certificate_for_dissipative_chain():
    A, E = make_chain(80)
    cert = certify_all_real_frequencies_from_hermitian_part(A, E)
    assert cert.verified
    assert float(cert.beta) <= 1.0
    assert float(cert.beta) > 0.999999999999


def test_frequency_interval_certificate_and_svd_validation():
    A, E = make_chain(60)
    cert = certify_frequency_interval(A, E, omega_center=0.5, radius=0.2)
    assert cert.certified
    beta = float(cert.beta_interval)
    for omega in np.linspace(0.3, 0.7, 9):
        M = 1j * omega * E.toarray() - A.toarray()
        sigma = np.linalg.svd(M, compute_uv=False)[-1]
        assert beta <= sigma * (1 + 2e-12)


def test_interval_subdivision_can_rescue_wide_interval():
    A, E = make_chain(40)
    wide = certify_frequency_interval(A, E, omega_center=0.0, radius=1.5)
    assert not wide.certified
    split = certify_frequency_band(
        A, E,
        [(-1.0, 0.5), (0.0, 0.5), (1.0, 0.5)],
    )
    assert split.coverage_ok
    assert split.certified
    assert all(c.beta_interval is not None and c.beta_interval > 0 for c in split.intervals)


def test_band_coverage_rejects_real_gap():
    A, E = make_chain(30)
    band = certify_frequency_band(A, E, [(-0.75, 0.25), (0.75, 0.25)])
    assert not band.coverage_ok
    assert not band.certified


def test_complex_descriptor_frequency_shift():
    A = sp.csr_matrix(np.array([[-2.0 + 0.2j, 0.1 - 0.3j], [0.0, -1.5 + 0.1j]]))
    E = sp.csr_matrix(np.array([[1.0, 0.1j], [-0.1j, 0.8]]))  # Hermitian
    cert = certify_frequency_interval(A, E, omega_center=0.8, radius=0.05, block_size=2)
    assert cert.certified
    for omega in np.linspace(0.75, 0.85, 5):
        M = 1j * omega * E.toarray() - A.toarray()
        sigma = np.linalg.svd(M, compute_uv=False)[-1]
        assert float(cert.beta_interval) <= sigma * (1 + 5e-12)


def test_hermitian_global_method_rejects_nonhermitian_E():
    A, _ = make_chain(10)
    E = sp.eye(10, format="csr", dtype=np.complex128).tolil()
    E[0, 1] = 0.2j
    E = E.tocsr()
    cert = certify_all_real_frequencies_from_hermitian_part(A, E)
    assert not cert.verified
    assert cert.beta is None


def test_near_singular_diagonal_matrix_positive_small_bound():
    M = sp.diags([1.0, 1e-9], format="csr", dtype=np.complex128)
    X = sp.diags([1.0, 1e9], format="csr", dtype=np.complex128)
    cert = verify_left_inverse_lower_bound(M, X, precision_digits=100)
    true_sigma = 1e-9
    assert cert.verified
    assert 0 < float(cert.beta) <= true_sigma * (1 + 1e-7)


def test_bad_approximate_inverse_fails_safely():
    M = sp.csr_matrix([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    X = sp.csr_matrix([[0.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    cert = verify_left_inverse_lower_bound(M, X)
    assert not cert.verified
    assert cert.beta is None


def test_hermitian_bound_does_not_depend_on_frequency():
    A, E = make_chain(30)
    cert = certify_all_real_frequencies_from_hermitian_part(A, E)
    assert cert.verified
    beta = float(cert.beta)
    for omega in [-1e4, -10.0, 0.0, 10.0, 1e4]:
        M = 1j * omega * E.toarray() - A.toarray()
        assert beta <= np.linalg.svd(M, compute_uv=False)[-1] * (1 + 1e-10)


def test_nonhermitian_descriptor_E_anchor_certificate():
    A = sp.csr_matrix(np.array([[-2.0, 0.1], [0.0, -1.5]], dtype=np.complex128))
    E = sp.csr_matrix(np.array([[1.0, 0.2j], [0.1, 0.8]], dtype=np.complex128))
    cert = certify_frequency_interval(A, E, omega_center=0.4, radius=0.05, block_size=2)
    assert cert.certified
    for omega in np.linspace(0.35, 0.45, 5):
        M = 1j * omega * E.toarray() - A.toarray()
        sigma = np.linalg.svd(M, compute_uv=False)[-1]
        assert float(cert.beta_interval) <= sigma * (1 + 5e-12)


def test_external_anchor_bound_extension():
    E = sp.eye(4, format="csr", dtype=np.complex128)
    ext = extend_verified_anchor_bound("1.5", E, 0.2, precision_digits=90)
    assert ext.certified
    assert float(ext.beta_interval) <= 1.3
    assert float(ext.beta_interval) > 1.299999999999
