# Verified lower-bound module integration

## Research archive v0.2.0 — 9 December 2026

- Integrated a finite-dimensional sparse certificate module for
  `M(omega) = i*omega*E - A`.
- Added outward-rounded approximate-left-inverse certificates.
- Added anchor-to-interval singular-value perturbation certificates.
- Added a Hermitian-part/Gershgorin certificate valid at every real frequency
  under its stated structural assumptions.
- Added 13 dedicated tests and independent 90-digit mpmath spot checks for
  60 complex anchor matrices and 60 frequency samples over 12 non-Hermitian
  descriptor intervals.
- Updated the proof and technical report; distinguished certified results
  from independent sampled validation.

The module does not implement Rump's sparse factor-splitting algorithm, does
not supply a verified lower bound for every arbitrary matrix, and may return
an inconclusive result when its candidate inverse or structural bound is too
weak. A failed certificate is not evidence of singularity.
