# Vendored L-BFGS-B numerical kernel

Sources from Jacob Williams lbfgsb 1.0.0, commit
bcb0ddc71ae1afdf5715ededaf9453aa704c2384. The original License.txt and fpm.toml
are retained. See the project THIRD_PARTY_NOTICES.md for authorship and scope.
PROVENANCE.json contains upstream file hashes after CRLF-to-LF normalization.
A local patch passes Iprint into lnsrlb so its ascent-direction diagnostic
respects Iprint<0. This print-control patch does not change numerical operations.
A second patch reconstructs real64 contiguous DDOT and DAXPY accumulation
from OpenBLAS SkylakeX, with retained OpenBLAS BSD notices. This changes
floating-point rounding to match the pinned SciPy backend more closely;
L-BFGS-B algorithm logic and termination tests are unchanged.
PROVENANCE.json retains upstream hashes and records the patched source hash.
This local fpm dependency supplies the optimizer for NCA and other estimators. It builds its own
Fortran BLAS/LINPACK helpers and requires no binary BLAS library or network.

Newton-CG integration also exposes the existing DCSRCH reverse-communication
line search. Its numerical body is unchanged; see PROVENANCE.json.

The optional ScipyTriangular flag selects a multiple-right-hand-side upper
transpose solve in formk, matching SciPy 1.15.3's DTRTRS call structure.
Batched diagonal reciprocal scaling and fused row updates retain Source
rounding for small factors. Single-RHS solving and the default optimizer
path retain their original arithmetic. Sigmoid calibration opts in; existing
GLM, Huber and logistic callers retain the default. Larger-factor and other
LAPACK/LINPACK rounding differences remain; this is not bitwise solver parity.


ScipyCholesky independently opts into row-oriented upper compact Cholesky
factors and defaults to false. Sigmoid calibration enables it together with
ScipyTriangular. The latter now observes the backend's 16/8/4/2/1 row blocks,
computing cross-block products before each within-block solve. These are
arithmetic adaptations, with no label tie or convergence tolerance changes.
OpenBLAS POTF2/TRSM and GEMV attribution is recorded in THIRD_PARTY_NOTICES.md.
