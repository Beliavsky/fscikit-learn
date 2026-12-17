# Internal LAPACK SVD subset

This package contains the LAPACK 3.12.0 transitive dependency closure of
DGESDD, including reference BLAS and helper modules. Routine, module and generic
interface identifiers use the `fsk_svd_` prefix. Fixed source form is converted
to free form; numerical bodies, upstream comments and character literals are
retained. Native free-form helper sources retain their source form.

The implementation supports scikit-learn mixture sampling through NumPy's
divide-and-conquer SVD convention, without sign normalization. Ridge also uses
economy-size factors for its SVD solver and least-squares fallback. It requires no
external BLAS or LAPACK installation. This is an internal numerical dependency.
Original integration code remains MIT; these sources retain the BSD conditions
in LICENSE. PROVENANCE.json records the source archive hash, original/adapted
file hashes and symbol map. Reproduce the import with
`validation/import_svd_lapack.py` from the main repository.

DGEMV and DGER call sites use internal scalar translations of the OpenBLAS
0.3.29 SkylakeX update order, including explicit fused and unfused operations.
The complete reference BLAS bodies remain available for invalid-parameter
diagnostics. The adapters allocate no dense matrix copies and use a fixed
2048-element GEMV buffer. OPENBLAS-PROVENANCE.json records source URLs/hashes;
OPENBLAS-LICENSE and OPENBLAS-GER-LICENSE retain upstream conditions. The
reference importer records the call-site routing and reference definitions.


FactorAnalysis also uses economy DGESDD through sklearn_economy_svd. It
retains min(n_samples,n_features) right singular vectors without unconditional
feature-square storage, using the same retained dependency and notices.

DGESVD (QR-iteration SVD) is additionally retained for randomized_svd
svd_lapack_driver selection. GESVD-PROVENANCE.json records its pinned archive,
source and conversion hashes. Reproduce this incremental import with
validation/import_gesvd_lapack.py; the existing adapted dependencies are not
rewritten. The same retained LAPACK BSD license applies.

DSYEVR and its symmetric/tridiagonal eigenvalue dependency closure are also
retained for RidgeCV's Gram and covariance routes. EIGH-PROVENANCE.json records
36 incremental routine files, original/converted hashes, namespaces, archive
and license hashes. The same retained LAPACK BSD license applies. Reproduce
with validation/import_eigh_lapack.py; existing adapted dependencies are not
rewritten. The typed adapter requests all eigenvectors in ascending order,
uses the lower triangle and preserves caller inputs and complete IEEE status.

DGELSS/DRSCL and private QR/bidiagonal Householder callers are retained for TheilSen subset least squares.
GELSS-PROVENANCE.json records the pinned LAPACK 3.12.0 source archive and
converted hashes. Reproduce with validation/import_gelss_lapack.py. Existing
adapted dependencies remain unchanged; the same LAPACK BSD license applies.

The private TheilSen Householder path uses a Fortran transcription of the
OpenBLAS 0.3.28 x86-64 extended-precision NRM2 accumulation. Shared reference
DNRM2 and existing factorization callers are unchanged. NRM2-PROVENANCE.json
and OPENBLAS-NRM2-LICENSE retain source hashes and BSD conditions. The pinned Windows norm uses 53-bit significand rounding with a wide exponent;
a selected_real_kind(33,300) intermediate reproduces these rounding points. Other
compiler/architecture numerical differences remain subject to validation.


Dense unconstrained OLS uses DGELSD, DLALSD, DLALSA and DLALS0 through the
MIT sklearn_ols_lstsq adapter, reusing existing private SciPy-compatible QR/
bidiagonal norm callers. GELSD-PROVENANCE.json records original/converted
hashes and one bounds-only leading-dimension correction for all-zero singular
values. The common LAPACK BSD license applies; shared routines are unchanged.

OLS-BLAS-PROVENANCE.json and OPENBLAS-SMALL-GEMM-LICENSE attribute the scalar
bounded multi-target FMA prediction adapter to OpenBLAS 0.3.29's small NT GEMM
kernel/permit, Copyright (c) 2021, The OpenBLAS Project. This does not reproduce
all NumPy backend/layout dispatch choices; large products keep MATMUL.


BayesianRidge economy SVD uses the private fsk_svd_scipy_dgesdd entry, with
only identifier renames to retained SciPy-compatible Householder callers and
free-form continuation wrapping. SCIPY-SVD-PROVENANCE.json records source and
adaptation hashes; reproduce with validation/import_scipy_svd.py. Shared
DGESDD/factorization routines remain unchanged. LAPACK BSD and the retained
OpenBLAS NRM2 attribution apply; the typed adapter is MIT. Economy factorization
does not remove the public estimator's feature-square covariance allocation.


ARDRegression uses the EV-driver pinvh convention through DSYEV and four new
closure routines: DORGTR, DORGQL, DORG2L and DSTEQR. PINVH-PROVENANCE.json
records their pinned LAPACK 3.12.0 source and converted hashes; reproduce with
validation/import_pinvh_lapack.py. Existing adapted/shared routines are reused
without edits. The retained LAPACK BSD license applies, and the typed adapter
is MIT. Direct matrix tests include blocked and internal rescaling paths;
eight existing strict full-estimator ARD mismatches remain explicitly qualified.


Private ARD EV callers (DSYEV/DSYTRD/DSYTD2/DLATRD) route Householder generation
to the existing SciPy/OpenBLAS norm path; shared routines stay unchanged.
ARD-EV-PROVENANCE.json records retained-source/private hashes and identifier
renames; reproduce with validation/import_ard_ev.py. The same retained LAPACK
BSD and OpenBLAS NRM2 attribution applies. The estimator reuses existing typed
NumPy vector and bounded small-NT FMA matrix adapters. Four centered-wide strict
ARD comparisons remain unresolved and explicitly qualified in the current API.
