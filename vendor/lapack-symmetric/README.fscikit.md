# Symmetric LAPACK subset

This package contains the LAPACK 3.12.0 transitive dependency closure of
DSYTRF, DSYTRS, DSYCON and DLAMCH, including their reference BLAS dependencies.
The routines retain their upstream numerical bodies and BSD notices. Defined
routine names use `fsk_sym_`; character literals identifying upstream algorithms
retain their original names. Fixed source form is converted to free form.

The subset provides upper/lower Bunch-Kaufman symmetric indefinite factorization,
solving and reciprocal condition estimation for sklearn Newton-Cholesky fitting.
It is independent of the separately namespaced ARPACK/L-BFGS-B dependencies.
Original fscikit-learn integration remains MIT; these routines retain LICENSE.

`PROVENANCE.json` records the upstream archive and original/adapted file hashes.
Reproduce the import with `validation/import_symmetric_lapack.py` from the main
repository. The default source archive is pinned and verified by SHA-256.
