# Internal LAPACK SVD subset

This package contains the LAPACK 3.12.0 transitive dependency closure of
DGESDD, including reference BLAS and helper modules. Routine, module and generic
interface identifiers use the `fsk_svd_` prefix. Fixed source form is converted
to free form; numerical bodies, upstream comments and character literals are
retained. Native free-form helper sources retain their source form.

The implementation supports scikit-learn mixture sampling through NumPy's
divide-and-conquer SVD convention, without sign normalization. It requires no
external BLAS or LAPACK installation. This is an internal numerical dependency.
Original integration code remains MIT; these sources retain the BSD conditions
in LICENSE. PROVENANCE.json records the source archive hash, original/adapted
file hashes and symbol map. Reproduce the import with
`validation/import_svd_lapack.py` from the main repository.
