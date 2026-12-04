# Internal symmetric ARPACK subset

ARPACK-NG 3.9.1 and reference BLAS/LAPACK 3.9.1 support the scikit-learn
ARPACK solver contracts. Original source copyrights and BSD conditions are
retained in ARPACK-COPYING and LAPACK-LICENSE. See PROVENANCE.json for immutable
archive hashes, selected source paths/hashes and mechanical adaptations.

This is an internal numerical dependency. It requires no external BLAS,
LAPACK or ARPACK library. Symbols and COMMON blocks are namespaced to avoid
collisions. Only the symmetric real64 reverse-communication interface and its
transitive dependencies are included. Upstream ARPACK retains saved iteration
state and is not reentrant; callers must serialize its use within a process.
