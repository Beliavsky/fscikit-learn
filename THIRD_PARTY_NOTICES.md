## Dense RidgeClassifierCV automatic Gram routing

Dense square/wide classifier GCV follows sklearn 1.6.1 linear_model/_ridge.py
and its scipy.linalg.eigh route. Existing sklearn/SciPy BSD terms are retained.
Original typed dense/sparse spectral dispatch, owned storage, memory checks and
independent two-active-weight LOO diagnostics are MIT. Source hashes are recorded
in validation/ridge_classifier_dense_gram_sources.json.

## RidgeClassifier solver controls and scalar weights

RidgeClassifier constructor controls, solver selection and fitted iteration
metadata follow sklearn 1.6.1 linear_model/_ridge.py. Ensemble seed propagation
follows ensemble/_base.py. Native preprocessing and solvers reuse the already
attributed Ridge estimator backend. Original classifier bindings, scalar-weight
generics, constructor clones and typed search integration are MIT. Existing
sklearn/SciPy terms remain; hashes are in validation/ridge_classifier_solvers_sources.json.

## Sparse classifier GCV spectral ordering

The classifier GCV kernel locally orders its eigendecomposition in ascending
order, following the scipy.linalg.eigh convention used by sklearn 1.6.1
linear_model/_ridge.py. The coupled eigenvalue/eigenvector reorder is original
MIT integration; existing sklearn/SciPy BSD attribution and source hashes in
validation/ridge_class_cv_sparse_sources.json remain applicable.

## Sparse RidgeClassifier and RidgeClassifierCV

CSR/CSC classifier preprocessing, GCV Gram/covariance decomposition, effective
class/sample weighting and explicit sparse-CG folds follow sklearn 1.6.1
`linear_model/_ridge.py` and `_base.py` under existing BSD terms. Sparse-CG
reuses the already attributed Ridge solver; compressed storage uses existing
SciPy-compatible native adapters. Original matrix-output kernel, typed sparse
bindings and sparse row selection are MIT. Source hashes are recorded in
`validation/ridge_class_cv_sparse_sources.json`.

## RidgeClassifierCV registered scorers

Registered-score response selection, positive-label/domain checks and LOO
identity-classifier coding follow sklearn 1.6.1 `metrics/_scorer.py`,
`utils/_response.py` and `linear_model/_ridge.py`, retaining existing BSD terms.
Original typed dispatch, domain status handling and native scoring/clone
integration are MIT. Existing attributed metric kernels are reused. Source
hashes are recorded in `validation/ridge_class_cv_scoring_sources.json`.

## RidgeClassifierCV explicit folds and shared splitters

RidgeClassifierCV integer/iterable CV, full-target class weighting and
unweighted accuracy selection follow sklearn 1.6.1 `linear_model/_ridge.py`
and `model_selection/_search.py` under existing BSD terms. KFold and
StratifiedKFold are relocated unchanged to `sklearn_fold_splitters` for shared
classification/regression use, retaining sklearn split attribution. Original
typed fold plans, scalar-weight overloads and constructor clone/search adapters
are MIT. Source hashes are in `validation/ridge_class_cv_folds_sources.json`.

## RidgeCV decomposition mode controls

RidgeCV auto/svd/eigen routing, sparse covariance null-space truncation and
unpenalized intercept handling follow sklearn 1.6.1 `linear_model/_ridge.py`
under its existing BSD terms. Original typed controls, centered dense Gram
construction and native eigensolver integration remain MIT. Source
hashes are recorded in `validation/ridge_cv_gcv_mode_sources.json`.

## CSC RidgeCV typed storage adapters

CSC RidgeCV fitting, prediction and scoring use the existing attributed sklearn
RidgeCV/Ridge and R2 implementations through the native CSR backend. Original
CSC overloads and active-prefix conversion integration are MIT. sklearn 1.6.1
source hashes are in `validation/ridge_cv_csc_sources.json`; upstream terms
remain in `LICENSES/scikit-learn-COPYING` and the earlier notices below.

## CSR RidgeCV

Sparse LOO Gram/covariance decomposition, unpenalized intercept handling and
CV score selection follow scikit-learn 1.6.1 `linear_model/_ridge.py` under
its existing BSD terms. Original CSR traversal, Jacobi eigensolver integration,
rank-specific Fortran state and typed overloads are MIT. Source hashes are in
`validation/ridge_cv_sparse_sources.json`; retained sklearn terms are in
`LICENSES/scikit-learn-COPYING`.

## RidgeCV independent target penalties

Per-target LOO penalty selection follows scikit-learn 1.6.1
`linear_model/_ridge.py`. Existing sklearn BSD terms remain. Rank-specific
learned vectors and reuse of scalar native scoring/penalty-vector fitting are
original MIT integration. Source hashes are in
`validation/ridge_cv_per_target_sources.json`.

## Matrix-target RidgeCV

Shared-alpha multioutput RidgeCV follows scikit-learn 1.6.1
`linear_model/_ridge.py`, retaining existing sklearn BSD terms. Reusing native
per-target scoring paths, tensor storage and typed fit bindings are original
MIT integration. Source hashes are in `validation/ridge_cv_matrix_sources.json`.

## RidgeCV explicit cross-validation splits

Explicit RidgeCV folds follow scikit-learn 1.6.1 `linear_model/_ridge.py` and
`model_selection/_search.py`/`_validation.py`. Existing sklearn BSD terms remain.
Owned one-based split arrays, order-preserving validation and bounded native
fold-failure handling are original MIT integration. Source hashes are in
`validation/ridge_cv_splits_sources.json`.

## RidgeCV shared regression scorers

RidgeCV now uses the existing sklearn_named_metrics regression scorer registry,
following sklearn 1.6.1 `metrics/_scorer.py` and `linear_model/_ridge.py`.
Metric-domain fold failures follow `model_selection/_validation.py` error-score
handling. Existing sklearn BSD terms remain; native dispatch and typed domain
checks are original MIT integration. Source hashes are recorded in
`validation/ridge_cv_registry_sources.json`.

## RidgeCV scoring

Named RidgeCV scoring, default explicit-fold R2 and prediction-valued stored
results follow scikit-learn 1.6.1 `linear_model/_ridge.py`. Existing sklearn BSD
terms remain. Typed scorer selection and metric integration are original MIT
contributions. Source hashes are in `validation/ridge_cv_scoring_sources.json`.

## RidgeCV stored leave-one-out results

The optional per-observation RidgeCV error matrix follows scikit-learn 1.6.1
`linear_model/_ridge.py::_RidgeGCV.fit` and `_BaseRidgeCV.fit`, including
sample-weight scaling and retained results when storage is subsequently
disabled. Existing sklearn BSD terms apply. Optional Fortran storage and typed
shape/lifecycle adapters are original MIT integration. Source hashes are in
`validation/ridge_cv_results_sources.json`.

## Public weighted RidgeCV

The public weighted RidgeCV routes follow scikit-learn 1.6.1
`linear_model/_ridge.py` and `model_selection/_search.py`, retaining existing
terms in `LICENSES/scikit-learn-COPYING`. They reuse the previously attributed
native weighted LOO/SVD helper. Typed fit bindings, fitted-state transfer and
zero-mass fold bookkeeping are original MIT integration. Source hashes are
recorded in `validation/ridge_cv_weights_sources.json`.

## Finiteness validation

`src/sklearn_finiteness.f90` follows scikit-learn 1.6.1
`utils/validation.py` and `utils/_array_api.py`. The investigated internal
`utils/_isfinite.pyx` credits John Kirkham, Meekail Zain and Thomas Fan;
the public NumPy-wrapper path uses the global elementwise checks instead.
Existing scikit-learn BSD terms are retained
in `LICENSES/scikit-learn-COPYING`. Source and binary hashes are recorded
in `validation/finiteness_sources.json`. Typed rank dispatch, Fortran error
reporting and IEEE-state isolation are original MIT integration.

## Symmetry validation

`src/sklearn_symmetry.f90` follows scikit-learn 1.6.1
`utils/validation.py::check_symmetric`, NumPy 2.2.6 `isclose` and SciPy
1.15.3 `sparse/sparsetools/csr.h` canonical/general binary operations.
Retained terms are `LICENSES/scikit-learn-COPYING`, `LICENSES/numpy-COPYING`
and `LICENSES/scipy-sparsetools-BSD`. Source paths, revisions and hashes are
recorded in `validation/symmetry_sources.json`. Typed owned outputs, one-based
compressed storage and IEEE-state isolation are original MIT integration.

## Batch slice utilities

`src/sklearn_batches.f90` translates `gen_batches` and `gen_even_slices`
from scikit-learn 1.6.1 `sklearn/utils/_chunking.py`. Existing retained
scikit-learn BSD terms apply. Owned slice arrays, one-based inclusive bounds
and overflow-safe batch counting are original MIT integration. The validation
report records the installed reference source hash.

## CSC safe sparse dot

CSC routes in `src/sklearn_sparse_dot.f90` follow sklearn 1.6.1
`utils/extmath.py` and SciPy 1.15.3 `sparse/sparsetools/csc.h` dispatch,
including transposed CSR matrix multiplication and stored-column dense products.
Existing SciPy/SMMP BSD notices in `LICENSES/scipy-sparsetools-BSD` and sklearn
BSD terms remain. Original typed rank/format adapters are MIT contributions.
Pinned header provenance is recorded in `validation/csc_dot_sources.json`.

# Third-party notices and provenance

CSC overloads of inplace_column_scale and inplace_row_scale in
`src/sklearn_sparse_operations.f90` follow scikit-learn 1.6.1
`utils/sparsefuncs.py`. Active-prefix sharing and copy-pruning behavior follow
SciPy 1.15.3 `sparse/_csc.py`, `sparse/_compressed.py` and `_lib/_util.py`.
Existing sklearn/SciPy BSD terms apply. Native owned CSC traversal, typed
scale adapters and IEEE isolation remain original MIT integration. Reference
hashes are in validation/csc_scaling_provenance.json.

`src/sklearn_sparse_medians.f90` follows scikit-learn 1.6.1
`utils/sparsefuncs.py` csc_median_axis_0, _get_median and _get_elem_at_rank.
Existing sklearn BSD attribution applies. Raw duplicate/implicit-zero handling
and the direct central-value sum are retained. Typed CSC and IEEE-state
adapters are original MIT integration.

`src/sklearn_numpy_value_sort.f90` is a scalar Fortran adaptation of Intel
x86-simd-sort revision 9a1b616d5cd4eaf49f7664fb86ccc1d18bad2b8d, as used by
NumPy 2.2.6's value quicksort. Copyright (C) 2022 Intel Corporation and
Copyright (C) 2021 Serge Sans Paille; existing BSD terms are retained in
LICENSES/x86-simd-sort-BSD. Its comparator pair tables are generated from Bert
Dobbelaere's networks as shipped by that revision. The existing attributed
Microsoft STL fallback in sklearn_numpy_ordering is reused through a value
adapter; existing Apache-2.0 WITH LLVM-exception terms remain. NumPy dispatch
provenance retains the existing NumPy BSD notice. No SIMD intrinsics or C++ runtime is
required by the native implementation. Reference hashes and URLs are recorded
in validation/csc_median_provenance.json.

`src/sklearn_sparse_permutations.f90` follows scikit-learn 1.6.1
`utils/sparsefuncs.py` inplace_swap_row, inplace_swap_column and specialized
CSR/CSC row swaps. Existing sklearn BSD terms apply to translated portions,
including version-specific equal-segment duplication. Owned CSC storage,
one-based/negative-index adapters and active-prefix copies are original MIT
integration. CSC/CSR conversion order and compressed-prefix semantics follow
the existing attributed SciPy sparse interface; existing SciPy BSD notices
remain. Reference hashes are in validation/sparse_permutations_provenance.json.

`src/sklearn_graph.f90` follows scikit-learn 1.6.1 `utils/graph.py`
`single_source_shortest_path_length` graph/cutoff semantics. That Source file
credits NetworkX for its BFS algorithm. Existing sklearn BSD attribution applies;
the NetworkX BSD notice is retained in LICENSES/NetworkX-LICENSE.txt (from the
installed NetworkX 3.6.1 distribution). Queue traversal, typed dense/CSR adapters
and the one-based length-vector result are original MIT integration. Reference
file hashes are in validation/graph_paths_provenance.json. NetworkX is not a
runtime dependency of the Fortran package.

`sklearn_expected_sparse.f90` adapts scikit-learn 1.6.1
`metrics/cluster/_expected_mutual_info_fast.pyx` sparse contingency margins to
the existing attributed mixed-gamma kernel. Compact occupied-column indexing,
zero-margin extent preservation, integral raw-count validation and IEEE-state
preservation are original MIT code. Existing sklearn/SciPy/Cephes terms remain;
no dependency, estimator type or public algorithm extension is added.

The NMI/AMI and combined H/C/V adapters in `sklearn_cluster_information.f90`,
and the scalar H/C/V adapters in `sklearn_metrics.f90`, follow scikit-learn
1.6.1 `metrics/cluster/_supervised.py` label validation and parameter contracts.
The existing attributed integer and mixed-gamma calculations are unchanged.
Typed/ranked argument validation, exact label recoding and successful-call
IEEE-state preservation are original MIT integration. Existing sklearn,
NumPy, SciPy and Cephes terms remain; no dependency or public extension is added.

`src/sklearn_expected_information.f90` follows scikit-learn 1.6.1
`metrics/cluster/_expected_mutual_info_fast.pyx`, preserving the separate SciPy
`gammaln` numerator and libc `lgamma` denominator calculations and operation
order. Positive-integer log-factorial branches/coefficients follow SciPy 1.15.3
`special/xsf/cephes/gamma.h`, Cephes Math Library Release 2.2 (July 1992),
Copyright 1984, 1987, 1989, 1992 Stephen L. Moshier; the C++ translation is by
SciPy developers (2024). Complete retained terms are in
`LICENSES/scipy-cephes-gamma-BSD` and the existing sklearn/SciPy notices.
Factorial caching and `sklearn_expected_information_math.c` runtime adapters
are original MIT integration. The latter uses the Windows UCRT math functions
used by the pinned reference wheel, with standard C math on other platforms
and as a fallback. No Python/SciPy runtime is required. The project remains MIT
with retained third-party terms; no general special-function API is added.

`src/sklearn_cluster_information.f90` follows scikit-learn 1.6.1
`metrics/cluster/_supervised.py` typed contingency/entropy, ordered pair counts
and Fowlkes-Mallows contracts, with NumPy unique-category ordering and SciPy
CSR count layout. Existing sklearn/NumPy/SciPy BSD notices remain in `LICENSES/`.
`sklearn_cluster_information_integer` preserves the prior attributed backend
calculation text, changing only its module name and exporting two internal
histogram helpers. Typed real/complex category ordering, NaN normalization,
CSR result allocation and IEEE-state preservation are original MIT adapters.
The project remains MIT with retained third-party terms and no new dependency.

`src/sklearn_mutual_information_score.f90` follows scikit-learn 1.6.1
`metrics/cluster/_supervised.py` mutual information: contingency conversion,
nonzero cell and marginal reductions, integer outer products, epsilon cleanup
and clipping. SciPy 1.15.3 `sparse/_extract.py` / `_compressed.py` supply the
raw-CSR conversion and duplicate-summing contract; NumPy 2.2.6 supplies the
integer-cast, modular integer arithmetic and pairwise reduction contracts.
Existing sklearn, SciPy and NumPy BSD notices remain in `LICENSES/`.
Typed labels reuse the existing attributed label encoders. Compact occupied
row/column indexing, portable modular int64 arithmetic, immutable storage and
IEEE-state preservation are original MIT integration. Feature-selection MI
calculations remain unchanged. The project remains MIT with retained notices
and adds no runtime dependency.

`src/sklearn_rand_scores.f90` follows scikit-learn 1.6.1
`metrics/cluster/_supervised.py` Rand and adjusted Rand indices, using the
existing attributed compact `pair_confusion_matrix` and shared label encoders.
The original BSD notice remains in `LICENSES/scikit-learn-COPYING`.
Portable base-2**16 integer products/subtraction and correctly rounded binary64
conversion reproduce Python integer arithmetic without requiring an int128
compiler extension. Those helpers, typed-label bindings, empty-array handling,
IEEE-state preservation and bounded contingency storage are original MIT
integration. Existing sklearn/NumPy notices remain; no runtime dependency is
added and the project remains MIT with retained third-party terms.

`src/sklearn_cluster_scores.f90` follows scikit-learn 1.6.1
`metrics/cluster/_unsupervised.py` Calinski-Harabasz and Davies-Bouldin scores:
cluster means/dispersion, Euclidean scatter and centroid distances, near-zero
shortcuts and similarity aggregation. NumPy 2.2.6 pairwise reductions follow
`core/src/umath/loops_utils.h.src`; row-order means follow the C-order reference
array reduction. Existing sklearn and NumPy BSD notices remain in
`LICENSES/scikit-learn-COPYING` and `LICENSES/numpy-COPYING`.
`sklearn_cluster_metrics_core` shares the previously attributed silhouette
label/reduction helpers, with generalized diagnostics. Typed/ranked labels,
immutable input handling, scalar row-major dispersion reduction and IEEE-state
preservation are original MIT integration. The Euclidean engine retains its
existing attribution. The project remains MIT with retained notices and adds
no runtime dependency.

`src/sklearn_silhouette.f90` follows scikit-learn 1.6.1
`metrics/cluster/_unsupervised.py` and `metrics/pairwise.py`: per-cluster
bincount reductions, precomputed-diagonal tolerance, chunk identity rules,
NaN/infinity sanitization and seeded subset selection. Label encoding reuses
the existing attributed `preprocessing/_label.py` translation; permutation
sampling reuses the NumPy-compatible legacy RNG. NumPy 2.2.6 pairwise sums
follow `core/src/umath/loops_utils.h.src`. The sklearn and NumPy BSD notices
remain in `LICENSES/scikit-learn-COPYING` and `LICENSES/numpy-COPYING`.
Typed label/rank adapters, compact raw CSR indexing, integer merge sorting,
owned outputs and IEEE-state preservation are original MIT integration.
The internal data-derived parameter bridge reuses the already attributed
Mahalanobis precision implementation; existing public distance calculations
are retained unchanged. The project remains MIT with retained notices and
adds no runtime dependency.

`src/sklearn_missing_indicator.f90` follows scikit-learn 1.6.1
`impute/_base.py` MissingIndicator and `utils/_mask.py`: dense/CSR masks,
stored-entry comparisons, missing-only/all feature selection, new-missing
checks and output feature names. Sparse zero sentinels are rejected as in
Source. The project uses canonical numeric CSR instead of Source Boolean CSC;
duplicate true entries are combined with Boolean OR before numeric encoding.
Typed result methods, compact feature/row workspaces, original integer heap
sorting and input ownership are MIT integration. The sklearn BSD notice
remains in `LICENSES/scikit-learn-COPYING`. Existing imports through
`sklearn_knn_impute`, `sklearn_preprocessing` and `sklearn` are preserved.
No external code or runtime dependency is added; the project remains MIT
with its retained third-party notices.

KNNImputer's extended dispatch in `src/sklearn_knn_impute.f90` follows
scikit-learn 1.6.1 `impute/_knn.py`, `impute/_base.py` and
`neighbors/_base.py`: numeric missing markers, per-column potential donors,
NaN-distance fallback, callable metric/weight batching and inverse-distance
weights. Masked averages and pairwise reductions follow NumPy 2.2.6
`ma/extras.py`, `ma/core.py` and `core/src/umath/loops_utils.h.src`.
Donor partitioning reuses the already attributed `sklearn_numpy_ordering`
translation; its Intel x86-simd-sort and Microsoft STL notices remain retained.
Sklearn and NumPy BSD notices remain in `LICENSES/scikit-learn-COPYING` and
`LICENSES/numpy-COPYING`. Typed procedure pointers, owned training data,
explicit per-call memory budgets and IEEE-state preservation are original
MIT integration. The project remains MIT with retained third-party notices;
no external runtime dependency is added.

Public `pairwise_distances` in `src/sklearn_pairwise_distances.f90` follows
scikit-learn 1.6.1 `metrics/pairwise.py`, including validation, callable
self-pair symmetry, precomputed inputs and automatic metric parameters.
Scalar metrics and the Mahalanobis reduction follow SciPy 1.15.3
`spatial/src/distance_impl.h`, `distance_wrap.c` and `distance_metrics.h`.
Automatic covariance uses the existing attributed NumPy-compatible product;
the native LU and triangular-solve rounding adapters follow OpenBLAS 0.3.29
`lapack/getf2/getf2_k.c`, `kernel/x86_64/ddot.c`, `dgemv_n_4.c` and
`dgemv_n_microk_skylakex-4.c`. Their University of Texas at Austin (2009-2010)
and OpenBLAS Project (2014) BSD notices are retained in
`LICENSES/OpenBLAS-level3-BSD` and `LICENSES/OpenBLAS-LICENSE`.
The sklearn and SciPy BSD notices remain in `LICENSES/scikit-learn-COPYING`
and `LICENSES/scipy-COPYING`. Typed overloads, owned CSR results, callback
adapters and immutable-input integration are original MIT contributions.
The project remains MIT with these retained notices; no external runtime
dependency is added. Existing estimator distance arithmetic is retained in
the internal `sklearn_model_distances` module.

AdaBoost's expanded CART controls follow sklearn 1.6.1
`ensemble/_weight_boosting.py`, `ensemble/_base.py` and `tree/_classes.py`.
AdaBoost.R2 reuses the existing shared tree translation and follows Source
masked loss reduction, cumulative weighted medians, explicit-base seed ordering
and weighted RegressorMixin scores. Typed setters, constructor-mode storage,
registry/search integration and controlled finite-parameter diagnostics are
original MIT contributions. Existing sklearn/NumPy BSD notices remain retained.

Classic boosting validation stopping follows scikit-learn 1.6.1
`ensemble/_gb.py` `BaseGradientBoosting.fit` and `_fit_stages`: training/holdout
partitioning, pre-split weighted class validation, the circular loss window,
warm validation-stage order and history trimming. Seeded and stratified splits
reuse the existing translation of `model_selection/_split.py` and
`utils/extmath.py` `_approximate_mode`. Typed controls, clone/search integration
and native zero-for-None adaptation are original MIT contributions. Existing
sklearn/NumPy notices remain retained; no external implementation is imported.

Typed minimum sample counts for CART/ExtraTree, random forests/ExtraTrees and
classic gradient boosting follow scikit-learn 1.6.1 `tree/_classes.py`
`BaseDecisionTree._fit`: fractional counts use the ceiling of the full input
row count, split counts have a minimum of two, and each split must accommodate
both minimum-size leaves. `ensemble/_forest.py` and `ensemble/_gb.py` supply
full-input propagation with masked/multiplicity sample weights. Typed storage,
overloaded setters and search adapters are original MIT contributions. The
existing BSD notice is retained in `LICENSES/scikit-learn-COPYING`.

Classic gradient boosting in `src/sklearn_classic_gradient_boosting.f90`
follows sklearn 1.6.1 `ensemble/_gb.py`, `_loss/loss.py`, `_loss/_loss.pyx.tp`,
`_loss/link.py`, `dummy.py` and `utils/stats.py`: shared RandomState tree fitting,
regression loss gradients and terminal-region updates, weighted percentiles,
weighted classification Newton updates and initialization, and raw impurity
aggregation. Weighted class priors and zero-weight class retention also follow
`utils/multiclass.py` class_distribution and `ensemble/_gb.py` _encode_y.
Stochastic sampling follows `ensemble/_gradient_boosting.pyx`
`_random_sample_mask`; in-bag terminal updates, weighted Huber threshold timing,
and OOB loss histories follow `ensemble/_gb.py` `_fit_stage`/`_fit_stages`.
Warm-state retention, initializer/link reuse and history resizing follow
`BaseGradientBoosting.fit`, `_resize_state` and `_raw_predict_init`; NumPy
`resize` supplies the cyclic history convention. Internal non-finite gradient
stumps follow the unchecked regression-tree path used by `_fit_stage`.
Native parameter-preserving clone reset helpers are original MIT code.
The binary logit adapter follows SciPy 1.15.3
[`special/xsf/log_exp.h`](https://github.com/scipy/scipy/blob/v1.15.3/scipy/special/xsf/log_exp.h).
Sklearn/SciPy BSD notices remain in `LICENSES/scikit-learn-COPYING` and
`LICENSES/scipy-COPYING`. Existing NumPy ordering/reduction notices apply to
the reused native helpers. Typed APIs, diagnostics and registry integration
are original MIT contributions; no external runtime dependency is added.

Typed feature budgets for CART/ExtraTree and random-forest/ExtraTrees models
follow scikit-learn 1.6.1 `tree/_classes.py` max_features resolution, including
fraction truncation, square root, base-two logarithm and positive oversized
integer budgets; `ensemble/_forest.py` supplies per-tree/warm-start propagation.
`src/sklearn_tree_features.f90` provides original MIT typed storage and native
None/default adapters. Existing sklearn BSD notices remain retained in
`LICENSES/scikit-learn-COPYING`. No external implementation is imported.

Fractional forest bootstrap counts follow scikit-learn 1.6.1
`ensemble/_forest.py` (`_get_n_samples_bootstrap`): fraction validation,
nearest-even rounding, a minimum of one draw and warm-start regeneration.
The typed `set_max_samples` overloads and search dispatch are native MIT
integration. The retained scikit-learn BSD notice applies; no dependency is added.

The investigation of Windows libgfortran locale-name lifetime failures was
informed by Julien Marrec's upstream report for GCC PR128183 and
https://github.com/jmarrec/libgfortran-ucrt-setlocale. The optional
`validation/windows_locale_copy.c` interposer is original MIT validation code;
no GCC runtime source or upstream reproducer code is included in the library.

Warm-start forests in `src/sklearn_ensemble.f90` follow scikit-learn 1.6.1
`ensemble/_forest.py` retained-estimator growth, skipped random-state draws,
unchanged-count fitting and cached/recomputed OOB state; unfitted clone
semantics follow `base.py` for search and feature selection. Tree-array value
preservation, typed geometry guards and interfaces are native MIT integration.
The existing sklearn BSD notice in `LICENSES/scikit-learn-COPYING` remains.

Joint classification forests and OOB estimates in `src/sklearn_ensemble.f90`
follow scikit-learn 1.6.1 `ensemble/_forest.py`: global per-output label encoding,
shared component trees, seeded bootstraps, class-weight expansion, probability
aggregation and OOB subset accuracy/target restrictions. Per-output factors
reuse the attributed `utils/class_weight.py` translation. Existing sklearn BSD
notices remain in `LICENSES/scikit-learn-COPYING`. Typed ragged probabilities,
owned samples, matrix interfaces and explicit bootstrap configuration are MIT
integration; no external implementation or additional dependency is imported.

Joint regression forests and OOB estimates in `src/sklearn_ensemble.f90`
follow scikit-learn 1.6.1 `ensemble/_forest.py`: shared output trees, seeded
bootstrap generation, sample-weight multiplicities, unsampled-row prediction
averages, feature-importance aggregation and unweighted OOB R2. The native
matrix, owned-sample and explicit-bootstrap adapters are MIT. The existing
scikit-learn BSD notice in `LICENSES/scikit-learn-COPYING` applies to these
adaptations; the project remains MIT with the retained third-party notices.

Joint classification in `src/sklearn_tree.f90` follows sklearn 1.6.1
`tree/_criterion.pyx` ClassificationCriterion/Gini/Entropy per-output class
counts and averaged impurities, `tree/_classes.py` label encoding and ragged
probability results, and the previously attributed splitter/pruning kernels.
Scikit-learn BSD-3-Clause notices are retained in `LICENSES/scikit-learn-COPYING`.
Owned label sets, packed node probability vectors and typed matrix/ragged
Fortran adapters are native MIT integration. No dependency or extension
algorithm is added.

Joint regression in `src/sklearn_tree.f90` follows sklearn 1.6.1
`tree/_criterion.pyx` multioutput RegressionCriterion/MSE/FriedmanMSE/MAE/Poisson
statistics, split proxies, output averaging and weighted-median streams;
`tree/_classes.py` target validation and uniform-average regression scores;
and the previously attributed splitter and pruning kernels. Existing
scikit-learn BSD-3-Clause notices remain in `LICENSES/scikit-learn-COPYING`.
Owned output vectors and typed Fortran matrix fit/prediction overloads are
native MIT integration, with no added dependency or extension algorithm.

`src/sklearn_dbscan.f90` adapts scikit-learn 1.6.1 `cluster/_dbscan.py`
signed neighborhood weights, sparse precomputed diagonal handling, fitted
outputs and `cluster/_dbscan_inner.pyx` depth-first expansion by Lars Buitinck
(BSD-3-Clause). Sparse diagonal/canonicalization behavior follows SciPy 1.15.3
`sparse/_compressed.py` (`_setdiag`/`_insert_many`) and `sparsetools/csr.h`;
NumPy 2.2.6 pairwise summation
conventions follow the existing attributed scalar adapters. Existing sklearn,
SciPy and NumPy BSD notices in `LICENSES` are retained. Owned dense/CSR Fortran
storage, typed overloads and backend integration are native MIT contributions.

Original fscikit-learn contributions are licensed under the MIT License in
`LICENSE`. This project license does not replace third-party licenses:
scikit-learn-derived portions retain the BSD-3-Clause terms and copyright
notices below and in `LICENSES/scikit-learn-COPYING`. Distributors must retain
both the project MIT license and the applicable upstream notices.

This package is a native Fortran adaptation of a subset of scikit-learn APIs and
algorithms. The reference baseline is the locally installed scikit-learn 1.6.1,
copyright (c) 2007-2024 The scikit-learn developers, BSD-3-Clause. Its license is
retained in `LICENSES/scikit-learn-COPYING`. No scikit-learn DLL, Cython extension,
Python runtime, NumPy binary, or SciPy binary is distributed by this project.

The sklearn adaptations use dense real64 Fortran arrays. Explicitly identified
vendored kernels below retain their upstream implementations. In particular
the Ledoit-Wolf and OAS shrinkage formulas are adapted from
`sklearn/covariance/_shrunk_covariance.py`. Reference comparisons invoke the
installed Python package only from the validation scripts.

Reference paths by module:

| Fortran module | scikit-learn reference |
| --- | --- |
| ridge_solver | sklearn 1.6.1 linear_model/_sag.py and _sag_fast.pyx.tp squared-loss SAG/SAGA draws, gradient memory, lagged updates, weight scaling, intercept updates and stopping (authors Danny Sullivan, Tom Dupre la Tour, Arthur Mensch, Arthur Imbert and Joan Massich); utils/_seq_dataset.pyx.tp and _random.pxd sample-with-replacement/xorshift conventions; linear_model/_ridge.py public ridge solver dispatch, weighting, SVD/Cholesky/CG/LSQR and positive objective; SciPy 1.15.3 sparse/linalg/_isolve/lsqr.py bidiagonalization, rotations and stopping tests (BSD, LICENSES/scipy-COPYING and LICENSES/lsqr-BSD.txt, copyright 2006 Systems Optimization Laboratory; original algorithm C. C. Paige and M. A. Saunders, Python translation Jeffery Kline with Mridul Aanjaneya and Bob Myhill, SciPy adaptation Stefan van der Walt). Positive optimization reuses the attributed vendored L-BFGS-B kernel. Native typed dense/CSR operators and result adapters are MIT |
| pairwise_reductions | sklearn 1.6.1 metrics/pairwise.py pairwise_distances_argmin/min, _pairwise_callable and fallback reductions; metrics/_pairwise_distances_reduction/_argkmin.pyx.tp ordered Gram/heap conventions; metrics/_dist_metrics.pyx.tp reduced Minkowski/Euclidean/Haversine distances, including the pinned CSR coordinate convention; utils/_heap.pyx finite sentinel and comparison contracts. Native streaming row views, typed dense/CSR adapters and IEEE-state preservation are MIT; existing attributed NaN-Euclidean kernel is reused |
| nnls / linear_model / weighted_linear | sklearn 1.6.1 linear_model/_base.py positive LinearRegression centering/rescaling, _ridge.py positive Ridge objective, _coordinate_descent.py positive ElasticNet/Lasso/CV; SciPy 1.15.3 optimize/_cython_nnls.pyx Lawson-Hanson active sets, QR insertion/removal and iteration accounting (BSD, LICENSES/scipy-COPYING); LAPACK 3.12.0 DLARFGP/DLARTGP reflector/rotation conventions (LICENSES/lapack-LICENSE, University of Tennessee, University of California Berkeley, University of Colorado Denver, NAG Ltd.). Native scaled reflector, checked ranges and correction of the stale last QR-tail entry in SciPy 1.15.3. Research: C. L. Lawson and R. J. Hanson, Solving Least Squares Problems (1974) |
| nmf_mu / decomposition | decomposition/_nmf.py _fit_multiplicative_update, _multiplicative_update_w/h, _beta_divergence and NMF fixed-H initialization; float32-epsilon denominator conventions, float64 factor cutoffs, ten-iteration stopping and sklearn 1.6.1 cached KL/L1 transform behavior. Research: D. D. Lee and H. S. Seung (2001), multiplicative NMF; C. Fevotte and J. Idier (2011), beta-divergence MM. Existing attributed NNDSVD/legacy-RNG initializer; original native checked real64 arithmetic |
| decomposition (coordinate-descent NMF) | decomposition/_nmf.py NMF initialization, regularization scaling, alternating coordinate sweeps, projected-gradient stopping and fixed-component transform; decomposition/_cdnmf_fast.pyx projected coordinate update order and zero-Hessian handling. Reuses the attributed MiniBatchNMF NNDSVD initializer and NumPy-compatible legacy RNG. Native finite working-range diagnostics |
| graphical_lasso_cv (covariance) | covariance/_graph_lasso.py refined CV grids and warm-start paths; covariance/_empirical_covariance.py likelihood and alpha-zero baseline; linear_model/_cd_fast.pyx zero-diagonal CD skip; model_selection/_split.py KFold; shared native Jacobi and IEEE environment helpers |
| ordinal_encoding | preprocessing/_encoders.py numeric OrdinalEncoder, category grouping and inverse index conventions; utils/_encode.py counting contracts; shared native numeric category container from target_encoding |
| target_encoding | preprocessing/_target_encoder.py, preprocessing/_target_encoder_fast.pyx, preprocessing/_encoders.py numeric categories and empirical Bayes encodings; model_selection/_split.py cross-fitting; existing NumPy legacy RNG backend |
| tsne / tsne_core / trustworthiness | manifold/_t_sne.py exact TSNE and trustworthiness; metrics/pairwise.py input distance dispatch and neighbors/_base.py training-neighbor/self-exclusion contracts; base.py ClassNamePrefixFeaturesOutMixin output names; pipeline.py terminal fit/fit_transform and model_selection/_search.py cloning/parameter contracts; manifold/_utils.pyx perplexity search; existing legacy RNG, randomized SVD and NumPy pairwise reduction backends |
| resampling | model_selection/_split.py random/group/stratified holdouts, repeated folds and exhaustive combinations; utils/extmath.py _approximate_mode quotas and random tie breaking; existing NumPy legacy RNG backend |
| cluster_information | metrics/cluster/_supervised.py normalized/adjusted MI averages and signed epsilon denominator, Fowlkes-Mallows, contingency smoothing/order, ordered pair orientation, entropy and homogeneity/completeness/weighted V-measure conventions; _expected_mutual_info_fast.pyx hypergeometric expected MI with log factorials. Native heap-sorted observed cells, int64 counts, cached intrinsic log-gamma and explicit validation; existing H/C/V metric wrappers delegate to this backend |
| mutual_info | feature_selection/_mutual_info.py Kraskov continuous/continuous and Ross continuous/discrete nearest-neighbor MI, singleton removal, adaptive class-wise neighbor counts, scaling and seeded Gaussian jitter; neighbors/_base.py auto backend rule and metrics/_pairwise_distances_reduction/_argkmin.pyx.tp ordered Euclidean Gram terms; _univariate_selection.py r_regression moment and IEEE contracts; metrics/cluster/_supervised.py mutual_info_score contingency/log/epsilon rules. Native pair selection and integer harmonic digamma differences; source-compatible scalar-seeded legacy Gaussian stream |
| label_binarization | preprocessing/_label.py LabelBinarizer sorted target classes, binary/query-dependent output width, configurable positive/negative labels, threshold and clipped-argmax inverse contracts, dense/CSR indicator fitting and explicit CSR encoding/indicator inverse adapters; utils/multiclass.py raw sparse indicator classification and fitted input-format state. MultiLabelBinarizer discovered/configured class order, duplicate/unknown label handling, dense indicators and inverse set ordering. Native integer ragged label_set representation; explicit diagnostics for unsupported vector inverse scores and source single-class positive-index failure |
| polynomial_count_sketch | kernel_approximation.py PolynomialCountSketch index/sign draw order, augmented polynomial features, count sketches, FFT product/inverse and live transform-control semantics; native legacy RandomState helper described below; FFT kernels separately attributed to SciFort below |
| univariate_selection | feature_selection/_univariate_selection.py ANOVA/regression/chi-square score and p-value contracts, percentile/NaN/tie rules, FPR, Benjamini-Hochberg FDR, Bonferroni FWE and generic mode selection; feature_selection/_base.py support, projection and inverse conventions; NumPy 2.2.6 lib/_function_base_impl.py percentile interpolation semantics. Native beta continued fraction (modified Lentz) from [NIST DLMF 8.17.22-23](https://dlmf.nist.gov/8.17#v), symmetry 8.17.4, and integer/half-integer upper-gamma recurrence [DLMF 8.8.6](https://dlmf.nist.gov/8.8#E6). No SciFort code was copied or linked; mathematical specifications were independently implemented. Native zero-column inverse restoration is explicitly documented |
| coordinate_paths | linear_model/_coordinate_descent.py enet_path/lasso_path and _alpha_grid; linear_model/_base.py _pre_fit sampled Gram validation and correlation routing; _cd_fast.pyx scalar/Gram coordinate updates, dual gaps, positive coefficients, RNG seed advancement and stopping; existing native multi-task solver reused through a shared RNG path step; sparse_enet_coordinate_descent CSC traversal, raw duplicate/uint32 implicit-zero semantics, sample weights and implicit centering |
| omp_paths | linear_model/_omp.py orthogonal_mp, orthogonal_mp_gram, _cholesky_omp and _gram_omp; atom selection, column/Gram permutations, incremental Cholesky factors, triangular solves, residual stopping and coefficient paths; native owned multi-target path/iteration records and warning-state flags |
| omp_cv | linear_model/_omp.py OrthogonalMatchingPursuitCV and _omp_path_residues fold centering, minimum-length path truncation, equally weighted fold MSE selection and full-data refit; _cholesky_omp forward paths and _gram_omp auto-precomputed refit with column permutations and incremental triangular solves; model_selection/_split.py KFold/PredefinedSplit partition conventions. Native mask-based arbitrary partitions, path diagnostics and explicit empty-path diagnostic |
| minibatch_nmf | decomposition/_nmf.py MiniBatchNMF beta-divergence/MM updates, regularization scaling, random/NNDSVD initialization and fill conventions, online numerator/denominator forgetting, fresh restarts, cached streaming parameters and EWA/motion/patience stopping; existing utils/extmath.py randomized-SVD backend and NumPy-compatible Gaussian stream. Research: C. Boutsidis and E. Gallopoulos, Pattern Recognition (2008), NNDSVD; C. Fevotte and J. Idier, Neural Computation (2011), beta-divergence algorithms; A. Lefevre, F. Bach and C. Fevotte (2011), online Itakura-Saito NMF. Native explicit null-direction/zero-norm handling and consistent beta-domain checks |
| minibatch dictionary / sparse PCA | decomposition/_dict_learning.py MiniBatchDictionaryLearning randomized initialization, fixed shuffled batches, normalized sufficient statistics/forgetting, constrained atom resampling, smoothed-cost/motion/patience stopping and streaming state; _sparse_pca.py MiniBatchSparsePCA transposed training, recoding and normalization; utils/extmath.py randomized_svd/range_finder Gaussian draw order, oversampling, iteration/transpose defaults and signs. Native pivoted LU/Householder QR/Jacobi SVD; existing batch atom updates and ridge projections share private helpers without changing arithmetic |
| lda | decomposition/_lda.py dense/CSR batch/online variational Bayes, stored-row inference and duplicate-index sufficient-statistic assignment, stochastic sufficient statistics, partial-fit scaling, inference, evidence bounds and perplexity; _online_lda_fast.pyx AS 103 digamma/mean-change contracts (J. Bernardo, 1976); NumPy 2.2.6 legacy-distributions.c shape-100 gamma rejection sampler; native stable Dirichlet-bound algebra and Stirling remainder. Research attribution: Matthew D. Hoffman, David M. Blei and Francis Bach (2010); Hoffman, Blei, Chong Wang and John Paisley (2013). Translation references are the BSD-licensed sklearn and NumPy sources, with full notices retained below and in LICENSES/ |
| rbm | neural_network/_rbm.py dense/CSR BernoulliRBM persistent contrastive-divergence updates, hidden/visible conditionals, free energy/pseudo-likelihood, minibatch scheduling, scalar-seeded fit/partial_fit/Gibbs RNG lifetimes and initialization; native stable softplus and existing NumPy-compatible legacy RNG |
| hdbscan | cluster/_hdbscan/hdbscan.py dense/CSR-precomputed brute orchestration, nonfinite markers, weighted centers and DBSCAN cuts; _reachability.pyx mutual reachability; _linkage.pyx Prim frontier/linkage; _tree.pyx condensing, stability, EOM/leaf/epsilon selection and membership strengths; native deterministic tie ordering and nonfinite-row corrections; component BSD notice in [LICENSES/hdbscan-BSD.md](LICENSES/hdbscan-BSD.md), copyright Leland McInnes, with contributors Steve Astels, John Healy, Meekail Zain and Guillaume Lemaitre |
| bayesian_mixture | mixture/_bayesian_mixture.py Normal-Wishart/Beta/Dirichlet updates, normalized covariance conventions, expected log scores and simplified variational bound; _base.py initializer/restart/warm-start/zero-iteration and Gaussian sampling contracts; _gaussian_mixture.py sufficient statistics and precision Cholesky conventions; native positive digamma/log-Gamma, Cholesky solves and legacy seeded initialization |
| centroid_core | extracted unweighted Lloyd helper formerly private to bicluster; cluster/_kmeans.py greedy/random initialization, variance-scaled stopping and same-partition restart selection; _k_means_lloyd.pyx and _k_means_common.pyx updates/relocation; reused by biclustering and Bayesian mixture initialization, including an optional continued RNG state |
| bicluster | cluster/_bicluster.py scale/bistochastic/log normalization, Dhillon row-column embedding, Kluger piecewise-vector selection and original-data projections; base.py BiclusterMixin indicators/getters; _kmeans.py greedy/random centroid seeding, Lloyd convergence and same-partition restarts; _k_means_lloyd.pyx and _k_means_common.pyx dense updates, inertia and relocation; native thin SVD/null-space completion and existing MiniBatchKMeans/legacy RNG |
| minibatch_kmeans | cluster/_kmeans.py MiniBatchKMeans initialization subset/restart selection, sampled batches, streaming state, reassignment and smoothed-inertia/center-motion stopping; _k_means_minibatch.pyx weighted dense running means; _k_means_lloyd.pyx and _k_means_common.pyx dense assignment/inertia; native implementation with existing legacy RNG |
| bisecting_kmeans | cluster/_bisect_k_means.py leaf selection, split restarts, hierarchy/labels and prediction routing; _kmeans.py weighted random/greedy k-means++ initialization and Lloyd/Elkan stopping; _k_means_lloyd.pyx, _k_means_elkan.pyx and _k_means_common.pyx dense bounds, centroid updates, empty relocation and inertia; native implementation with existing legacy RNG |
| robust_covariance | covariance/_robust_covariance.py univariate FastMCD, C-steps, random candidate screening, subset/merge/full search, normal consistency correction and reweighting; _empirical_covariance.py covariance/precision and score/error conventions; _elliptic_envelope.py contamination offset and outlier scoring; independent dense eigendecomposition, regularized-gamma/chi-square inversion and native seeded permutation |
| isolation_forest | ensemble/_iforest.py random targets, path-length scoring and contamination; _bagging.py seeded feature/sample selection and warm-start seed skipping; utils/_random.pyx tracking/permutation/reservoir sampling; tree/_splitter.pyx, _partitioner.pyx, _criterion.pyx and _tree.pyx dense weighted random-tree construction; native implementation using existing legacy RNG |
| sgd_one_class | linear_model/_stochastic_gradient.py SGDOneClassSVM fit/partial_fit, initialization, offset conversion and warm/average state; _sgd_fast.pyx.tp hinge boundary, one-class intercept, L2 decay, schedules, stopping and sample clock; utils/_weight_vector.pyx.tp lazy scaling/averaging; utils/_seq_dataset.pyx.tp and _random.pxd deterministic shuffle; native dense implementation and existing legacy RNG |
| nu_classification | svm/_base.py and _classes.py NuSVC kernel/gamma, binary signs and OVO/OVR contracts; utils/multiclass.py vote/confidence transformation; bundled svm/src/libsvm/svm.cpp solve_nu_svc and Solver_NU group constraints, threshold levels and margin scaling; translated float-Q Solver_NU second-order pair updates, periodic shrinking/unshrinking, bound-gradient reconstruction, strict alpha-status rho and weighted initialization |
| quantile | linear_model/_quantile.py QuantileRegressor weighted pinball/L1 objective, intercept exemption, positive/negative parameter and residual LP formulation, zero-weight row filtering and coefficient reconstruction; independent dense Bland-rule primal simplex, scaling and dual diagnostics; no SciPy/HiGHS code linked or adapted |
| adaboost_regression | ensemble/_weight_boosting.py AdaBoostRegressor/AdaBoost.R2 weighted bootstrap, losses, stopping and weighted median; tree/_splitter.pyx, _partitioner.pyx, _criterion.pyx dense squared-error CART and utils/_random.pxd Xorshift ordering; native dense implementation using existing legacy RNG |
| least_angle | linear_model/_least_angle.py _lars_path_solver and Lars/LassoLars centering, active-set equiangular directions, LAR sign changes, Lasso dropouts, correlation rounding and endpoint interpolation; independent dense Gram/Cholesky implementation and public lars_path_gram; GraphicalLasso/GraphicalLassoCV LARS block solves from covariance/_graph_lasso.py; LarsCV/LassoLarsCV fold centering, alpha union/stride, residual interpolation and final refit; LassoLarsIC AIC/BIC and OLS/NNLS noise-variance contracts; native Jacobi SVD/active-set NNLS and piecewise-linear interpolation |
| dictionary | decomposition/_dict_learning.py DictionaryLearning/SparseCoder/sparse_encode, SVD initialization, code updates, constrained atom updates/resampling, objective and stopping; _sparse_pca.py centering, loading normalization and ridge projection; linear_model/_cd_fast.pyx Gram Lasso dual-gap stopping; native solvers and legacy RNG |
| recursive_selection | feature_selection/_rfe.py RFE/RFECV squared coefficient importance, elimination/ranking updates, per-fold paths, feature-count selection and final refit; model_selection/_split.py first-appearance StratifiedKFold allocation; native serial dense implementation |
| sequential_selection | feature_selection/_sequential.py SequentialFeatureSelector greedy candidate scoring, forward/backward masks, auto-count and tolerance stopping contracts; native serial K-fold R2 implementation for the linear regression family |
| model_selection splitters | model_selection/_split.py GroupKFold greedy group balancing, LeaveOneOut, LeaveOneGroupOut and PredefinedSplit contracts; native materialized 1-based index arrays and deterministic group-count tie ordering |
| discretization | preprocessing/_discretization.py; utils/stats.py weighted lower percentiles; cluster/_kmeans.py and _k_means_common.pyx Lloyd initialization, convergence and empty-cluster contracts; native weighted 1D implementation |
| power_transform | preprocessing/_data.py PowerTransformer; Yeo-Johnson forward/inverse formulas, constant-feature handling, likelihood and standardization contracts; native log-scaled objective and golden-section minimizer |
| quantile_transform | preprocessing/_data.py QuantileTransformer: percentile/reference tables, duplicate interpolation, NaN handling, boundary masks, inverse mapping and finite normal clipping; native erfc inversion |
| knn_impute | impute/_knn.py KNNImputer donor selection, weighting, empty features and indicator contracts; impute/_base.py MissingIndicator fitted column selection and new-missingness behavior; metrics/pairwise.py nan_euclidean_distances scaling; native dense search and stable donor ordering |
| spline | preprocessing/_polynomial.py SplineTransformer knot placement, boundary extension, periodic coefficient folding, bias removal and extrapolation contracts; native Cox-de Boor basis and derivative recurrences replace scipy.interpolate.BSpline |
| preprocessing | preprocessing/_data.py, _label.py, _encoders.py, _polynomial.py; impute/_base.py |
| metrics | metrics/_regression.py, _classification.py, _ranking.py, pairwise.py; metrics/cluster/ |
| multitask | linear_model/_coordinate_descent.py MultiTaskElasticNet/MultiTaskLasso centering/scaling, MultiTaskElasticNetCV/MultiTaskLassoCV alpha grids, warm paths, fold residuals, ordering and full-data refits; _cd_fast.pyx enet_coordinate_descent_multi_task block shrinkage and dual-gap stopping; utils/_random.pxd uint32 XorShift and 31-bit feature sampling; model_selection/_split.py KFold/PredefinedSplit partition semantics; existing NumPy-compatible bounded seed draws and native dense cyclic/random implementation |
| ridge_classification | linear_model/_ridge.py RidgeClassifier encoding, weighting, centering and RidgeClassifierCV default leave-one-out scoring/results; native shared SVD and dual-resolvent implementation |
| coordinate CV | linear_model/_coordinate_descent.py _alpha_grid and LinearModelCV (ElasticNetCV/LassoCV), model_selection/_split.py KFold boundaries; existing native coordinate solver |
| sgd | linear_model/_stochastic_gradient.py and _sgd_fast.pyx.tp: SGDRegressor/SGDClassifier losses, binary/OVR and class weights, probability maps, L1/elastic-net truncated gradients, L2 decay, all four schedules, lazy averaging, sample clocks and stopping; utils/_seq_dataset.pyx.tp and _random.pxd seeded permutations; native dense implementation |
| linear_model | linear_model/_base.py, _ridge.py, _coordinate_descent.py, _logistic.py, _perceptron.py, _bayes.py, _omp.py, _huber.py, _ransac.py, _glm/glm.py; _loss/loss.py (Tweedie objectives/deviance); _theil_sen.py subset-fit, breakdown and modified-Weiszfeld contracts; native SVD and independent Fortran subset sampling; _passive_aggressive.py, _stochastic_gradient.py, _sgd_fast.pyx.tp PA-I/II updates, class weighting, averaging and stopping contracts; independent native shuffling |
| naive_bayes | naive_bayes.py |
| categorical_nb | naive_bayes.py CategoricalNB per-feature category counts, smoothing, priors, sample weights, incremental expansion and likelihood contracts; native ragged dense tables and truncating integer-code conversion |
| neighbors | neighbors/_base.py, _classification.py, _regression.py |
| incremental_pca | decomposition/_incremental_pca.py stacked-SVD update, mean correction, batch and variance conventions; native Jacobi SVD |
| decomposition | decomposition/_pca.py, _truncated_svd.py, _nmf.py |
| hierarchy / cluster | sklearn 1.6.1 cluster/_agglomerative.py ward_tree/linkage_tree, single-linkage spanning-tree dispatch, connectivity completion and AgglomerativeClustering._fit full-tree/threshold controls; _hierarchical_fast.pyx Ward moments, parent traversal, complete/average map merges, streamed MST frontiers, oriented union-find labeling and cost-only WeightedEdge comparisons (author Gael Varoquaux). SciPy 1.15.3 cluster/_hierarchy.pyx nearest-neighbor chains/stable relabeling and _hierarchy_distance_update.pxi Ward/complete/average recurrences; _hierarchy.pyx single-linkage MST and sorted root labeling; sparse/csgraph/_min_spanning_tree.pyx stable Kruskal selection (Copyright 2011 Jake Vanderplas) (LICENSES/scipy-COPYING); spatial/src/distance_impl.h scalar distances (Damian Eads, LICENSES/scipy-distance-BSD). CPython 3.13.3 Modules/_heapqmodule.c sift ordering is adapted to native dynamic heaps (LICENSES/Python-3.13.3-LICENSE). NumPy 2.2.6 einsum_sumprod.c.src two-lane sum-products (Copyright 2011 Mark Wiebe, University of British Columbia) and loops_utils.h.src pairwise sums preserve threshold rounding (LICENSES/numpy-COPYING). Native typed adapters, storage, condensed indexing and sparse row accumulation are MIT |
| shrinkage / covariance | sklearn 1.6.1 covariance/_shrunk_covariance.py ledoit_wolf_shrinkage block traversal, moment sums, clipping and one-feature shortcut; LedoitWolf block_size integration. Native bounded block buffers and complete IEEE-state restoration are MIT; sklearn BSD notices remain in LICENSES/scikit-learn-COPYING |
| optics | sklearn 1.6.1 cluster/_optics.py compute_optics_graph, streamed core/reachability graph, DBSCAN extraction, Xi steep regions, hierarchy labels and predecessor correction; metrics/_pairwise_distances_reduction/_argkmin.pyx.tp brute Euclidean conventions. Native row providers and bounded max heap are MIT; OpenBLAS scalar accumulation helpers are reused from kernel_dispatch with its existing BSD notices |
| feature_agglomeration | cluster/_agglomerative.py FeatureAgglomeration fitting and _feature_agglomeration.py pooling/inverse contracts; shared Ward builder and retained native non-Ward merge kernels |
| cluster | cluster/_birch.py (CF summaries, recursive insertion/splitting, leaf order and global/partial-fit contracts), cluster/_kmeans.py, _dbscan.py, _agglomerative.py, _mean_shift.py, _affinity_propagation.py, _spectral.py (including cluster_qr) |
| stacking / weighted_linear / composite_scores | ensemble/_stacking.py; model_selection/_validation.py cross_val_predict response ordering; model_selection/_split.py first-appearance stratification; linear_model/_ridge.py weighted LOO/GCV; existing native weighted SVD, classifier dispatch and score arithmetic |
| bagging / bagging_sampling / base_dispatch | ensemble/_bagging.py weighted/indexed fit paths, aggregation, OOB and warm starts; ensemble/_base.py derived estimator seeds; utils/_random.pyx index sampling; linear_model/_base.py weighted centering/rescaling and rank cutoff; linear_model/_ridge.py weighted ridge; existing native SVD, voting dispatch and legacy NumPy RNG backend |
| tree | tree/_classes.py decision/standalone ExtraTree interfaces; tree/_tree.pyx weighted node growth/importance; tree/_splitter.pyx and _partitioner.pyx float32 split geometry, random thresholds and feature caches; tree/_criterion.pyx weighted Gini/entropy/squared error; utils/_random.pxd xorshift feature selection; native dense Fortran adaptation |
| adaboost | ensemble/_weight_boosting.py BaseWeightBoosting and AdaBoostClassifier SAMME updates, staged/weighted scores, log probabilities and stopping; ensemble/_base.py seeded nested parameters; tree/_splitter.pyx, _partitioner.pyx and _criterion.pyx dense classification sorting, partitioning and incremental criterion contracts; NumPy pairwise reduction association; native configurable weighted CART implementation |
| ensemble | ensemble/_forest.py, _gb.py; GradientBoostingClassifier prior links, simultaneous gradients, Newton leaf updates, multiclass correction, train-score conventions and staged predictions; _loss/loss.py and link.py; tree/_criterion.pyx FriedmanMSE improvement scale |
| model_selection | model_selection/_split.py, _validation.py; linear_model/_ridge.py |
| feature_selection | feature_selection/_variance_threshold.py, _univariate_selection.py |
| feature_extraction_text | feature_extraction/text.py (ASCII tokenizer subset) |
| dummy | dummy.py; utils/multiclass.py raw sparse class_distribution and empty-bincount integer insertion; utils/random.py _random_choice_csc sampling via existing utils/_random.pyx sample_without_replacement and NumPy legacy RNG helpers. Native CSR result storage and immutable fitted-query state adapters retain MIT integration |
| paired_sparse | sklearn metrics/pairwise.py paired Euclidean/L1/cosine composition and utils/sparsefuncs_fast.pyx raw CSR L2 normalization; SciPy 1.15.3 sparse/sparsetools/csr.h canonical/general CSR subtraction and sparse row reductions (BSD-3-Clause). Native row-local hash storage replaces feature-width marker/accumulator arrays; fixed vector results and quiet IEEE integration are MIT adapters |
| cosine CSR / compact kernel transpose | sklearn metrics/pairwise.py cosine normalization, sparse dot, clipping and self diagonals; SciPy CSR stored-entry product order. Native hash-indexed feature transpose replaces feature-width arrays while retaining duplicate/right-row traversal; original integration is MIT, with existing sklearn/SciPy/NumPy BSD notices retained |
| kernel_ridge | kernel_ridge.py |
| discriminant_analysis | discriminant_analysis.py (LDA lsqr covariance convention) |
| kernel_svm | svm/_base.py, _classes.py, src/libsvm/svm.cpp; SVR/NuSVR/OneClassSVM weighted dual formulations, gamma rules, thresholds and normalization; translated LIBSVM Solver/Solver_NU, SVR_Q signed rows, epsilon/target terms and formulation-specific weighted initialization |
| linear_svm | svm/_classes.py LinearSVC/LinearSVR contracts; svm/src/liblinear/linear.cpp L2 squared-loss objectives, synthetic intercept regularization and binary/OVR class costs; tron.cpp primal trust-region optimization; projected-gradient dual solvers and newrand.h seeded shuffles |
| svm | svm/_classes.py; deterministic SMO replaces libsvm backend |
| mixture | mixture/_gaussian_mixture.py, _base.py |
| neural_network | neural_network/_multilayer_perceptron.py, _stochastic_optimizers.py |
| gp_classification | gaussian_process/_gpc.py Laplace posterior mode, evidence stopping, binary prediction and five-erf probability approximation (Williams & Barber); multiclass.py OVR normalization and tie contracts; native dense Cholesky implementation |
| gaussian_process | gaussian_process/_gpr.py, kernels.py (fixed kernel subset) |
| covariance | covariance/_empirical_covariance.py, _shrunk_covariance.py; _graph_lasso.py and linear_model/_cd_fast.pyx block updates, Gram coordinate descent, objective and gap definitions; native Cholesky initialization/diagnostics |
| datasets | datasets/_samples_generator.py (independent Fortran random stream) |
| radius neighbors / nearest centroid | neighbors/_classification.py, _regression.py, _nearest_centroid.py |
| outlier (LOF) | neighbors/_lof.py |
| kernel_pca | decomposition/_kernel_pca.py; kernel centering and PSD eigenvalue rules adapted for Fortran |
| manifold (Isomap) | manifold/_isomap.py radius/fixed-count neighborhoods, precomputed distances and projection; utils/graph.py connected-component completion; neighbors/_base.py stored sparse neighbor selection; base.py output feature names; SciPy csgraph undirected shortest-path contracts; original native FW and heap Dijkstra implementations |
| semi_supervised | semi_supervised/_label_propagation.py; RBF/KNN diffusion and clamping |
| mds | manifold/_mds.py; metric/nonmetric SMACOF updates, stress normalization, legacy convergence and multi-start selection; native isotonic fitting and independent Fortran RNG |
| ranking / calibration | metrics/_ranking.py binary threshold curves, AUC/AP and partial-area conventions; metrics/_classification.py Brier loss; calibration.py reliability bins; NumPy pairwise sum and percentile interpolation |
| locally_linear / lle_variants | manifold/_locally_linear.py; local barycentric reconstruction, standard/Hessian/modified/LTSA alignment objectives and query interpolation; native QR, orthogonal completion, Jacobi local SVD/eigensolver and dense global eigensolver |
| cross_decomposition | cross_decomposition/_pls.py; centering/scaling, NIPALS mode A/B, regression/canonical deflation, rotations, prediction and PLSSVD contracts; native dense SVD/pseudoinverse including historical CCA rank cutoff |
| isotonic | isotonic.py, _isotonic.pyx; weighted monotonic fitting/interpolation contracts, Spearman direction, near-duplicate aggregation and threshold trimming; native PAVA implementation |
| kernel_approximation | kernel_approximation.py (including AdditiveChi2Sampler defaults, harmonic map and layout; SkewedChi2Sampler inverse-CDF weights, offsets, shifted-log map and domain); RBFSampler source-seeded dense/CSR Fourier features and Nystroem landmark normalization contracts; SkewedChi2Sampler also uses NumPy-compatible seeded uniforms; Nystroem uses NumPy-compatible permutations and full SVD normalization |
| fast_ica | decomposition/_fastica.py; parallel/deflation fixed-point updates, contrasts, whitening and scaling contract; native dense SVD/eigen/pseudoinverse and independent random stream |
| factor_analysis | decomposition/_factor_analysis.py; full-SVD likelihood iteration, diagonal noise updates and posterior transform |
| random_projection | random_projection.py; JL dimension bound, Gaussian/three-point distributions and pseudoinverse contract; NumPy-compatible scalar-seeded component generation |
| spectral | manifold/_spectral_embedding.py; degree-normalized eigenvectors and affinity construction, with native dense eigensolver |
| density | neighbors/_kde.py, _binary_tree.pxi.tp, _kd_tree.pyx.tp, _ball_tree.pyx.tp and metrics/_dist_metrics.pyx.tp; kernel normalization, KD/Ball bounds, traversal/stopping, weighted mixtures and metric contracts; NumPy RandomState draw ordering and reductions; scipy.special.gammainc uniform-ball mapping; native trees, heap partitions and incomplete-gamma implementation |

The additional SVM models also follow the LIBSVM formulations bundled with
sklearn 1.6.1 in `sklearn/svm/src/libsvm/svm.cpp`, copyright (c) 2000-2009
Chih-Chung Chang and Chih-Jen Lin. Its complete BSD-3-Clause notice is retained
in `LICENSES/libsvm-COPYRIGHT`. The bundled sklearn file credits dense/weighted
support to Ming-Fang Weng, Fabian Pedregosa and the instance-weight contributors
Ming-Wei Chang, Hsuan-Tien Lin, Ming-Hen Tsai, Chia-Hua Ho and Hsiang-Fu Yu.
This adaptation uses a native dense SMO optimizer with gain-based second-coordinate selection and
full real64 Gram matrices; no LIBSVM C++ source or binary is compiled or linked.
Original contributions remain MIT; the retained upstream terms still apply.

The primal linear SVM models follow the objective and weighting conventions
of LIBLINEAR bundled with sklearn 1.6.1, copyright (c) 2007-2014 The LIBLINEAR
Project. Its complete BSD-3-Clause notice is retained in
`LICENSES/liblinear-COPYRIGHT`. The native active-set Newton/Armijo solver is
implemented independently; no LIBLINEAR C/C++ source or binary is compiled
or linked. Original contributions remain MIT; retained upstream terms apply.

SciFort is not currently linked. There are no third-party runtime dependencies.

## Proposed future reuse

The projects assessed in `docs/UPSTREAM_REUSE.md` are candidates, not included
dependencies or vendored source. No code from those candidates is incorporated
by the license/review change. When code is adopted, record the exact repository,
revision, source files, modifications, copyright holders and license here; retain
the complete upstream license under `LICENSES/` and source-level attribution.
Dependency licenses and file-level exceptions must be checked separately.
Each adopted feature must also be classified under `docs/SCOPE.md`. Public
extensions require an entry in `docs/EXTENSIONS.md` and explicit module/API
identification, in addition to the same license and provenance requirements
that apply to core implementations.


## NumPy legacy random stream compatibility

sklearn_legacy_rng.f90 is a native Fortran adaptation of the NumPy 2.2.6
RandomState scalar-seed MT19937, masked interval selection and cached polar
Gaussian contracts, used for dictionary atom resampling, AdaBoost regression
bootstraps, SGDOneClassSVM shuffle seeds, IsolationForest sampling/tree seeds,
FastMCD permutations, BisectingKMeans initialization and MiniBatchKMeans
initialization/batch/reassignment draws and spectral bicluster centroid
initialization, Bayesian mixture initializations and native mixture Gaussian
sampling, and BernoulliRBM initialization, persistent chains, Gibbs transitions
and pseudo-likelihood corruption. Mini-batch dictionary/SparsePCA initialization,
row shuffling and unused-atom resampling also reuse this stream. MiniBatchNMF
uses its Gaussian draws for random/NNDSVD initialization and NNDSVDAR filling.
Multi-task coordinate paths also reuse the bounded-integer stream to seed
sklearn's separate uint32 XorShift coordinate sampler.

PolynomialCountSketch uses this same legacy stream for its bucket and sign
tables, retaining source zero-based bucket values and C-order draw traversal.

Reference sources:

- numpy/random/src/mt19937/mt19937.c and mt19937.h
- numpy/random/src/legacy/legacy-distributions.c (legacy_gauss)
- numpy/random/src/distributions/distributions.c (random_interval)

Exact upstream tag: https://github.com/numpy/numpy/tree/v2.2.6/numpy/random/src
The implementation uses int64 storage/masks to avoid signed 32-bit overflow,
1-based Fortran indices, and explicit seed-state checks. No NumPy source or
binary is compiled or linked. Array seeds, jumps and other distributions are
not implemented by this helper. LDA adds a private shape-100 Gamma sampler
using the same legacy_standard_gamma contract from
[numpy/random/src/legacy/legacy-distributions.c](https://github.com/numpy/numpy/blob/v2.2.6/numpy/random/src/legacy/legacy-distributions.c);
it does not expand the helper's public distribution API.

NumPy Developers' BSD notice is retained in LICENSES/numpy-COPYING. Original
MT/RandomKit notices and the MIT-style uniform constants notice, including
Jean-Sebastien Roy (2003-2005), Makoto Matsumoto and Takuji Nishimura (1997-2002),
Richard J. Wagner, Magnus Jonsson and Isaku Wada, are retained in
LICENSES/numpy-MT19937-LICENSE.md. The random module's Kevin Sheppard (2019)
dual NCSA/BSD notice is retained in LICENSES/numpy-RANDOM-LICENSE.md; BSD is the
selected alternative for these portions. The complete distributions component
notice is retained in LICENSES/numpy-DISTRIBUTIONS-LICENSE.md; the Julia-derived
ziggurat implementations described there are not used. Applicable upstream
terms continue to apply to adapted portions; original contributions retain
the project MIT license.

## Clustering information metrics (BSD)

The clustering-information adaptation was inspected locally on 2026-11-20 in
the installed sklearn 1.6.1 package. Exact source SHA-256 identifiers:

- `metrics/cluster/_supervised.py`:
  `b295e06460372e48fa426308413029796c69241b75412eae77749dacf4de27e4`
- `metrics/cluster/_expected_mutual_info_fast.pyx`:
  `c489de6ee38a9c22578088e73cc51eac9f9e9444ae0cb4f36cd809da733e3e5c`

Native changes use sorted int64 histograms, heap sorting, scalar/vector Fortran
interfaces, cached intrinsic log factorials and explicit validity checks.
The original sklearn BSD notice remains in `LICENSES/scikit-learn-COPYING`.
Research references, following sklearn's source: Vinh, Epps and Bailey (2010),
"Information Theoretic Measures for Clusterings Comparison: Variants,
Properties, Normalization and Correction for Chance," JMLR; E. B. Fowlkes and
C. L. Mallows (1983), "A Method for Comparing Two Hierarchical Clusterings."

## NumPy pairwise summation (BSD)

The mutual-information implementation also adapts NumPy 2.2.6's real
pairwise summation order from
[`numpy/_core/src/umath/loops_utils.h.src`](https://github.com/numpy/numpy/blob/v2.2.6/numpy/_core/src/umath/loops_utils.h.src)
in the private `numpy_sum` helper of `src/sklearn_mutual_info.f90` and
`pairwise_sum` in `src/sklearn_cluster_information.f90` and `pair_sum` in
`src/sklearn_tsne_core.f90` and `src/sklearn_ranking.f90`. The native
adaptation uses real64 array sections, eight partial accumulators, a 128-value
block cutoff and aligned recursive splits, with no compiled NumPy dependency.
The complete NumPy BSD license/copyright is retained in `LICENSES/numpy-COPYING`.
Inspected 2026-11-20; exact upstream source SHA-256:
`ed85d5b99f0b457cb7a316bf8c4acb884034bbbb81a89c5cedb62be80bf7c4f8`.
This helper supports source scaling/jitter boundaries and Pearson centering;
the legacy Gaussian helper retains the additional notices listed above.

Research references for the MI estimators, following sklearn's source:
A. Kraskov, H. Stogbauer and P. Grassberger, "Estimating mutual information,"
Physical Review E 69 (2004); B. C. Ross, "Mutual Information between Discrete
and Continuous Data Sets," PLoS ONE 9(2) (2014).

## SciFort FFT helpers (MIT)

`src/sklearn_count_sketch_fft.f90` adapts the FFT plan, radix-2 transform and
Bluestein convolution paths from the user-provided SciFort translation at
`c:/fortran/scifort/src/signal_spectral.f90`, inspected 2026-11-20. The exact
input file is identified by SHA-256
`77283c0c5c14214e9a9c95c04ac9d737ee5153444a1027d38acd2f2d14f082a6`.
Copyright (c) 2026 SciFort contributors. The full MIT license is retained in
[`LICENSES/scifort-MIT.txt`](LICENSES/scifort-MIT.txt) and the source header
retains the upstream copyright and license identifier.

Adaptation isolates radix-2/Bluestein, uses project real64 kinds and explicit
input/allocation diagnostics, removes unrelated spectral/window/mixed-radix
code, and computes chirp phases with an int64 modular square. The radix-2
stage loop stops before its final integer doubling. The helpers are vendored
implementation support; no SciFort library, Python package or external FFT
runtime is linked. The plan is absent from the core `sklearn` facade and
algorithm counts. SciFort identifies these FFT kernels as original MIT work;
its separately attributed Welch/window analysis code is not included here.

Mathematical reference: Leo I. Bluestein, "A linear filtering approach to the
computation of discrete Fourier transform," IEEE Transactions on Audio and
Electroacoustics 18(4), 1970, pp. 451-455,
[doi:10.1109/TAU.1970.1162132](https://doi.org/10.1109/TAU.1970.1162132).
The estimator's sklearn contracts retain the existing BSD-3-Clause notice;
original project contributions remain MIT.

## Randomized, repeated and exhaustive splitters (BSD)

`src/sklearn_resampling.f90` adapts scikit-learn 1.6.1
`model_selection/_split.py`: ShuffleSplit, StratifiedShuffleSplit,
GroupShuffleSplit, RepeatedKFold, RepeatedStratifiedKFold, LeavePOut and
LeavePGroupsOut; and `utils/extmath.py` `_approximate_mode` class quota and
random tie-breaking logic. Source files under the installed baseline have
SHA-256 hashes:

- `_split.py`: `1dc467b09b1b4903c15db0329ee5431e66a7d67c8e44f61ebe70885f33e5ff1b`
- `extmath.py`: `8b608e1ba07b779dcb9cc063131494c36c64f602e4bbd8ba0dc26a9cad573720`

The existing `sklearn_legacy_rng` backend supplies NumPy-compatible seeded
integer draws; its existing NumPy notices remain applicable. Native
Fisher-Yates permutations reproduce RandomState.permutation and the complete
permutation consumed by RandomState.choice without replacement, including
full-size tie choices. Combinations use a native lexicographic successor and
checked int64 binomial recurrence; no itertools code was copied. The shared
`index_split` declaration moved from `sklearn_model_selection`, which re-exports
it and the new types. No upstream binary or new dependency is distributed.
Original contributions retain MIT; adapted portions retain the full upstream
BSD-3-Clause terms in `LICENSES/scikit-learn-COPYING`.

## Exact/Barnes-Hut t-SNE and trustworthiness (BSD)

`src/sklearn_tsne.f90` and `src/sklearn_tsne_core.f90` adapt scikit-learn 1.6.1
`manifold/_t_sne.py`: TSNE exact-distance handling, PCA/random initialization,
Student objective/gradient, adaptive gains, two momentum/exaggeration phases,
checkpoint stopping, fitted diagnostics and trustworthiness rank penalties.
The conditional-probability binary search follows `manifold/_utils.pyx`,
including float32 input/perplexity conversion, 100 steps, tolerances and mass
fallback. Source SHA-256 hashes under the installed baseline:

- `_t_sne.py`: `207fd179a53a2067990c3411ac0ad49dc70df67a942bd1e91b5b4003ead9e34a`
- `_utils.pyx`: `1bae8cb04ebc6682f2d878103e9821d8fab6399876b87c9de3ca6259700dd1bc`

`src/sklearn_tsne_bh.f90` additionally translates the serial spatial tree and
Barnes-Hut forces from sklearn 1.6.1 `neighbors/_quad_tree.pyx` and
`manifold/_barnes_hut_tsne.pyx`, plus sparse affinity construction from
`_t_sne.py`. The Barnes-Hut source credits Christopher Moody and Nick Travers;
the spatial tree credits Thomas Moreau and Olivier Grisel.
Attribution and BSD-3-Clause terms are retained in
`LICENSES/scikit-learn-COPYING`. Additional source hashes:

- `_barnes_hut_tsne.pyx`: `c2222a881c6a22426ed5da3c40493efd19bb0199f390cdbf7726712f80e8e64e`
- `_quad_tree.pyx`: `81a023897606191ad22c7ed387cc3a4648904101d36568e8e905a9086e0ece72`
- `_quad_tree.pxd`: `3c1c56c3ba2e3a71b5268e9fc3df976ff8c51e6f011e1ac4360222879506d96e`

Research attribution: Laurens van der Maaten, "Accelerating t-SNE using
Tree-Based Algorithms," Journal of Machine Learning Research 15 (2014),
3221--3245. The port follows the installed binary's exported duplicate
threshold `EPSILON=0`; its pxd source initializer is 1.e-6. Skipped-point
handling is tested directly against the compiled backend on buffer-safe
fixtures because the Python wrapper does not forward that argument. Native
tree traversal does not use the upstream fixed summary buffer. NumPy-style
float32 pairwise summation also supplies PCA initialization's PC1 scaling.
The package remains MIT with retained third-party BSD notices.

Research attribution: Laurens van der Maaten and Geoffrey Hinton, "Visualizing
Data using t-SNE," Journal of Machine Learning Research 9 (2008), 2579--2605;
Laurens van der Maaten, "Learning a Parametric Embedding by Preserving Local
Structure," AISTATS/PMLR 5 (2009), 384--391; Jarkko Venna and Samuel Kaski,
"Neighborhood Preservation in Nonlinear Projection Methods: An Experimental
Study," ICANN (2001), 485--491. The translation references the BSD sklearn
implementation; no code from other t-SNE implementations was imported.

`pair_sum` follows the NumPy pairwise summation reference recorded above.
The existing NumPy-compatible legacy RNG and randomized-SVD backend are reused
with their retained provenance. The optional internal optimizer trace only
records native states for independent source-step validation; normal fitting
does not allocate traces. New original contributions remain MIT, adapted
portions retain BSD-3-Clause and the complete existing upstream notices in
`LICENSES/scikit-learn-COPYING` and the applicable NumPy license files.
No new dependency or Python/SciPy runtime is required by the Fortran package.

## Hessian eigenmapping and modified LLE (BSD)

`src/sklearn_lle_variants.f90` and the extended
`src/sklearn_locally_linear.f90` adapt sklearn 1.6.1
`manifold/_locally_linear.py`: Hessian tangent/monomial/full-QR construction,
column-sum normalization, modified-LLE local eigensystems, fixed trace
regularization, median spectral ratio and cumulative-spectrum search,
Householder multiple weights and dense alignment accumulation. Installed
source SHA-256:
`1c4e17b21891c57d802492f627a7c65e0af0cc1347bdcd40a1e486b5b12fbe29`.
The existing native Jacobi SVD and eigensolver are reused; new full Householder
QR and orthogonal-completion routines implement the required matrix operations.

Research attribution follows the source references: D. Donoho and C.
Grimes, "Hessian eigenmaps: Locally linear embedding techniques for
high-dimensional data," PNAS 100:5591 (2003); Z. Zhang and J. Wang,
"MLLE: Modified Locally Linear Embedding Using Multiple Weights." Existing
standard-LLE/LTSA attribution remains applicable to shared fitting and query
interpolation. Original contributions retain MIT; adapted sklearn portions
retain BSD-3-Clause and the complete notices in LICENSES/scikit-learn-COPYING.
No new dependency is added.

## Ranking curves, calibration and Brier loss (BSD)

`src/sklearn_ranking.f90` adapts sklearn 1.6.1 `metrics/_ranking.py`:
_binary_clf_curve zero-weight removal, stable score order and tied cumulative
thresholds, ROC/PR thinning and endpoints, DET trimming, trapezoidal AUC,
weighted binary ROC AUC/AP and McClish partial-area correction. Binary Brier
label inference and weighted squared error follow `metrics/_classification.py`;
uniform/quantile calibration bins, left-edge assignment and empty-bin removal
follow `calibration.py`. `src/sklearn_calibration.f90` re-exports the source
calibration counterpart, and sklearn_metrics re-exports the ranking metrics.
Installed baseline SHA-256 hashes:

- `metrics/_ranking.py`: `1857a13da466d965db1ac18c9c383bc06eeb56aec146f4dcf3f0abe6bb9cdc21`
- `metrics/_classification.py`: `569fff857c6a27025ad6f4fb61a6ebc30cca07b35c786c8ce026af1fc0b7f7dd`
- `calibration.py`: `d7a4a6c186bdf5c84ee359ee89cc841d3180659eafbe99012b468fce945425c9`

NumPy 2.2.6 `pair_sum` reduction order uses the pairwise-summation source
recorded above; linear percentile interpolation/linspace conventions follow
`numpy/lib/_function_base_impl.py`, SHA-256
`dd3d59d7025ab419fc7d5ee890df66a0ba222f98d288d30646f7b1d2345f86f8`.
The stable bottom-up merge sort and safe IEEE denominator handling are native
implementations. The trapezoid formula is implemented directly; no SciPy
runtime or new dependency is required. Original contributions remain MIT;
adapted portions retain the existing complete sklearn/NumPy BSD notices in
LICENSES/. The source's partial-AUC and probability-calibration references
remain attributed to the sklearn implementation.

## Self-training classification (BSD)

`src/sklearn_self_training.f90` adapts scikit-learn 1.6.1
`semi_supervised/_self_training.py`: labeled/unlabeled masks, iterative
base fitting, strict confidence thresholds, k-best selection, transduction
and labeling-iteration histories, stopping-rule precedence, final refitting
and delegated prediction. Installed source SHA-256:
`12bdc9c504e27e18c20210736123ecdf07361eb8df48f32e1a639fe50b5de96a`.
The stable merge sort gives native tied-cutoff ordering; NumPy's partition
implementation is not copied. Existing logistic, Gaussian NB and KNN
implementations retain their existing provenance. The source research
reference is D. Yarowsky, "Unsupervised word sense disambiguation rivaling
supervised methods," ACL (1995).

Original contributions remain MIT. Adapted sklearn portions retain the
complete BSD-3-Clause notice in `LICENSES/scikit-learn-COPYING`.
No dependency is added.

## Cross-validated probability calibration (BSD)

`src/sklearn_calibrated_classifier.f90` adapts scikit-learn 1.6.1
`calibration.py`: classifier/calibrator fold pairs, out-of-fold responses and
full refitting, prefit calibration, binary/one-vs-rest targets, sigmoid target
smoothing and score scaling, isotonic calibration, probability normalization
and ensemble averaging. Installed source SHA-256:
`d7a4a6c186bdf5c84ee359ee89cc841d3180659eafbe99012b468fce945425c9`.
Stratified fold allocation follows `model_selection/_split.py`'s
first-appearance class encoding, with its existing retained attribution.
Installed source SHA-256:
`1dc467b09b1b4903c15db0329ee5431e66a7d67c8e44f61ebe70885f33e5ff1b`.

Sigmoid fitting uses a native two-variable damped Newton optimizer for the
same Platt objective; no SciPy optimizer code is copied. Research attribution
follows the source reference to J. Platt, "Probabilistic Outputs for Support
Vector Machines." Isotonic fitting reuses the attributed weighted PAV and
interpolation implementation. Native logistic fitting now removes the common
softmax-intercept null mode before downstream raw-score calibration. Its
existing objective and solver provenance remain applicable.

Original contributions remain MIT; adapted portions retain BSD-3-Clause and
the complete notice in `LICENSES/scikit-learn-COPYING`. No new dependency or
Python runtime is needed by the Fortran package.

## Weighted and streaming Gaussian/logistic classification (BSD)

`src/sklearn_naive_bayes.f90` adapts sklearn 1.6.1 `naive_bayes.py`:
Gaussian weighted population moments, partial-fit class/state checks,
Chan/Golub/LeVeque updates, current-batch unweighted smoothing and source
epsilon subtraction, tiny-mass skipping with count accumulation, optional
fixed priors and joint-likelihood prediction. Explicit quiet IEEE handling
retains undefined posteriors and first-NaN prediction behavior without
raising floating-point traps for those source-defined cases.

Weighted logistic objective/regularization conventions in
`src/sklearn_linear_model.f90` follow `linear_model/_logistic.py` and
`_linear_loss.py`. Raw-score classifier prediction follows
`linear_model/_base.py`. The native Newton solver and its new diagonal
equilibration remain original implementations; no SciPy solver code is copied.
Training-weight routing in sklearn_calibrated_classifier and base prediction
delegation in sklearn_self_training retain their existing source attribution.

Installed source SHA-256:

- `naive_bayes.py`: `4126fb342ef030d92e95f418d168e3af1ca5e22278435d792512b84d51e0208d`
- `linear_model/_logistic.py`: `14b72d51a007c2c1c2af7ab1824783818c058f3f611584eb7e7432a1b4e0426a`
- `linear_model/_linear_loss.py`: `8792fb74ec8ab80219b2918dd9be88075de5c8bf817fc69335672215e94d381b`
- `linear_model/_base.py`: `d9a38e2aea003351917b744f85fcb7d0a5f849b55b3d12480fbae560ebc38bd0`

The moment-update research attribution follows source: Chan, Golub and
LeVeque, Stanford technical report STAN-CS-79-773. The regression fixture is
synthetic native-project validation data. Original contributions remain MIT;
adapted portions retain BSD-3-Clause and the complete sklearn notice in
`LICENSES/scikit-learn-COPYING`. No dependency is added.


### Independent multioutput wrappers

`src/sklearn_multioutput.f90` adapts independent-column fitting, cloning,
streaming, class metadata, prediction and subset-score semantics from
scikit-learn 1.6.1 `multioutput.py`, with regression scoring following the
uniform-average R2 convention. Installed `multioutput.py` SHA-256:
`164702b2de983ba8c5a8bbfd93842f9651f5b01dd7f4a4dd3541becf220a273e`.
Fortran dispatch and ragged probability containers are original work.
Original contributions remain MIT; adapted portions retain BSD-3-Clause
attribution under `LICENSES/scikit-learn-COPYING`. No additional dependency
or public extension is introduced.


### RegressorChain and lazy SGD weight scaling

`src/sklearn_multioutput.f90` additionally adapts RegressorChain ordering,
observed-target and cross_val_predict feature construction, fitting and
prediction from the same sklearn 1.6.1 `multioutput.py` identified above.
Its random ordering uses the previously attributed NumPy-compatible legacy
RNG. `src/sklearn_sgd.f90` now follows WeightVector64's lazy L2 scale,
ordered inner product, scale reset and materialization from
`utils/_weight_vector.pyx.tp` and `_sgd_fast.pyx.tp`.
Installed source SHA-256:

- `linear_model/_sgd_fast.pyx.tp`: `dcaf04170f5454a410a486704ad8bb32cd7ba00ca878ee8c857a4cb7a29c90a8`
- `utils/_weight_vector.pyx.tp`: `f57b27c21d8d5b7ab08536d6c3677093a6deab21181ffff099e17f3850a1f6c6`

Adapted portions retain sklearn BSD-3-Clause attribution and the complete
notice in `LICENSES/scikit-learn-COPYING`. Original contributions remain
MIT. No runtime dependency or public extension is introduced.


### ClassifierChain response and CV semantics

`src/sklearn_multioutput.f90` additionally adapts ClassifierChain fitting,
response-method selection, positive-class response compression, class
metadata and ordered prediction from sklearn 1.6.1 `multioutput.py` and
`utils/_response.py`. Its unshuffled stratification follows first-appearance
class encoding and allocation in `model_selection/_split.py`, including
minority classes smaller than the fold count. Existing estimator code and
NumPy-compatible random ordering retain their prior notices.
Installed source SHA-256:

- `multioutput.py`: `164702b2de983ba8c5a8bbfd93842f9651f5b01dd7f4a4dd3541becf220a273e`
- `utils/_response.py`: `ba600bd75b63c3c0e787965b082ba36147524db824c6d809a270b20a92d6a2a6`
- `model_selection/_split.py`: `1dc467b09b1b4903c15db0329ee5431e66a7d67c8e44f61ebe70885f33e5ff1b`

Adapted portions retain BSD-3-Clause and the complete scikit-learn notice in
`LICENSES/scikit-learn-COPYING`; original contributions remain MIT. No
additional runtime dependency or public extension is introduced.


### Multiclass reductions and binary Perceptron layout

`src/sklearn_multiclass.f90` adapts OVR, OVO, output-code, constant predictor,
streaming and response-combination semantics from sklearn 1.6.1
`multiclass.py` and `utils/multiclass.py`. Output-code sampling uses the
previously attributed NumPy-compatible legacy RNG. The binary Perceptron
layout in `src/sklearn_linear_model.f90` follows the single positive-class
head in `linear_model/_stochastic_gradient.py`.
Installed source SHA-256:

- `multiclass.py`: `b54b232c9f22c725a8a7f665f7341d07e53a5f5ea9a4c600c8cd702f025c12b1`
- `utils/multiclass.py`: `55589d96c1ac5f6544630f53b68cbfb10c9b49446eef23f646c7e282af9e71ab`
- `linear_model/_stochastic_gradient.py`: `794fb96ab273ba06aad41e7470e05bc47422e8e047d07a99703d0dbb8447aa0b`

Adapted portions retain BSD-3-Clause attribution and the complete notice in
`LICENSES/scikit-learn-COPYING`. Original contributions remain MIT. No runtime
dependency or public extension is introduced.


### Voting ensembles

`src/sklearn_voting.f90` adapts fitting, dropped-estimator filtering, class
encoding, hard/soft voting, averaging and transform layouts from sklearn
1.6.1 `ensemble/_voting.py`; name validation follows `ensemble/_base.py`.
Scoring follows the accuracy/R2 mixin contracts and force-finite R2 behavior
in `metrics/_regression.py`. Native configuration containers and dispatch
are original work. Installed source SHA-256:

- `ensemble/_voting.py`: `8f08b8c94dc77e372dc4e8a8366e339e62d117f04a067e8ce94afba0a989d5aa`
- `ensemble/_base.py`: `a1d7f71030dd358bbae7b7a782e9a4410e9785976c16a82d12b16a319b705790`
- `metrics/_regression.py`: `60453695ff142bd8242274f894ad141fbc025814996f51b4507660bf6688dfd1`

Adapted portions retain BSD-3-Clause and the complete notice in
`LICENSES/scikit-learn-COPYING`. Original contributions remain MIT. No
additional runtime dependency or public extension is introduced.


### Permutation feature importance

`src/sklearn_inspection.f90` adapts baseline-minus-permuted scoring, seeded
worker setup, repeated shuffles, row subsampling and multiple-score reduction
from sklearn 1.6.1 `inspection/_permutation_importance.py`. Subsampling follows
`ensemble/_bagging.py` and `utils/_random.pyx`; the native implementation shares
the already attributed sampling/RNG contracts used by IsolationForest.
Fortran callback interfaces and guarded quiet-IEEE arithmetic are original
work; reductions follow NumPy mean/std semantics. Installed source SHA-256:

- `inspection/_permutation_importance.py`: `70b1969b1feeb6c601b807f8102fc465d556240fbc3e687891b4595a1b983d26`
- `ensemble/_bagging.py`: `fd07bd726787e8c1d4c0d02518a7763ce9f38f017b5c867db2955869e31f5b86`
- `utils/_random.pyx`: `d5e999626dd7af7200ff531f35e00f4d5f0748fcca2e4325a960bd17dec35321`

Adapted portions retain BSD-3-Clause and the complete sklearn notice in
`LICENSES/scikit-learn-COPYING`; prior NumPy notices are retained. Original
contributions remain MIT. No runtime dependency or public extension is added.


### Brute partial dependence and individual conditional expectation

`src/sklearn_partial_dependence.f90` adapts grids, categorical/unique selection,
Cartesian evaluation, brute averaging and individual-response semantics from
sklearn 1.6.1 `inspection/_partial_dependence.py`. Empirical grid endpoints
follow SciPy 1.15.3 `stats/_mstats_basic.py` mquantiles with alphap=betap=.4.
The SciPy source module credits original author Pierre GF Gerard-Marchant
(2007). SciPy copyright (c) 2001-2002 Enthought, Inc. 2003-2024 SciPy Developers;
its source BSD-3-Clause notice is retained in `LICENSES/scipy-COPYING`.
No bundled SciPy binary component or runtime is used. Native callbacks,
flattened grid-axis storage and guarded IEEE arithmetic are original work.
Installed source SHA-256:

- `sklearn/inspection/_partial_dependence.py`: `82ecaf365bb7734ce9745799f1da8fa9cb1d899236088583f65aadaf52b3b80b`
- `scipy/stats/_mstats_basic.py`: `d6822a0a1e7d62e05b9f39425e145102861fb79a1fcc7be4da0e77cffb766d68`

Adapted portions retain their sklearn/SciPy BSD-3-Clause attribution and
complete retained notices. Original contributions remain MIT. No runtime
dependency or public extension is introduced.

Weighted CART and standalone ExtraTrees were adapted against the installed
scikit-learn 1.6.1 source files listed above. Their BSD-3-Clause attribution
is retained in `LICENSES/scikit-learn-COPYING`; original Fortran contributions
remain under MIT. The existing legacy NumPy RNG attribution also applies to
tree seed initialization. No additional repository or runtime was imported.

### LogisticRegressionCV

The dense L2 CV grid, global class balancing, stratified folds, warm-started
paths, score selection and refit/averaging contracts adapt scikit-learn 1.6.1
`linear_model/_logistic.py`, `model_selection/_split.py`,
`utils/class_weight.py` and `metrics/_classification.py`/`_scorer.py`.
Scikit-learn's BSD-3-Clause notice is retained in
`LICENSES/scikit-learn-COPYING`. Native full Newton optimization and Fortran
array/wrapper integration are original contributions under MIT. No new
repository or runtime dependency was imported. Reference reports record
SHA-256 hashes of the consulted installed source files.

### Binary threshold classifiers and unweighted CART

`src/sklearn_threshold.f90` adapts FixedThresholdClassifier and
TunedThresholdClassifierCV behavior from scikit-learn 1.6.1
`model_selection/_classification_threshold.py`, `metrics/_scorer.py`,
`utils/_response.py`, and the stratified splitters in `model_selection/_split.py`.
Their BSD-3-Clause notice is retained in `LICENSES/scikit-learn-COPYING`.
The existing sklearn-derived CART kernel now also handles omitted weights;
its prior retained attribution continues to apply. Reference reports record
hashes of consulted installed source files. Original Fortran interfaces,
callbacks and validation code remain MIT. No external repository or runtime
dependency was imported.

### RandomTreesEmbedding and KernelCenterer

`src/sklearn_tree_embedding.f90` adapts sklearn 1.6.1 `ensemble/_forest.py`,
`ensemble/_base.py`, and `preprocessing/_encoders.py`. Adapted contracts include
sparse one-hot output, forest decision-path assembly, fractional sample
controls, weighted leaf thresholds and best-first leaf budgets, reusing the
retained sklearn-derived ExtraTree kernel and NumPy-compatible RNG. The source BSD notice
remains in `LICENSES/scikit-learn-COPYING`.

`src/sklearn_kernel_centering.f90` adapts sklearn `preprocessing/_data.py` and
NumPy 2.2.6's pairwise summation ordering from
[numpy/_core/src/umath/loops_utils.h.src](https://github.com/numpy/numpy/blob/v2.2.6/numpy/_core/src/umath/loops_utils.h.src).
NumPy copyright (c) 2005-2024 NumPy Developers; its BSD notice is retained in
`LICENSES/numpy-COPYING`. Consulted file SHA-256:
`ed85d5b99f0b457cb7a316bf8c4acb884034bbbb81a89c5cedb62be80bf7c4f8`.

The tested sklearn tree binary exports FEATURE_THRESHOLD=0 despite its .pxd
initializer of 1e-7. The native grouping now follows the observed runtime;
validation records source and binary hashes and reads the exported capsule
without modifying it. Original interfaces and validation remain MIT.
No external runtime dependency was added.


### Neighbor graph transformers and CSR storage

`src/sklearn_neighbor_graph.f90` adapts the behavior of scikit-learn 1.6.1
`sklearn/neighbors/_graph.py` and `_base.py` (The scikit-learn developers,
BSD-3-Clause; retained in `LICENSES/scikit-learn-COPYING`). The native brute
implementation uses existing package metrics and stable ordering rather than
copying upstream Cython heap/partition code. Dense versus CSR stored-edge
semantics and k+1 distance-mode selection follow these sources.
`src/sklearn_sparse.f90` is original MIT Fortran storage code using the standard
compressed-row representation; no SciPy implementation code is copied.
Reference checks use installed sklearn, SciPy and NumPy only during validation.


### Iterative multivariate imputation

`src/sklearn_iterative_impute.f90` adapts scikit-learn 1.6.1
`sklearn/impute/_iterative.py` (The scikit-learn developers, BSD-3-Clause).
The retained license is `LICENSES/scikit-learn-COPYING`. Round-robin fitting,
feature ordering, correlation-weighted neighborhoods, convergence, empty-feature
handling, prediction clipping and posterior mean guards follow that source.
Bayesian ridge fitting and NumPy-compatible MT19937 use existing package code
with its existing notices. The truncated-Gaussian inverse-CDF implementation
is original Fortran using intrinsic erf/erfc, centered Newton iteration and
monotone bisection; no SciPy implementation or approximation coefficients are
copied or distributed. SciPy is used only by the installed validation reference.


### Histogram gradient boosting and numeric tree grower

`src/sklearn_hist_gradient_boosting.f90`, `sklearn_histogram_tree.f90` and
`sklearn_histogram_binning.f90` adapt scikit-learn 1.6.1
`ensemble/_hist_gradient_boosting/{gradient_boosting.py,binning.py,grower.py,
splitting.pyx,histogram.pyx}`, `_loss/{loss.py,_loss.pyx.tp}`, and the lower
weighted percentile contract in `utils/stats.py`. Copyright The scikit-learn
developers, BSD-3-Clause; retained in `LICENSES/scikit-learn-COPYING`.
Numeric binning, best-first Newton splits, missing routing, monotonic bounds,
loss derivatives, baseline/link functions, nonsmooth terminal refits and
training-loss stopping follow those contracts. Mergesort and histogram storage
are native Fortran implementations. The existing NumPy-derived legacy RNG
notices also cover its full uint32 seeding helper; no new runtime or external
implementation is linked or distributed. Original contributions retain MIT.


### Image patch extraction and reconstruction

`src/sklearn_image.f90` adapts the enumeration, with-replacement sampling,
overlap accumulation and reconstruction denominator in scikit-learn 1.6.1
`feature_extraction/image.py` (`PatchExtractor`, `extract_patches_2d`,
`reconstruct_from_patches_2d`, `_compute_n_patches`). Copyright The scikit-learn
developers; BSD-3-Clause terms are retained in `LICENSES/scikit-learn-COPYING`.
The existing NumPy-derived RandomState helper supplies sampling. Original
Fortran storage, overloads and quiet IEEE arithmetic retain the project MIT
license. No new external implementation or runtime dependency is linked.


### Neighborhood components analysis and L-BFGS-B

`src/sklearn_nca.f90` adapts scikit-learn 1.6.1 `neighbors/_nca.py`, its
soft leave-one-out same-class objective and analytic gradient, initialization,
warm starts and optimizer/callback contracts. LDA initialization follows the
SVD scaling in `discriminant_analysis.py`; PCA uses the existing native Jacobi
SVD. Copyright The scikit-learn developers, BSD-3-Clause; terms are retained
in `LICENSES/scikit-learn-COPYING`. Original Fortran adapters retain MIT.

`vendor/lbfgsb` contains numerical source, License.txt and fpm.toml
from Jacob Williams's lbfgsb 1.0.0, commit
`bcb0ddc71ae1afdf5715ededaf9453aa704c2384`:
https://github.com/jacobwilliams/lbfgsb/tree/1.0.0 . It is the modern Fortran
refactoring of L-BFGS-B 3.0 by J. Nocedal and J. L. Morales, originally Ciyou Zhu,
R. H. Byrd, P. Lu-Chen and J. Nocedal. Upstream identifies copyright Regents of
the University of California and licenses it under BSD-3-Clause. Its complete
upstream License.txt, authorship headers and manifest are retained in place;
PROVENANCE.json retains upstream normalized SHA256 hashes and records a local
patch: lnsrlb receives Iprint so the ascent-direction diagnostic respects silent
mode. A second patch reconstructs real64 DDOT/DAXPY accumulation from OpenBLAS
SkylakeX, with existing OpenBLAS BSD notices retained; this changes rounding,
while L-BFGS-B algorithm logic and termination tests remain unchanged. The source
files and license/manifest were originally compared against the upstream tag,
differing only in Windows line endings. The files were sourced from SciFort's dependency
cache; no SciFort optimizer adapter is copied. The numerical kernel is an
internal implementation dependency of a core sklearn algorithm, rather than
an additional public ML extension. No Python, SciPy or external BLAS binary is linked.


### DictVectorizer, FeatureHasher and MurmurHash3

`src/sklearn_feature_extraction.f90` adapts scikit-learn 1.6.1
`feature_extraction/_dict_vectorizer.py`, `_hash.py` and `_hashing_fast.pyx`:
numeric/categorical and iterable-string expansion, vocabulary ordering,
unknown-name handling, restriction, inverse mapping, signed hash columns and
sparse collision accumulation. Copyright The scikit-learn developers;
BSD-3-Clause terms are retained in `LICENSES/scikit-learn-COPYING`.
Native ordered records, hash-table storage and stable mergesort are original
project contributions under MIT; adapted numerical reductions retain their
upstream attribution below. No SciPy sparse
implementation is copied or linked.

`src/sklearn_murmurhash.f90` is an original Fortran implementation of Austin
Appleby's public-domain MurmurHash3 x86_32 algorithm, as used by sklearn's
`utils/murmurhash.pyx` wrapper. Attribution and the public-domain provenance are
stated in that installed wrapper. The native implementation uses explicit
little-endian byte assembly and bounded int64 products to implement uint32
modular arithmetic. Signed output and UTF-8/raw-byte behavior are checked
against the installed sklearn helper. No external hash library, C++ source or
binary is distributed or linked by this increment. Original Fortran code
retains MIT; sklearn-derived contracts retain their BSD notices.

Sparse inverse duplicate reduction follows SciPy 1.15.3
`sparse/_compressed.py::_get_intXint` and NumPy 2.2.6
`numpy/_core/src/umath/loops_utils.h.src` contiguous binary64 pairwise summation.
The native quiet-IEEE reduction is reused from this project's attributed
KernelCenterer port. SciPy and NumPy BSD terms are retained in
`LICENSES/scipy-COPYING` and `LICENSES/numpy-COPYING`. The NumPy upstream source
SHA256 was reverified as ed85d5b99f0b457cb7a316bf8c4acb884034bbbb81a89c5cedb62be80bf7c4f8.

### FunctionTransformer and TransformedTargetRegressor

`src/sklearn_function_transformer.f90` and `src/sklearn_compose.f90` adapt the
contracts and fitting/check order of scikit-learn 1.6.1
`preprocessing/_function_transformer.py` and `compose/_target.py`, including
feature metadata, cloned transformers, target reshaping and sampled inverse
checks. Copyright The scikit-learn developers; BSD-3-Clause terms remain in
`LICENSES/scikit-learn-COPYING`. Dense inverse tolerance follows sklearn's
`utils/validation.py::_allclose_dense_sparse`; wrapper checks follow NumPy
allclose defaults. Native callback interfaces, allocatable storage adapters
and static-rank prediction methods are original MIT contributions. Existing
weighted SVD, quiet arithmetic and source-conditioned CART validation helpers
retain their earlier attribution. No additional dependency is introduced.

Reference API documentation:
https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.FunctionTransformer.html
https://scikit-learn.org/1.6/modules/generated/sklearn.compose.TransformedTargetRegressor.html

### ColumnTransformer and FeatureUnion

`src/sklearn_feature_composition.f90` adapts dense orchestration contracts from
scikit-learn 1.6.1 `compose/_column_transformer.py` and `pipeline.py`: branch
validation, cloned column transforms, fitted union lists, dropped/empty branches,
remainder selection, array column indexing, weighted concatenation,
feature names and output slices. Copyright The scikit-learn developers;
BSD-3-Clause terms remain in `LICENSES/scikit-learn-COPYING`. Native polymorphic
storage, recursive dispatch, explicit named matrix selection and shortest
round-trip numeric name formatting are original MIT contributions. Existing
child model implementations retain their earlier notices. No additional
source dependency or external Fortran repository is imported by this increment.

Reference APIs:
https://scikit-learn.org/1.6/modules/generated/sklearn.compose.ColumnTransformer.html
https://scikit-learn.org/1.6/modules/generated/sklearn.pipeline.FeatureUnion.html

### Sequential Pipeline and recursive transformer protocol

`src/sklearn_pipeline.f90` adapts scikit-learn 1.6.1 `pipeline.py` contracts for
step validation, intermediate fit_transform ordering, final fit/transform,
method delegation, scoring, inverse order, feature names and slicing.
Copyright The scikit-learn developers; BSD-3-Clause terms are retained in
`LICENSES/scikit-learn-COPYING`. Native typed prediction/target adapters,
allocatable step bookkeeping and the abstract dense_transformer bridge in
`src/sklearn_transformer_protocol.f90` are original MIT contributions. Existing
child implementations and weighted SVD retain their earlier notices. There is
no new external dependency or imported Fortran repository in this increment.

The validation-only KNN certificate uses sklearn neighbor APIs and precomputed
metric aggregation to distinguish admissible distance ties/cancellation from
pipeline errors. It checks actual fitted training arrays, target order,
neighbor geometry, measured feature perturbations and explicit floating-point
bounds. It does not copy/link a new neighbor implementation into the library.
Reference API: https://scikit-learn.org/1.6/modules/generated/sklearn.pipeline.Pipeline.html


### Model-based feature selection (SelectFromModel)

`src/sklearn_model_selection_features.f90` adapts scikit-learn 1.6.1
`feature_selection/_from_model.py` and `_base.py` contracts for coefficient
norms, automatic/scaled thresholds, stable caps, prefit copying, incremental
fitting, support masks, feature names and transforms. Copyright The scikit-learn
developers; BSD-3-Clause terms remain in `LICENSES/scikit-learn-COPYING`.
Native typed dispatch, callback interfaces and clone bookkeeping are original
MIT contributions. Existing child models retain their earlier notices.

The validation-only tree certificate independently reconstructs weighted CART
impurities, optimal split losses and feature contributions to handle the
previously documented native/source tie traversal difference; sklearn remains
the feature-selection oracle on these certified importances. No external
repository, dependency or extension algorithm is imported in this increment.
Reference API: https://scikit-learn.org/1.6/modules/generated/sklearn.feature_selection.SelectFromModel.html


### General parameter grids and searches

`src/sklearn_parameter_space.f90` and `src/sklearn_search.f90` adapt scikit-learn
1.6.1 `model_selection/_search.py`, `_validation.py`, `_split.py` and
`utils/_random.pyx` contracts for Cartesian grids, parameter sampling, default
folds, split/aggregate/rank tables, cloning/refitting and delegation. Copyright
The scikit-learn developers; BSD-3-Clause terms remain in
`LICENSES/scikit-learn-COPYING`. The existing NumPy legacy RNG retains its earlier
notices. Typed parameter/callback storage, mixed-radix indexing and estimator
adapters (`src/sklearn_search_adapters.f90`) are original MIT contributions.
No external repository/dependency or public extension algorithm is imported.

The validation-only rank certificate calls SciPy's public rankdata API on
native mean scores and bounds source/native ordering changes due to roundoff;
it does not copy/link a SciPy ranking implementation into the Fortran library.
Reference APIs:
https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.GridSearchCV.html
https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.RandomizedSearchCV.html


### General cross-validation and out-of-fold prediction

`src/sklearn_validation.f90` adapts scikit-learn 1.6.1
`model_selection/_validation.py` and `_split.py` contracts for fold fitting,
scoring, result artifacts, class encoding, partition checks, response alignment
and inverse prediction ordering. Copyright The scikit-learn developers;
BSD-3-Clause terms remain in `LICENSES/scikit-learn-COPYING`. Typed options,
result/model slots and callback adapters are original MIT contributions.
Existing native estimator/search/composition implementations retain their earlier
notices. No external repository, dependency or public extension algorithm is
imported by this increment.
Reference APIs:
https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.cross_validate.html
https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.cross_val_predict.html
https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.cross_val_score.html

Learning curves, validation curves and permutation-test significance in
`src/sklearn_validation.f90` additionally adapt sklearn 1.6.1
`model_selection/_validation.py` and `_split.py`: prefix sizing, clone/update
order, incremental fit parameters, fold scheduling, grouped target permutations,
legacy RNG consumption and corrected empirical p-values. These portions retain
the sklearn BSD-3-Clause notice above and in LICENSES/scikit-learn-COPYING.
Typed result/options containers, native adapters and tests are original MIT
contributions. No external repository was imported for this increment.

`src/sklearn_sample_generators.f90`, re-exported by `sklearn_datasets`, adapts
sklearn 1.6.1 `datasets/_samples_generator.py`: make_friedman1/2/3,
make_sparse_uncorrelated, make_s_curve, make_swiss_roll (including hole sampling),
and make_gaussian_quantiles. Feature/target formulas, discrete sample ordering,
Gaussian draw orientation, radial quantile labels and seeded shuffles follow that
BSD-3-Clause source. The sklearn notice and LICENSES/scikit-learn-COPYING remain
applicable. Native interfaces, checks and tests are original MIT contributions.
These generators reuse the existing separately attributed NumPy-compatible RNG;
no additional external code or dependency was imported.

`src/sklearn_classification_datasets.f90`, re-exported by `sklearn_datasets`,
adapts sklearn 1.6.1 `datasets/_samples_generator.py` make_classification,
_generate_hypercube and make_hastie_10_2: weighted cluster allocation, binary
vertices, random covariance and feature blocks, flip masks, affine transforms,
seeded permutations and the Hastie radial boundary. Existing
`sklearn_bagging_sampling` follows `utils/_random.pyx` sample_without_replacement;
its pool allocation is now deferred to the permutation branch. Upstream
BSD-3-Clause terms and LICENSES/scikit-learn-COPYING remain applicable. Typed
options, native interfaces and diagnostics are original MIT contributions.
The existing separately attributed legacy NumPy RNG is reused unchanged.

## Gaussian-process kernel expressions and SciFort Bessel support

`src/sklearn_gp_kernels.f90` adapts sklearn 1.6.1 gaussian_process/kernels.py:
RBF, Matern, RationalQuadratic, ExpSineSquared, DotProduct, ConstantKernel,
WhiteKernel, Sum, Product and Exponentiation covariance/diagonal/log-gradient
contracts and hyperparameter ordering. GP integration adapts _gpr.py and _gpc.py
fixed-kernel training, prior/posterior uncertainty and fitted kernel cloning.
The existing sklearn BSD-3-Clause terms and LICENSES/scikit-learn-COPYING apply.
Flat typed expressions, native interfaces and diagnostics are original MIT work.

`src/sklearn_bessel_k.f90` adapts the MIT SciFort helper
`c:/fortran/scifort/src/special/bessel_k.f90`, inspected 2026-11-22, SHA256
b03ec89063b912c46e2d0899d79f10eb0375b81cc978ffb2808fc82798d0a53d.
Copyright (c) 2026 SciFort contributors. Its MIT header is retained and the full
license is retained in LICENSES/scifort-MIT.txt. Changes rename the module, use
this package's real64 kind and intrinsic IEEE value helpers, and keep only
log_besselk public for internal kernel support. SciFort's defining-integral,
log-scaling, Gauss-Legendre quadrature and large-argument asymptotic routines
supply the general Matern calculation. No SciFort runtime library is linked.
The general Matern log-length derivative uses the standard K-order recurrence;
independent sklearn central differences and SciPy Bessel values validate it.
This numerical support is excluded from the public extension inventory.

The GP regressor further adapts sklearn 1.6.1 gaussian_process/_gpr.py matrix
outputs, scalar/vector alpha, target normalization, joint log likelihood and
trace gradients, non-PD likelihood fallback, cloning semantics and bounded
optimizer/restart scheduling. `sklearn_gp_kernels` adds ordered log-bound storage
and composition. Scalar reduction order follows NumPy 2.2.6
_core/src/umath/loops_utils.h.src, also used by the existing mutual-info backend;
LICENSES/numpy-COPYING and the existing NumPy notices apply. The previously
vendored L-BFGS-B 3.0 solver is reused unchanged under its retained notices.
Native multi-rank interfaces, diagnostic storage and optimizer controls are
original MIT contributions. No additional third-party code or runtime dependency
is imported for this increment.

`src/sklearn_gp_classification.f90` further adapts sklearn 1.6.1
`gaussian_process/_gpc.py`: GPML Algorithm 5.1 likelihood derivatives, binary
posterior-mode caching, bounded optimizer/restart scheduling (including the
pinned classifier's exponentiated restart-theta rule), cloned/mutated evaluation
and independent OVR head kernels. `multiclass.py` supplies the head ordering and
mean likelihood contract. NumPy 2.2.6 pairwise reduction semantics reuse the
existing translated helper under LICENSES/numpy-COPYING; the standard runtime
log1p function is called through ISO_C_BINDING. Existing sklearn BSD and vendor
L-BFGS-B notices remain applicable. Typed per-head storage, cache diagnostics and
native interfaces are original MIT contributions. No additional source package
or third-party runtime dependency is imported.


The one-vs-one path in `src/sklearn_gp_classification.f90` adapts scikit-learn
1.6.1 `gaussian_process/_gpc.py` and `multiclass.py`: lexicographic class pairs,
row subset selection, independent binary fits, mean likelihood and the bounded
confidence voting correction. The existing BSD-3-Clause attribution in
LICENSES/scikit-learn-COPYING applies. Native padded subset maps, state layout,
validation drivers and interfaces are original MIT contributions. No additional
third-party source package or dependency is imported.


`src/sklearn_gaussian_process.f90` adds the `sample_y` contract from scikit-learn
1.6.1 `gaussian_process/_gpr.py`: prior/posterior moments, independent target
sampling and target-major RNG scheduling. The covariance-factor sampling rule
follows NumPy 2.2.6 RandomState's multivariate-normal SVD contract. Existing
LICENSES/scikit-learn-COPYING, LICENSES/numpy-COPYING and NumPy RNG notices apply.
The native scaled Jacobi factorization, explicit-rank Fortran interfaces and
validation certificates are original MIT contributions. No additional source
package, dependency or runtime library is imported.


`src/sklearn_factor_analysis.f90` extends the existing adaptation of scikit-learn
1.6.1 `decomposition/_factor_analysis.py` with randomized-SVD fitting and the
`_ortho_rotation` varimax/quartimax iteration. `src/sklearn_randomized_svd_core.f90`
adds explicit power counts and the automatic no-normalizer/LU rule from
`utils/extmath.py`, preserving its previous default path. Existing sklearn BSD
notices and LICENSES/scikit-learn-COPYING apply. Native null-space completion,
diagnostic storage and Fortran interfaces are original MIT contributions. The
existing NumPy-compatible RNG is reused under its retained notices. No additional
source package, runtime or dependency is imported.


`src/sklearn_decomposition.f90` further adapts scikit-learn 1.6.1
`decomposition/_pca.py` (`_assess_dimension`, `_infer_dimension`, component selection)
and `decomposition/_base.py` (probabilistic covariance and precision contracts),
plus PCA sample likelihoods. Minka's automatic PCA dimensionality method is
credited in the source and sklearn's original documentation. Existing
LICENSES/scikit-learn-COPYING and BSD notices apply. Typed dimension-mode
selection, fitted diagnostic storage, Cholesky scoring interfaces and validation
certificates are original MIT contributions. No additional source package,
third-party runtime or dependency is imported.


`src/sklearn_decomposition.f90` adds solver routing, uncentered-Gram covariance
PCA and randomized training-coordinate contracts from scikit-learn 1.6.1
`decomposition/_pca.py`. `src/sklearn_randomized_svd_core.f90` extends its existing
adaptation of `utils/extmath.py` with oversampling, power normalizers, sign control
and output rank truncation. Existing sklearn BSD and NumPy RNG notices apply;
LICENSES/scikit-learn-COPYING remains the upstream license. Native orthogonal
null completion, Fortran controls and diagnostic storage are original MIT
contributions. No additional source package, runtime or dependency is imported.


`src/sklearn_decomposition.f90` extends TruncatedSVD using the contracts in
scikit-learn 1.6.1 `decomposition/_truncated_svd.py`: randomized factorization,
right-vector sign selection, actual training projections and population variance
ratios. `src/sklearn_randomized_svd_core.f90` generalizes its existing adaptation
of `utils/extmath.py` to dense/CSR products. Existing sklearn BSD and NumPy RNG
notices apply; LICENSES/scikit-learn-COPYING is retained. Native CSR transpose
products, duplicate-aware variance, generic Fortran interfaces and diagnostic
storage are original MIT contributions. No external source package, runtime or
dependency is imported.


`src/sklearn_kernel_pca.f90` adds learned pre-images following scikit-learn
1.6.1 `decomposition/_kernel_pca.py` `_fit_inverse_transform` and
`inverse_transform`: the uncentered latent kernel, alpha-regularized positive
definite solve, stored training coordinates and kernel reconstruction. Existing
sklearn BSD attribution and LICENSES/scikit-learn-COPYING remain retained.
Native Fortran bindings, input contracts, Cholesky calls and refit-state clearing
are original MIT contributions. No new external code or dependency is imported.


`src/sklearn_discriminant_analysis.f90` adapts scikit-learn 1.6.1
`discriminant_analysis.py` `LinearDiscriminantAnalysis._solve_svd` and
`transform`: within-class standardization, absolute/relative rank thresholds,
weighted between-class SVD, discriminant coefficients and projection.
The existing sklearn BSD notice and LICENSES/scikit-learn-COPYING are retained.
Native Fortran interfaces, thin-SVD calls, rank diagnostics, optional covariance
storage and refit clearing are original MIT contributions. No new external
source package or dependency is imported.


`src/sklearn_discriminant_analysis.f90` adds the generalized eigen formulation
from scikit-learn 1.6.1 `discriminant_analysis.py`
`LinearDiscriminantAnalysis._solve_eigen`: within/total covariance shrinkage,
generalized eigenvector normalization, full-basis classifier coefficients and
uncentered projection. Existing sklearn BSD notices and
LICENSES/scikit-learn-COPYING are retained. Native Fortran bindings, Cholesky
whitening, eigen diagnostics, refit-state clearing and numerical certificates
are original MIT contributions. No external source package or dependency is
imported.


`src/sklearn_discriminant_analysis.f90` adds scikit-learn 1.6.1
`discriminant_analysis.py` `_cov` / `_class_cov` automatic shrinkage semantics:
classwise standardization, Ledoit-Wolf estimation and covariance rescaling.
Corrected variance and constant-feature bounds follow `utils/extmath.py`
`_incremental_mean_and_var` and `preprocessing/_data.py` `_is_constant_feature`.
The existing native Ledoit-Wolf estimator and retained sklearn BSD notice in
LICENSES/scikit-learn-COPYING apply. Fortran mode/diagnostic interfaces, centered
margin evaluation and numerical certificates are original MIT contributions.
No additional source package or external Fortran runtime is imported.


`src/sklearn_discriminant_analysis.f90` adds class-prior handling from
scikit-learn 1.6.1 `discriminant_analysis.py` LDA/QDA `fit`: LDA prior
renormalization, QDA retained prior weights, weighted covariance/geometry and
log-prior intercepts. Its wide-QDA path follows the source's thin singular-value
regularization and projected quadratic scoring. Existing sklearn BSD notice
and LICENSES/scikit-learn-COPYING remain retained. Native input/diagnostic
interfaces, safe zero-prior logarithms, positive-reference margins and orthogonal
null completion are original MIT contributions. No external source dependency
is imported.


`src/sklearn_naive_bayes.f90` extends discrete NB following scikit-learn 1.6.1
`naive_bayes.py` `_BaseDiscreteNB.partial_fit`, class-prior updates and
MultinomialNB/BernoulliNB/ComplementNB count and smoothed-feature updates.
Existing sklearn BSD attribution and LICENSES/scikit-learn-COPYING are retained.
Native Fortran streaming/weight interfaces, fitted diagnostics, safe absent-class
and undefined-value handling and input contracts are original MIT contributions.
No external source package or runtime dependency is imported.


CategoricalNB zero smoothing, force_alpha flooring, unnormalized class priors,
zero-mass behavior and latest-batch category metadata follow scikit-learn 1.6.1
`naive_bayes.py` CategoricalNB and _BaseDiscreteNB. Existing sklearn BSD notices
and LICENSES/scikit-learn-COPYING remain retained. Native safe zero logarithms,
explicit undefined-value handling, range contracts and validation identities
are original MIT contributions. No external source package is imported.


NearestCentroid priors, standardized discriminants, softmax probabilities and
uniform-distance prediction routing follow scikit-learn 1.6.1
`neighbors/_nearest_centroid.py` and DiscriminantAnalysisPredictionMixin in
`discriminant_analysis.py`. Existing sklearn BSD notices and
LICENSES/scikit-learn-COPYING remain retained. Native explicit undefined-value
handling, range checks, interfaces and validation certificates are original
MIT contributions. No external source package is imported.


Discrete NB nonnegative/feature-wise smoothing, force_alpha and Complement
addition-before-subtraction order follow sklearn 1.6.1 `naive_bayes.py`
_BaseDiscreteNB, MultinomialNB, BernoulliNB and ComplementNB. Existing sklearn
BSD notices and LICENSES/scikit-learn-COPYING remain retained. Native safe
IEEE likelihood evaluation, explicit undefined-value handling, range contracts,
interfaces and independent validation identities are original MIT contributions.
No external source package is imported.


Discrete NB CSR fitting, sparse likelihoods and Bernoulli per-entry thresholding
follow sklearn 1.6.1 `naive_bayes.py` and `preprocessing/_data.py` binarize.
Existing sklearn BSD notices and LICENSES/scikit-learn-COPYING remain retained.
Native CSR overloads, sparse event accumulation, quiet IEEE integration,
structure/range contracts and validation identities are original MIT
contributions. Existing native CSR/IEEE helpers are reused; no external source
package or Fortran dependency is imported.

Coordinate-descent NMF adapts sklearn 1.6.1 `decomposition/_nmf.py` and
`decomposition/_cdnmf_fast.pyx`, retaining the scikit-learn BSD notices above and
in `LICENSES/scikit-learn-COPYING`. Local reference SHA256 values:

- `_nmf.py`: `6f0ed846e1531f773eb82de20dfa4f07e57f53fa472f3f8c576e8ee3d7007369`
- `_cdnmf_fast.pyx`: `bb378d434b38e28c07c04f0cc9afbf5d996a3ceedbd5f56322dbda36fbd9b4fc`

The adapter reuses the existing attributed MiniBatchNMF NNDSVD initializer and
NumPy-compatible legacy RNG; no upstream source package is imported. Native
Fortran interfaces, working-range diagnostics and independent reconstruction
and objective validation are original MIT contributions. No additional runtime
dependency or public algorithm extension is introduced.


Positive linear regression uses the sklearn 1.6.1 `_base.py`, `_ridge.py` and
`_coordinate_descent.py` contracts. The NNLS backend adapts SciPy 1.15.3's
Lawson-Hanson QR active set and LAPACK 3.12.0 positive-diagonal reflector/rotation
conventions. SciPy BSD terms are retained in `LICENSES/scipy-COPYING`; LAPACK
BSD terms and university copyright notices are retained in
`LICENSES/lapack-LICENSE`. The native implementation corrects the stale final
QR-tail entry observed in SciPy 1.15.3. It does not import a SciPy/LAPACK binary
or require a new runtime dependency. Original Fortran adapters, checked ranges,
certificates and tests remain MIT contributions.

Pinned primary reference files (copies archived in ignored validation results):

- [SciPy 1.15.3 `_cython_nnls.pyx`](https://github.com/scipy/scipy/blob/v1.15.3/scipy/optimize/_cython_nnls.pyx): `eaa84be52696f2ba5b87295ee56895b7e89bb31e0e83378c43a628de7d1a47cd`
- [LAPACK 3.12.0 `dlarfgp.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.0/SRC/dlarfgp.f): `92be2c8b8483629c586b0ca43438299c64a7c5f000e7b843412a75c5df30f16c`
- [LAPACK 3.12.0 `dlartgp.f`](https://github.com/Reference-LAPACK/lapack/blob/v3.12.0/SRC/dlartgp.f): `883db0660892cc772839e624243194f73ec8991858e528016071744a0a350dec`

The dense free `non_negative_factorization` adapter follows sklearn 1.6.1
`decomposition/_nmf.py`, including automatic rank inference and fixed-H
initialization. It reuses the attributed CD and MU kernels. Original Fortran
interfaces, validation and tests are MIT contributions; retained sklearn BSD
terms continue to apply to the translated algorithm contracts.

### HashingVectorizer and text analyzers

`src/sklearn_hashing_text.f90` translates the scikit-learn 1.6.1
`feature_extraction/text.py` HashingVectorizer contract and its word/character/
character-within-word analyzer algorithms. The 318-entry English stop-word table
is copied from that release's `feature_extraction/_stop_words.py`. Copyright
The scikit-learn developers; retained BSD-3-Clause terms are in
`LICENSES/scikit-learn-COPYING`. Source SHA256 digests are pinned in the reference
reports. Hashing reuses the already attributed native MurmurHash3 and
FeatureHasher implementation. No additional upstream repository or runtime
library is imported. Original Fortran interfaces, checked storage and tests
remain MIT contributions. ASCII analysis is an explicit native limitation.
The sklearn stop-list source credits the Glasgow Information Retrieval Group
for the original English list, with source location
`http://ir.dcs.gla.ac.uk/resources/linguistic_utils/stop_words`.

### Normalizer, Binarizer and sparse preprocessing

`src/sklearn_stateless_preprocessing.f90` adapts the scikit-learn 1.6.1
`preprocessing/_data.py` Normalizer/Binarizer/free-function contracts,
`utils/sparsefuncs.py`, `utils/sparsefuncs_fast.pyx` and `utils/extmath.py` norm
semantics. Copyright The scikit-learn developers; BSD-3-Clause terms remain in
`LICENSES/scikit-learn-COPYING`. Sparse max canonicalization follows SciPy 1.15.3
`sparse/_compressed.py` and `sparse/_data.py`; retained SciPy BSD terms are in
`LICENSES/scipy-COPYING`. Reference reports pin these source digests and versions.
The native stable sorting, owned storage, feature-name/protocol adapters and
quiet-arithmetic integration are original MIT contributions. Shared NB dispatch
now forwards the existing underlying sample-weight argument. No C++ sorting
implementation, new numerical binary or external runtime is imported.

### PolynomialFeatures

`src/sklearn_polynomial.f90` adapts scikit-learn 1.6.1
`preprocessing/_polynomial.py` and `_csr_polynomial_expansion.pyx`: feature
ordering, degree controls, dense multiplication association, sparse storage
behavior and metadata contracts. Copyright The scikit-learn developers; retained
BSD-3-Clause terms are in `LICENSES/scikit-learn-COPYING`. The higher-degree
sparse multiplication behavior follows SciPy 1.15.3 `sparse/_compressed.py`;
retained SciPy BSD terms remain in `LICENSES/scipy-COPYING`. Reference reports
pin the source files/versions. The native implementation corrects noncanonical
CSR duplicate expansion and empty-output metadata/stacking defects observed in
sklearn 1.6.1; raw source outcomes remain in validation reports. Exact checked
counting, streaming buffers, column ranking, lazy metadata and protocol adapters
are original MIT contributions. No additional runtime library is imported.

### Image/grid graphs and quiet subtraction

`src/sklearn_image_graph.f90` adapts scikit-learn 1.6.1
`feature_extraction/image.py` (`_make_edges_3d`, `_compute_gradient_3d`, mask
compaction, `grid_to_graph`, `img_to_graph`). Copyright The scikit-learn
developers; retained BSD-3-Clause terms are in `LICENSES/scikit-learn-COPYING`.
The row-sorted, owned native CSR builder, range checks and shape adapters are
original MIT contributions. The implementation corrects the source's unsqueezed
singleton-axis mask selection; source exceptions remain in reference reports.
The shared quiet-subtraction boundary correction is original MIT arithmetic,
verified independently against NumPy float64 subtraction; the existing NumPy
BSD notice remains retained. No new external runtime code or dependency is added.


## SGD truncated gradients, schedules and shuffling (BSD)

`src/sklearn_sgd.f90` additionally translates L1/elastic-net cumulative
truncation (`l1penalty`), optimal-rate initialization, adaptive-rate reduction
and WeightVector64 lazy averaging from the sklearn 1.6.1 sources identified
above. L1 follows the method credited upstream to Y. Tsuruoka, J. Tsujii and
S. Ananiadou (2009). The update order preserves the source's lazy averaging
before L1 truncation, including its non-arithmetic-average behavior.
Scalar seed draws and per-class OVR streams follow `_stochastic_gradient.py`;
forward Fisher-Yates and unsigned xorshift follow the following sources:

- `utils/_seq_dataset.pyx.tp`: `90a4faefb8dbb83c55266db5f0710366b01a54d902dfa89ab303a2a089ca2d5f`
- `utils/_random.pxd`: `d25e4ddf7935cbf0a6b3e41a387d76c96ca64fffb6148ee7ab5a1b082a5e287d`

The existing attributed NumPy-compatible MT19937 backend is reused. No
dependency was added; the project remains MIT with retained BSD notices.


## SGD warm fits, initialization and additional losses (BSD)

`src/sklearn_sgd.f90` further adapts sklearn 1.6.1
`linear_model/_stochastic_gradient.py`: BaseSGD parameter allocation,
SGDRegressor/SGDClassifier repeated-fit initialization, warm-start distinctions,
clock resets, binary initializer flattening, all nine classifier loss mappings
and `predict_log_proba`. Regression warm fits preserve the source's existing
standard/average buffers and ignore newly supplied initializers once fitted;
classifier warm fits allocate from the published coefficients, with explicit
initializers taking precedence. Huber and epsilon-insensitive classifier losses
reuse the already attributed `_sgd_fast.pyx.tp` loss formulas. The source hashes
are unchanged from the retained SGD notices above. Original contributions
remain MIT, with complete sklearn BSD terms in `LICENSES/scikit-learn-COPYING`.


`src/sklearn_sgd_clone.f90` is an original MIT implementation of SGD parameter-only
copying, following the `sklearn.base.clone` contract. Clone sites in native
multioutput, multiclass, voting/bagging/stacking, thresholding, feature selection,
validation and search reuse it; prefit branches preserve trained state. The
parameter adapters and recursive pipeline traversal are original typed Fortran
code. No additional third-party code or dependency was imported.


## CSR stochastic gradient descent (BSD)

The CSR paths in `src/sklearn_sgd.f90` further adapt sklearn 1.6.1
`linear_model/_base.py` (`make_dataset` and SPARSE_INTERCEPT_DECAY),
`utils/_seq_dataset.pyx.tp` (CSRDataset stored-row traversal),
`linear_model/_sgd_fast.pyx.tp` and `utils/_weight_vector.pyx.tp`
(stored-index updates, L1 truncation, lazy scaling and averaging).
The existing recorded source hashes apply. Sparse intercepts use 0.01 scaling;
explicit zeros and duplicate indices follow the stored-entry source contract.
The native CSR storage and typed overloads are original MIT contributions.
No additional dependency or public extension estimator was introduced.


## Stochastic multilayer perceptrons (BSD)

`src/sklearn_neural_network.f90` adapts sklearn 1.6.1
`neural_network/_multilayer_perceptron.py` (Glorot initialization, minibatches,
backpropagation, epoch losses and stopping), `_stochastic_optimizers.py`
(Adam and momentum/Nesterov SGD, inverse/adaptive learning rates) and
`_base.py` (activation derivatives and clipped logistic losses).
The full upstream BSD-3-Clause notice is retained in
`LICENSES/scikit-learn-COPYING`. NumPy-compatible scalar draws and permutations
reuse the previously attributed `sklearn_legacy_rng` implementation.
The typed interfaces, diagnostics, examples and validation harness are original
MIT contributions. Validation records hashes of the installed source modules,
and separately identifies the measured one-ULP rounding-sensitivity probes.

The MLP logistic activation also follows scipy.special.expit's negative
exponential-overflow saturation boundary, using an explicit guard to remain
safe with floating-point traps enabled. This mathematical behavior was checked
against SciPy 1.15.3; its BSD notice is retained in LICENSES/scipy-COPYING.


## L-BFGS multilayer perceptrons (BSD)

The L-BFGS paths in `src/sklearn_neural_network.f90` adapt sklearn 1.6.1
`neural_network/_multilayer_perceptron.py` (_fit_lbfgs, _loss_grad_lbfgs,
_pack and _unpack) and the already attributed `_base.py` loss/gradient
contracts. The optimizer adapter follows SciPy 1.15.3
`optimize/_lbfgsb_py.py` defaults and work-limit behavior, using the existing
vendored L-BFGS-B dependency. Upstream notices remain in
LICENSES/scikit-learn-COPYING, LICENSES/scipy-COPYING and the vendor directory.
The typed packing, native state diagnostics, tests, example and validation
harness are original MIT contributions. Validation retains installed-source
and vendored-optimizer hashes and explicitly records differing long-fit
endpoints. No additional dependency was imported.


## Warm-start multilayer perceptrons (BSD)

The warm-fit paths in `src/sklearn_neural_network.f90` further adapt sklearn
1.6.1 `neural_network/_multilayer_perceptron.py` (_fit, _validate_input and
_fit_stochastic): parameter reuse, feature/class checks, optimizer recreation,
seed handling and retained loss/patience/sample state. Existing initialization,
Adam/SGD and L-BFGS notices apply, with full BSD terms retained in LICENSES.
Native shape adapters, 64-bit counters, diagnostics, examples and validation
are original MIT contributions. Validation records unchanged installed-source
hashes and explicitly identifies the isolated roundoff-propagation check.


## MLP matrix targets (BSD)

The matrix-target paths in `src/sklearn_neural_network.f90` further follow
sklearn 1.6.1 `neural_network/_multilayer_perceptron.py` and `_base.py`:
shared multiresponse networks, sample/output loss normalization, supplied
backpropagation Jacobians, multilabel logistic outputs and binary losses.
Indicator prediction follows LabelBinarizer's threshold convention; scoring
follows sklearn uniform-average R2 and exact-match multilabel accuracy.
The complete sklearn BSD terms remain in LICENSES/scikit-learn-COPYING.
Typed rank overloads, matrix-returning prediction adapters, diagnostics,
analytic tests, example and validation harness are original MIT contributions.
No new dependency or extension estimator was added.


## Incremental multilayer perceptrons (BSD)

The incremental MLP paths further adapt sklearn 1.6.1
`neural_network/_multilayer_perceptron.py` (_fit, _fit_stochastic, partial_fit
and _validate_input), `_stochastic_optimizers.py` (cached optimizer fields and
iteration updates) and `utils/multiclass.py` (_check_partial_fit_first_call).
Existing full sklearn/SciPy BSD notices apply. The typed rank adapters, native
optimizer diagnostics and snapshot storage, tests, example and validation
harness are original MIT contributions. Installed-source hashes are retained
with validation results. No new dependency or public extension estimator was
introduced.

## MLP validation stopping (BSD)

Validation stopping further adapts scikit-learn 1.6.1
`neural_network/_multilayer_perceptron.py` (holdout scoring, patience, checkpoint
copies/restoration and warm-fit alias behavior), `model_selection/_split.py`
(ShuffleSplit/StratifiedShuffleSplit partition ordering), and
`utils/extmath.py` (`_approximate_mode` class allocation). Complete sklearn BSD
terms remain in LICENSES/scikit-learn-COPYING. Existing NumPy RNG attribution
also applies. Typed split/checkpoint diagnostics, native NaN handling under
floating-point traps, tests, example and reference harness are original MIT
contributions. No dependency or public extension estimator was added.

## CSR multilayer perceptrons (BSD contracts; MIT kernels)

The CSR overloads in `src/sklearn_neural_network.f90` retain scikit-learn 1.6.1
`neural_network/_multilayer_perceptron.py` sparse-input contracts: first-layer
affine products, transposed feature-gradient products, minibatch/holdout row
selection, solver controls and dense parameter/optimizer state. Existing
sklearn BSD terms remain in LICENSES/scikit-learn-COPYING. Typed adapters,
one-based CSR traversal kernels, nonmutation/shape checks, wide-input native
test, example and reference harness are original MIT contributions. Validation
records sklearn and SciPy sparse source hashes. No dependency or public
extension estimator was added.

## Frozen estimator adapter (BSD contracts; MIT implementation)

`src/sklearn_frozen.f90` follows scikit-learn 1.6.1 `frozen/_frozen.py` for
no-op fit, fitted-state checks, conditional method delegation, clone identity
and estimator-only parameters. Pipeline and calibration integration follow
`pipeline.py`, `base.py` and the existing native adapters. Scikit-learn BSD
terms remain in `LICENSES/scikit-learn-COPYING`. The borrowed Fortran pointers,
typed bridge protocol, tests, example and reference harness are original MIT
contributions. No external repository or dependency was imported.

## Single-class MLP encodings (BSD)

Single-class MLP fitting and prediction further follow scikit-learn 1.6.1
`neural_network/_multilayer_perceptron.py`, `preprocessing/_label.py`
(LabelBinarizer's one-class zero encoding and inverse thresholding), and
`model_selection/_split.py` (one-class stratified holdout ordering). Existing
sklearn BSD terms remain in LICENSES/scikit-learn-COPYING. Native encoding
diagnostics, allocation-after-validation adapters, typed tests, example and
reference harness are original MIT contributions. No dependency or public
extension estimator was added.


## MeanShift grid seeds and bandwidth sampling (BSD)

The `get_bin_seeds` helper and MeanShift/estimate_bandwidth additions in
`src/sklearn_cluster.f90` follow scikit-learn 1.6.1 `cluster/_mean_shift.py`:
frequency-filtered insertion-ordered grid seeds, nearest-even rounding,
float32 seed storage/multiplication, singleton-bin fallback and legacy-RNG
sampling without replacement. Scikit-learn BSD terms remain in
`LICENSES/scikit-learn-COPYING`; the existing NumPy RNG notices continue to
apply. The native hash table, diagnostics, tests, example and reference harness
are original MIT contributions. No dependency or extension algorithm was added.


## Low-rank matrices and regression samples (BSD contracts; MIT QR)

`src/sklearn_regression_datasets.f90` follows scikit-learn 1.6.1
`datasets/_samples_generator.py` make_low_rank_matrix and make_regression:
Gaussian economic-QR bases, singular profiles, informative coefficient draws,
conditional noise, target ranks and sample/feature permutations. Existing sklearn
BSD terms remain in `LICENSES/scikit-learn-COPYING`; existing NumPy RNG notices
continue to apply. The independent native Householder implementation follows
LAPACK's zero-tail reflector convention; no SciPy/LAPACK routine is linked or
copied. Typed adapters, quiet IEEE noise composition, tests, example and reference
harness are original MIT contributions. No dependency or extension was added.


## Seeded blob and geometric generators (BSD)

The make_blobs, make_moons and make_circles adapters in `src/sklearn_datasets.f90`
follow scikit-learn 1.6.1 `datasets/_samples_generator.py`: center/sample/scale
shapes, legacy NumPy draw order, remainder allocation, linspace endpoints,
shuffle/noise ordering and optional center output. Existing sklearn BSD terms
remain in `LICENSES/scikit-learn-COPYING`; existing NumPy RNG notices continue
to apply. Native rank adapters, count guards, quiet IEEE composition, tests,
example and reference harness are original MIT contributions. No dependency or
extension algorithm was added.


## Multilabel sample generation and Poisson draws (BSD)

`src/sklearn_multilabel_datasets.f90` follows scikit-learn 1.6.1
`datasets/_samples_generator.py` make_multilabel_classification: class/feature
probabilities, bounded label and positive length rejection, weighted distinct
class selection, unlabeled noise words, bag-of-words counts and indicators.
Sklearn BSD terms remain in `LICENSES/scikit-learn-COPYING`.

The private multiplicative/PTRS Poisson samplers and log-gamma approximation
adapt NumPy 2.2.6
[random/src/distributions/distributions.c](https://github.com/numpy/numpy/blob/v2.2.6/numpy/random/src/distributions/distributions.c).
Existing terms in `LICENSES/numpy-DISTRIBUTIONS-LICENSE.md`,
`LICENSES/numpy-RANDOM-LICENSE.md` and `LICENSES/numpy-COPYING` apply. The PTRS
method is attributed there to W. Hoermann, Insurance: Mathematics and Economics
12, 39-45 (1993). The implementation uses the existing legacy NumPy RNG and
reduction conventions. Native CSR growth, output overloads, canonical label sets,
diagnostics, tests, example and reference harness are original MIT contributions.
No dependency or public extension estimator was added.

## Bicluster generators and binomial draws (BSD)

`src/sklearn_bicluster_datasets.f90` follows scikit-learn 1.6.1
`datasets/_samples_generator.py` make_biclusters and make_checkerboard.
Sklearn BSD terms remain in `LICENSES/scikit-learn-COPYING`.
The private binomial inversion/BTPE and multinomial partition sampling adapt
[NumPy 2.2.6 distributions.c](https://github.com/numpy/numpy/blob/v2.2.6/numpy/random/src/distributions/distributions.c)
and its legacy random conventions. Existing terms in
`LICENSES/numpy-DISTRIBUTIONS-LICENSE.md`, `LICENSES/numpy-RANDOM-LICENSE.md`
and `LICENSES/numpy-COPYING` apply. Native interfaces, guards, logical masks,
tests, example and reference harness are original MIT contributions.
No dependency or extension algorithm was added.

## Dictionary signals and sparse SPD generation (BSD)

`src/sklearn_structured_datasets.f90` follows sklearn 1.6.1
`datasets/_samples_generator.py` make_sparse_coded_signal and
make_sparse_spd_matrix, including source draw/transposition ordering. It follows
SciPy 1.15.3 `sparse/_construct.py` _random for population selection,
round-half-to-even counts and Fortran-order sparse coordinates, and the existing
NumPy RandomState permutation/uniform/normal contracts. Terms remain in
`LICENSES/scikit-learn-COPYING`, `LICENSES/scipy-COPYING` and the retained
`LICENSES/numpy-*` files. Native interfaces, guards, dense/CSR adapters, tests,
example and reference harness are original MIT contributions. No new dependency
or public extension was introduced.

## Multilabel ranking metrics (BSD)

`src/sklearn_multilabel_ranking.f90` adapts sklearn 1.6.1
`metrics/_ranking.py` coverage_error, label_ranking_average_precision_score and
label_ranking_loss, including maximal-rank ties, degenerate-row conventions
and signed weighted averages. Terms remain in
`LICENSES/scikit-learn-COPYING`. Native grouped merge sorting, Fortran
interfaces, canonical CSR guards, quiet IEEE integration, tests, example and
reference harness are original MIT contributions. No dependency or public
extension algorithm was added.

## Quantile and deviance regression measures (BSD)

`src/sklearn_regression_metrics.f90` adapts sklearn 1.6.1
`metrics/_regression.py` mean_pinball_loss, mean_tweedie_deviance,
d2_tweedie_score, d2_pinball_score, d2_absolute_error_score and
root_mean_squared_log_error, plus `utils/stats.py` _weighted_percentile.
Sklearn terms remain in `LICENSES/scikit-learn-COPYING`. Linear percentile
interpolation follows NumPy 2.2.6 `_function_base_impl.py` _lerp conventions;
retained NumPy terms remain in `LICENSES/numpy-COPYING`. Native merge sorting,
rank/aggregation adapters, quiet IEEE helpers, diagnostics, tests, example and
reference harness are original MIT contributions. No dependency or public
extension algorithm was added.

## Hinge, top-k and discounted gain measures (BSD)

`src/sklearn_score_ranking.f90` adapts sklearn 1.6.1
`metrics/_classification.py` hinge_loss and `metrics/_ranking.py`
top_k_accuracy_score, dcg_score, ndcg_score and private tie-averaged gain
conventions. Sklearn BSD terms remain in `LICENSES/scikit-learn-COPYING`.
Native grouped merge sorting, linear true-class rank counting, label lookup,
rank/type adapters, quiet IEEE composition, tests, example and reference harness
are original MIT contributions. No dependency or public extension was added.

## Additional pairwise measures and kernels (BSD)

`src/sklearn_pairwise_measures.f90` follows sklearn 1.6.1
`metrics/pairwise.py` cosine, missing-aware and paired distances, Laplacian and
chi-squared kernels, plus `metrics/_pairwise_fast.pyx` chi-squared accumulation
and `metrics/_dist_metrics.pyx.tp` haversine formulas. Dense and CSR normalization
conventions follow sklearn preprocessing's normalize and sparse row-normalization
paths. Terms remain in `LICENSES/scikit-learn-COPYING`. Native interfaces,
canonical CSR adapters, callback adaptation, quiet IEEE composition, tests,
example and reference harness are original MIT contributions. No dependency or
public extension algorithm was added.

## Probability log loss and D2 scoring (BSD)

`src/sklearn_probability_metrics.f90` follows sklearn 1.6.1
`metrics/_classification.py` log_loss and d2_log_loss_score, with class
binarization conventions from `preprocessing/_label.py` and weighted reduction
dispatch from `utils/_array_api.py`. Terms remain in
`LICENSES/scikit-learn-COPYING`. Private pairwise sums follow NumPy 2.2.6
reductions, with terms retained in `LICENSES/numpy-COPYING`. Native adapters,
quiet IEEE arithmetic, tests, example and reference harness are original MIT
contributions. No dependency or public extension algorithm was added.

## Array bootstrap and shuffle utilities (BSD)

Public `resample` and `shuffle` in `src/sklearn_resampling.f90` follow sklearn
1.6.1 `utils/_indexing.py`, reusing the existing native adaptation of
`utils/extmath.py` _approximate_mode and legacy NumPy random-state behavior.
Terms remain in `LICENSES/scikit-learn-COPYING` and the existing retained
NumPy licenses. Stable label grouping, native joint-label text formatting,
typed row-copy adapters, CSR storage copies, tests, example and reference
harness are original MIT contributions. The existing splitter algorithms are
unchanged. No dependency or public extension algorithm was added.

## Weighted classification and multilabel summaries (BSD)

`src/sklearn_classification_metrics.f90` adapts sklearn 1.6.1
`metrics/_classification.py` precision_score, recall_score, f1_score,
fbeta_score, jaccard_score, precision_recall_fscore_support and
multilabel_confusion_matrix, plus `utils/extmath.py` _nanaverage conventions.
Terms remain in `LICENSES/scikit-learn-COPYING`. Private pairwise summation
follows the existing NumPy 2.2.6 reduction contract, with retained terms in
`LICENSES/numpy-COPYING`. Native sparse intersections, label lookup, typed
adapters, quiet IEEE composition, tests, example and reference harness are
original MIT contributions. No dependency or public extension algorithm was
added.

## Bicluster consensus metric (BSD)

`src/sklearn_bicluster_metrics.f90` follows sklearn 1.6.1
`metrics/cluster/_bicluster.py` consensus_score and Jaccard conventions.
The scikit-learn BSD terms remain in `LICENSES/scikit-learn-COPYING`.
The rectangular Hungarian shortest-augmenting-path implementation, Fortran
indicator and callback adapters, tests, example and reference harness are
original MIT contributions. No SciPy assignment implementation was copied,
and no dependency or public extension algorithm was added.

## Class and sample weight utilities (BSD)

`src/sklearn_class_weight.f90` follows sklearn 1.6.1
`utils/class_weight.py` compute_class_weight and compute_sample_weight,
including balanced frequencies, dictionary defaults, subsample expansion and
multioutput products. The scikit-learn BSD terms remain in
`LICENSES/scikit-learn-COPYING`. Native map storage, merge-sort label lookup,
CSR column workspaces, quiet IEEE products, tests, example and reference
harness are original MIT contributions. No dependency or extension algorithm
was added.

## Public k-means++ initialization (BSD)

`src/sklearn_kmeans_seeding.f90` follows sklearn 1.6.1
`cluster/_kmeans.py` kmeans_plusplus and _kmeans_plusplus, with Euclidean
distance composition from `metrics/pairwise.py`. The sklearn BSD terms remain
in `LICENSES/scikit-learn-COPYING`. Private pairwise summation and batched
binary-search bounds follow NumPy 2.2.6 reduction and
[`numpy/_core/src/npysort/binsearch.cpp`](https://github.com/numpy/numpy/blob/v2.2.6/numpy/_core/src/npysort/binsearch.cpp)
conventions; NumPy terms remain in `LICENSES/numpy-COPYING`.
Native CSR row workspaces, quiet IEEE composition, Fortran interfaces, tests,
example and exact-distance replay certificates are original MIT contributions.
The prior private estimator seeding helpers are unchanged. No dependency or
public extension algorithm was added.

## Regression-tree Friedman MSE and Poisson criteria (BSD)

`src/sklearn_tree.f90` follows scikit-learn 1.6.1 `tree/_criterion.pyx`,
`tree/_splitter.pyx` and `tree/_utils.pyx` for weighted criterion updates,
Friedman improvement and Poisson deviance/proxy conventions. Terms remain in
`LICENSES/scikit-learn-COPYING`. The Fortran adapters, quiet arithmetic, tests,
example and reference harness are original MIT contributions. No dependency
or public extension algorithm was added.

## Weighted regression forests (BSD)

`src/sklearn_ensemble.f90` adapts scikit-learn 1.6.1 `ensemble/_forest.py`
and `ensemble/_base.py` component seed generation, weighted bootstrap fitting
and nontrivial-tree importance aggregation. sklearn terms remain in
`LICENSES/scikit-learn-COPYING`. Existing `sklearn_legacy_rng` supplies
NumPy RandomState-compatible draws, with retained NumPy BSD terms. Fortran
interfaces, quiet reductions, tests, example and reference harness are original
MIT contributions. No dependency or public extension algorithm was added.

## Absolute-error tree criterion and median streams (BSD)

`src/sklearn_tree_median.f90` translates scikit-learn 1.6.1
`tree/_utils.pyx` WeightedPQueue/WeightedMedianCalculator conventions,
and `src/sklearn_tree.f90` follows `tree/_criterion.pyx` MAE initialization,
reset, forward/reverse updates and absolute-deviation impurity. Terms remain
in `LICENSES/scikit-learn-COPYING`. Native bounds guards, quiet arithmetic,
Fortran integration, tests, example and the reference/safety harness are
original MIT contributions. No dependency or public extension was added.

## Weighted classification forests (BSD)

`src/sklearn_ensemble.f90` follows scikit-learn 1.6.1 `ensemble/_forest.py`
and `ensemble/_base.py` class encoding, component seeds, weighted bootstrap
fitting, balanced class presets, probability aggregation and impurity
importance. Existing `sklearn_class_weight` implements the corresponding
`utils/class_weight.py` dictionary and balanced-subsample contracts. Terms
remain in `LICENSES/scikit-learn-COPYING`, with existing NumPy RNG attribution.
Fortran adapters, quiet composition, tests, example and reference harness are
original MIT contributions. No dependency or public extension was added.

## Minimal cost-complexity pruning (BSD)

`src/sklearn_tree_pruning.f90` follows scikit-learn 1.6.1 `tree/_tree.pyx`
_cost_complexity_prune, _AlphaPruner and _PathFinder. Tree integration follows
`tree/_classes.py` cloned path fitting and preorder pruned-tree rebuilding.
Terms remain in `LICENSES/scikit-learn-COPYING`. Native bounds/undefined-state
guards, quiet arithmetic, storage adapters, tests, example and reference
harness are original MIT contributions. No dependency or extension was added.

## Tree decision indicators and weighted leaf constraints (BSD)

`src/sklearn_tree.f90` follows scikit-learn 1.6.1 `tree/_tree.pyx`
_decision_path_dense and `tree/_classes.py` minimum weighted leaf contracts.
`src/sklearn_ensemble.f90` follows `ensemble/_forest.py` decision_path column
concatenation/offset conventions. sklearn terms remain in
`LICENSES/scikit-learn-COPYING`. The private pairwise weight reduction follows
the existing NumPy 2.2.6 contract with retained `LICENSES/numpy-COPYING`.
Native CSR composition, bounds guards, adapters, tests, example and reference
harness are original MIT contributions. No dependency or extension was added.

## Best-first tree growth (BSD)

`src/sklearn_tree.f90` follows scikit-learn 1.6.1 `tree/_tree.pyx`
BestFirstTreeBuilder, FrontierRecord and split-priority heap conventions,
with existing attributed splitters and criteria. Forest forwarding follows
`ensemble/_forest.py`; parameter semantics follow `tree/_classes.py`.
Terms remain in `LICENSES/scikit-learn-COPYING`. Native storage integration,
quiet comparisons, adapters, tests, example and reference harness are original
MIT contributions. No dependency or public extension was added.

## Seeded Gaussian and sparse random projections (BSD)

`src/sklearn_random_projection.f90` follows sklearn 1.6.1
`random_projection.py` component generation and `utils/_random.pyx`
automatic tracking/permutation/reservoir position sampling. Existing NumPy
2.2.6 MT19937, Gaussian and interval draws are reused. The unchanged binomial
inversion/BTPE kernels previously inside sklearn_bicluster_datasets now live
in `src/sklearn_random_binomial.f90`, following NumPy distributions.c and
legacy-distributions.c. Existing sklearn and NumPy notices remain under
LICENSES/. Native interfaces, dense storage, cache management, tests and
validation harnesses are MIT contributions. No dependency or public extension
was added.

## CSR random projection interfaces (BSD reference; MIT integration)

The optional CSR component representation follows the same sklearn 1.6.1
`random_projection.py` sampling and transform contracts. Raw component row
order is retained for direct validation; one-based CSR layout, transpose
construction, storage selection and integration are native MIT contributions.
`store_sparse_components` is explicitly a native storage adapter, not a new
algorithm or a sklearn constructor option. Existing sklearn BSD notices apply.

`src/sklearn_random_projection.f90` follows sklearn 1.6.1
`random_projection.py` sparse input validation, shared component generation,
projection and inverse contracts. Existing attributed scalar-seeded NumPy
kernels and native SVD remain. The existing native CSR multiply and new
canonical two-pass CSR output builder are original MIT integration; no SciPy
implementation code was copied. Existing sklearn/NumPy notices remain under
LICENSES/. Method names distinguish statically typed dense and CSR outputs.
No dependency or public extension algorithm was introduced.

## Source-seeded dense and CSR RBF features (BSD)

`src/sklearn_kernel_approximation.f90` follows sklearn 1.6.1
`kernel_approximation.py` RBFSampler generation, gamma scaling, sparse dot
and Fourier normalization. Existing attributed NumPy 2.2.6 scalar-seeded
MT19937/normal/uniform kernels are reused; pairwise dense reductions follow
the same NumPy reduction contract already used by native trees. Sparse mean,
duplicate product accumulation and row reduction conventions follow SciPy
1.15.3 sparse/_base.py and sparse/_compressed.py; no SciPy implementation
code was copied. Existing BSD notices remain under LICENSES/. Native quiet
arithmetic, CSR integration, tests, example and reference harnesses are MIT
contributions. No dependency or public extension algorithm was added.

## Source-seeded skewed chi-square features (BSD)

`src/sklearn_kernel_approximation.f90` follows sklearn 1.6.1
`kernel_approximation.py` SkewedChi2Sampler uniform ordering, inverse-sech CDF,
phase draws, rounded shifted logarithm, domain and live normalization contracts.
Existing attributed NumPy 2.2.6 MT19937/uniform kernels are reused. Native quiet
IEEE adapters, the shared dense Fourier dot helper, tests and harnesses are MIT
integration. The old chi-square harness now compares actual scalar-seeded
source fits rather than injected random draws. Existing BSD notices remain
under LICENSES/. No dependency or public extension algorithm was added.

## Nystroem kernels, landmark sampling and full SVD (BSD / MIT)

`src/sklearn_kernel_approximation.f90` follows sklearn 1.6.1
`kernel_approximation.py` Nystroem, metrics/pairwise.py kernel dispatch,
precomputed shapes, callback traversal, live parameters and SVD normalization.
Existing NumPy-compatible integer/permutation draws are reused; sklearn/NumPy
BSD notices remain under LICENSES/.

`src/sklearn_nystroem_svd.f90` adapts the real square path of
[SciFort](https://github.com/Beliavsky/scifort) src/linalg_svd.f90, copyright
(c) 2026 SciFort contributors, MIT. Its complete license is retained in
LICENSES/scifort-linalg-LICENSE.md and the copyright remains in the source.
The original local source SHA256 is
`e6eb666e096b10b1f88ee728457873aa0814e70e45f32a44f670076376a9c766`.
Changes specialize complex rotations to real arithmetic, integrate native
kinds/status/quiet scaling, preserve small nonzero singular values and complete
collapsed null directions before the source's absolute singular-value floor.
No external LAPACK/BLAS or new fpm dependency was added. Callback/storage
adapters, tests, example and reference harness are original MIT integration.

## Dense and CSR additive chi-square feature maps (BSD)

`src/sklearn_kernel_approximation.f90` follows sklearn 1.6.1
`kernel_approximation.py` AdditiveChi2Sampler dense/sparse evaluation,
intermediate operation order, stateless/fitted width rules and harmonic block
layout. CSR concatenation follows the public SciPy hstack storage contract;
no SciPy implementation code was copied. Existing sklearn BSD notices remain
under LICENSES/. Native typed overloads, one-based CSR assembly, quiet IEEE
composition and index guards, tests, example and reference harness are MIT
integration. No dependency or public extension algorithm was added.

## Nystroem CSR dispatch and normalization (BSD)

The CSR overloads in src/sklearn_kernel_approximation.f90 follow scikit-learn
1.6.1 kernel_approximation.py Nystroem, metrics/pairwise.py sparse/mixed kernel
dispatch and preprocessing/_data.py normalization, including raw-entry CSR
norms and Laplacian canonicalization. SciPy sparse storage behavior was used
as a reference; no SciPy source was copied. Existing sklearn/NumPy BSD notices
and the SciFort SVD MIT notice remain under LICENSES/. Native CSR selection,
row callback adapters, tests and reference harness are MIT integration.
No dependency or public extension algorithm was added.

## PolynomialCountSketch CSR maps and prime FFT butterflies (BSD / MIT)

src/sklearn_polynomial_count_sketch.f90 follows sklearn 1.6.1
kernel_approximation.py PolynomialCountSketch sparse CSC column traversal,
hash initialization and live controls. The native CSR adapter groups rows
without a full input/count-tensor dense copy. Fused complex products follow
NumPy 2.2.6 numpy/_core/src/umath/loops_arithm_fp.dispatch.c.src simd_cmul_f64;
existing NumPy/sklearn BSD notices remain under LICENSES/.

The small-prime paired butterflies in src/sklearn_count_sketch_fft.f90 adapt
pocketfft cfftp pass3/pass5/pass7/pass11/passg single-factor formulas to real
and imaginary Fortran arrays. Source revision:
[scipy/pocketfft 9367142748fcc9696a1c9e5a99b76ed9897c9daa](https://github.com/scipy/pocketfft/blob/9367142748fcc9696a1c9e5a99b76ed9897c9daa/pocketfft_hdronly.h),
as pinned by SciPy v1.15.3. Original header SHA256:
50f4ddbe60432325f560c706b6f1c49f9e0949fc7f20ae6499f2299e37d9790c.
Copyright (C) 2010-2022 Max-Planck-Society; (C) 2019-2020 Peter Bell.
The complete upstream notice is LICENSES/pocketfft-BSD-3-Clause.txt; source
copyright and combined MIT AND BSD-3-Clause identifier are retained. Existing
SciFort FFT MIT attribution remains. Changes specialize small-prime single
stages, explicit component arithmetic, scalar inverse scaling and exact
unity/quarter rotations. No C++ code or external FFT dependency is linked.
Native CSR methods, capacity guards, exception-environment integration,
example and reference harness are MIT integration. No extension algorithm
was added.

## MaxAbsScaler streaming and sparse scaling (BSD / MIT)

src/sklearn_maxabs_scaling.f90 follows installed sklearn 1.6.1
preprocessing/_data.py MaxAbsScaler/maxabs_scale, _handle_zeros_in_scale and
utils/sparsefuncs.py column-scaling/min-max contracts. SciPy 1.15.3 sparse
_data.py nanmin/nanmax canonicalization and implicit-zero behavior inform the
native sparse reductions. No SciPy implementation code was copied. Existing
sklearn BSD notices remain under LICENSES/. Native overloads, one-based CSR
adapters, int64 metadata/guards, quiet arithmetic composition, example, tests
and validation harness are MIT integration. The previous MaxAbsScaler code
was moved from preprocessing into a focused module and remains re-exported.
No runtime dependency or public extension algorithm was added.

## MinMaxScaler streaming and free range scaling (BSD / MIT)

src/sklearn_minmax_scaling.f90 follows installed sklearn 1.6.1
preprocessing/_data.py MinMaxScaler/minmax_scale, zero-range handling, NaN batch
extrema and incremental updates, cached affine parameters, live clipping and
inverse broadcasting. Existing sklearn BSD notices remain under LICENSES/.
Native overloads, int64 metadata/guard, quiet arithmetic integration, example,
tests and reference harness are MIT integration. The old MinMaxScaler type and
methods were extracted from preprocessing and remain re-exported. No dependency
or public extension algorithm was added.

## RobustScaler quantiles and sparse scaling (BSD / MIT)

src/sklearn_robust_scaling.f90 follows sklearn 1.6.1 preprocessing/_data.py
RobustScaler/robust_scale: optional statistics, NaN quantiles, unit variance,
raw sparse-column padding and live mapping controls. Interpolation follows
NumPy 2.2.6 lib/_function_base_impl.py _lerp; median dispatch follows
lib/_nanfunctions_impl.py and ma/extras.py. Existing sklearn/NumPy BSD notices
remain under LICENSES/. Native compact zero-multiplicity quantiles, log-tail
normal inversion, typed adapters, quiet arithmetic composition, example, tests
and reference harness are MIT integration. Source was extracted from the
preprocessing module and remains re-exported. Frozen fitted-state and width
adapters were updated for absent robust statistics. No dependency or public
extension algorithm was added.

## StandardScaler weighted incremental and sparse statistics (BSD / MIT)

src/sklearn_standard_scaling.f90 follows installed scikit-learn 1.6.1
preprocessing/_data.py StandardScaler, utils/extmath.py incremental mean and
variance, and utils/sparsefuncs_fast.pyx raw CSR statistics. NumPy pairwise
summation order is adapted for unweighted contiguous columns. Retained
scikit-learn and NumPy BSD notices remain under LICENSES/. Native typed
adapters, metadata representation, quiet arithmetic integration, tests,
reference harness and example are MIT integration. The extracted type remains
re-exported from preprocessing. No dependency or extension algorithm was added.

## Free preprocessing.scale (BSD / MIT)

The scale overloads in src/sklearn_standard_scaling.f90 follow installed
scikit-learn 1.6.1 preprocessing/_data.py scale, including both dense centering
corrections and sparse variance thresholding. Dense nanmean/nanstd behavior
follows NumPy 2.2.6 lib/_nanfunctions_impl.py; sparse statistics follow sklearn
utils/sparsefuncs_fast.pyx. Existing sklearn and NumPy BSD notices remain under
LICENSES/. Original native typed interfaces, correction flags, CSR storage
adapter, quiet arithmetic integration, tests, reference driver and example are
MIT integration. No third-party dependency or extension algorithm was added.

## Seeded QuantileTransformer and free quantile transforms (BSD / MIT)

src/sklearn_quantile_transform.f90 follows installed sklearn 1.6.1
preprocessing/_data.py QuantileTransformer/quantile_transform and
utils/_indexing.py resample; seeded permutations use the existing NumPy-compatible
legacy RNG. Percentile interpolation/reference rounding follows NumPy 2.2.6
lib/_function_base_impl.py. Interpolation search guesses and nonfinite fallbacks
follow NumPy 2.2.6 numpy/_core/src/multiarray/compiled_base.c arr_interp and
binary_search_with_guess:
https://github.com/numpy/numpy/blob/v2.2.6/numpy/_core/src/multiarray/compiled_base.c
Existing sklearn/NumPy BSD notices remain under LICENSES/. Native compact zero
multiplicity buffers, typed CSR/free interfaces, quiet arithmetic integration,
caller/RNG-preserving adapters, examples and test harnesses are MIT integration.
No dependency or public extension algorithm was added.

## SimpleImputer numeric dense/CSR extension (BSD / MIT)

src/sklearn_simple_impute.f90 follows installed sklearn 1.6.1 impute/_base.py
SimpleImputer and indicator handling, utils/sparsefuncs.py _get_median and numeric
mode/zero-count contracts. Dense masked arithmetic/median behavior follows
NumPy 2.2.6 ma/core.py and ma/extras.py, including masked-division domains and
odd matrix-median overflow. Existing sklearn/NumPy/SciPy BSD notices remain under
LICENSES/. Original native typed callbacks, owned CSR slot adapters, compact
zero statistics, metadata/feature names, quiet arithmetic integration and graph
adapters, tests and examples are MIT integration. No dependency or public
extension algorithm was added.


## PowerTransformer, free power_transform and scalar boundaries (BSD / MIT)

src/sklearn_power_transform.f90 follows installed sklearn 1.6.1
preprocessing/_data.py PowerTransformer/power_transform, SciPy 1.15.3
stats/_morestats.py likelihood/log-variance and optimize/_optimize.py
bracket/Brent routines, and NumPy 2.2.6 pairwise reduction behavior.
Box-Cox scalar kernels follow SciPy 1.15.3 special/_boxcox.pxd:
https://github.com/scipy/scipy/blob/v1.15.3/scipy/special/_boxcox.pxd
Existing sklearn, SciPy and NumPy BSD notices remain under LICENSES/.
Native owned interfaces, C math/IEEE policy preservation, scaler adapters,
maximum-transform bisection, reference harness and tests are MIT integration.
No dependency or extension algorithm was added.


## Weighted spline maps, names and CSR output (BSD / MIT)

src/sklearn_spline.f90 follows sklearn 1.6.1 preprocessing/_polynomial.py
SplineTransformer and utils/stats.py weighted percentiles. Compact local basis,
derivative and carried-interval evaluation follow SciPy 1.15.3
interpolate/src/__fitpack.cc _deBoor_D/_find_interval:
https://github.com/scipy/scipy/blob/v1.15.3/scipy/interpolate/src/__fitpack.cc
CSR slot/edit semantics follow the installed SciPy 1.15.3 BSpline.design_matrix
and sparse LIL/CSR operations. Existing sklearn/SciPy/NumPy BSD notices remain
under LICENSES/. Native owned CSR adapters, feature_string names, quiet arithmetic,
interfaces, reference harness, tests and example are MIT integration. No new
runtime dependency or public extension algorithm was added. Native weighted
percentile ties use stable ordering; signed-weight differences from NumPy's
CPU-specific unstable argsort are documented and retained as diagnostics.


## KBinsDiscretizer sampling, cached encoders and inverse maps (BSD / MIT)

src/sklearn_discretization.f90 follows sklearn 1.6.1
preprocessing/_discretization.py, preprocessing/_encoders.py OneHotEncoder
inverse semantics, utils/_indexing.py resample, utils/stats.py weighted
percentiles, and cluster/_k_means_common.pyx empty-cluster relocation/ordered
center averaging:
https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/cluster/_k_means_common.pyx
Existing sklearn/NumPy/SciPy BSD notices remain under LICENSES/. Native owned
CSR maps and raw inverse adapters, typed names/RNG interfaces, quiet arithmetic,
metadata, tests, reference harness and example are MIT integration.

## Portable NumPy index-ordering backend (Intel BSD / Microsoft Apache-LLVM)

src/sklearn_numpy_ordering.f90 is a scalar Fortran translation of the real64
AVX512 index sorting/selection paths in Intel x86-simd-sort revision
9a1b616d5cd4eaf49f7664fb86ccc1d18bad2b8d, the NumPy 2.2.6 submodule revision:
https://github.com/intel/x86-simd-sort/tree/9a1b616d5cd4eaf49f7664fb86ccc1d18bad2b8d
Adapted files are xss-network-keyvaluesort.hpp, xss-common-argsort.h and
avx512-64bit-common.h. Copyright (c) 2022 Intel. BSD-3-Clause terms are retained
in LICENSES/x86-simd-sort-BSD. Vector operations are replaced by scalar real64
and integer buffers; no SIMD instructions or external C++ runtime are required.

The depth-limit fallback's partition, median and sorting order is translated
from Microsoft STL algorithm, revision 8eca13a3bfd44300c848bb93153cded88168aea4
(vs-2019-16.10), matching the tested NumPy MSVC backend:
https://github.com/microsoft/STL/blob/8eca13a3bfd44300c848bb93153cded88168aea4/stl/inc/algorithm
Copyright (c) Microsoft Corporation. Its Apache-2.0 WITH LLVM-exception license
and NOTICE are retained in LICENSES/Microsoft-STL-Apache-LLVM.txt and
LICENSES/Microsoft-STL-NOTICE.txt. The translated block has an explicit notice
in the Fortran source. Original native integration remains MIT; upstream terms
continue to apply to their respective portions. The backend is internal to
source algorithm implementations and is not a public extension algorithm.
## Numeric OneHotEncoder category maps and typed inverse results (BSD / MIT)

src/sklearn_one_hot_encoding.f90 follows scikit-learn 1.6.1
preprocessing/_encoders.py OneHotEncoder and utils/_encode.py category lookup,
frequency grouping, stable count ties, dropping, unknown handling, feature
names and inverse object/zero-sum semantics. Reference sources:
https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/preprocessing/_encoders.py
and https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/utils/_encode.py
The existing scikit-learn BSD license remains under LICENSES/. Category ordering
uses the already attributed internal NumPy ordering backend. Native owned CSR
adapters, numeric/None/infrequent result masks, callback interfaces, float-name
formatting, integration, tests, validation harness and example are original MIT
contributions. No new dependency or public extension algorithm was introduced.

## Free label_binarize (BSD / MIT)

src/sklearn_label_binarize.f90 follows scikit-learn 1.6.1
preprocessing/_label.py label_binarize, including binary width, class-order
search/slicing, repeated classes, indicator values and positive-zero codes:
https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/preprocessing/_label.py
The existing sklearn BSD notice remains under LICENSES/. CSR column traversal
matches the installed SciPy 1.15.3 CSR column-slicing behavior. Class sorting
uses the existing attributed internal NumPy ordering backend. Native integer
interfaces, owned real64 CSR adapters, tests, reference harness and example
are MIT integration. No dependency or public extension algorithm was added.

The CSR-target overloads additionally follow sklearn utils/multiclass.py
is_multilabel/type_of_target sparse recognition and the source sparse-length
and flattening boundaries. Dense conversion follows the installed SciPy
1.15.3 CSR duplicate-coalescing order and NumPy 2.2.6 int64 casting/substitution
semantics. Native compact row buffers, controlled int64 casts and real64 CSR
storage adapters are MIT integration. Existing sklearn, SciPy and NumPy BSD
notices and numerical-backend attribution continue to apply. The real64 CSR
arithmetic boundary is documented in the API and validation report.
## Sparse MultiLabelBinarizer and integer-set order (BSD / PSF / MIT)

src/sklearn_label_binarization.f90 follows sklearn 1.6.1
preprocessing/_label.py MultiLabelBinarizer transform, fit_transform encounter
mapping/reindexing and sparse inverse semantics, including stored zeros and
duplicate indices. Existing sklearn BSD notices remain under LICENSES/.
Native ragged integer interfaces, owned CSR arrays, sorted lookup, fast class
discovery, tests, validation harness and example are MIT integration.

src/sklearn_integer_sets.f90 adapts the nonnegative integer-index subset of
CPython 3.13.3 Objects/setobject.c, written/maintained by Raymond D. Hettinger,
derived from dictobject.c:
https://github.com/python/cpython/blob/v3.13.3/Objects/setobject.c
Copyright (c) 2001-2024 Python Software Foundation; All Rights Reserved.
The complete upstream LICENSE is retained in LICENSES/Python-3.13.3-LICENSE
(SHA256 78b12c3a81360b357002334f0e70ea0e92eebf7a9b358805c03c48484945f3bb).
Pinned setobject.c SHA256:
c40b455b021fa3828bddd86f237167cb82066a55c718a58257c221ed59e67fe3.
Changes: scalar Fortran integer arrays, identity hashes for nonnegative native
column indices, checked capacities, owned output; Python objects, callbacks,
reference counts and deletion/dummy handling are omitted. Linear probes,
perturbation, insertion-triggered resizing and table iteration retain source
order. The modification summary also appears in the source header. No Python
runtime or new public extension algorithm is introduced. Root LICENSE and the
original integration remain MIT; PSF terms apply to the translated helper.
## Accuracy / zero-one subset metrics (BSD / MIT)

src/sklearn_subset_metrics.f90 follows sklearn 1.6.1
metrics/_classification.py accuracy_score/zero_one_loss and utils/_array_api.py
_average. Numeric target recognition follows utils/multiclass.py. CSR matching
adapts SciPy 1.15.3 scipy/sparse/sparsetools/csr.h canonical merge and general
row accumulation, with direct equality checks on finite integral values:
https://github.com/scipy/scipy/blob/v1.15.3/scipy/sparse/sparsetools/csr.h
Pinned csr.h SHA256:
2064bcb579658d0a94ce04e8f4955f307f985a63ec15db293f2cd6018a2b0e7a.
Existing sklearn, SciPy and NumPy BSD notices remain under LICENSES/.

The masked boolean-dot reduction reconstructs the serial contiguous and
nonunit-stride accumulation order in OpenBLAS 0.3.29 kernel/x86_64/ddot.c and
ddot_microk_skylakex-2.c:
https://github.com/OpenMathLib/OpenBLAS/tree/v0.3.29/kernel/x86_64
Copyright (c) 2014, The OpenBLAS Project. All rights reserved.
The full upstream BSD-3-Clause license is retained in LICENSES/OpenBLAS-LICENSE
(SHA256 190b5a9c8d9723fe958ad33916bd7346d96fab3c5ea90832bb02d854f620fcff).
Pinned source hashes:
- ddot.c: b51f4e012e2793bcb983f9599462ebc4c663d6210d12a44c6fa6f9dcc1e7c243
- ddot_microk_skylakex-2.c: c1b487deedcaf34e47c265c3bb941e7f5fe105e5fa707e1e0aac22981efc57ba

Changes: scalar owned Fortran buffers replace SIMD lanes; input products are
masked by 0/1 scores, making finite multiplication exact; quiet IEEE arithmetic
retains source exceptional results. NumPy's singleton dot shortcut and default
buffered pairwise sums are preserved. No external BLAS, Python or SIMD runtime
is required. Typed rank adapters, owned targets, diagnostics, tests, reference
harness and example are MIT integration. Root LICENSE remains MIT; upstream
terms apply to their respective translated portions.

## Binary class likelihood ratios (BSD / MIT)

src/sklearn_likelihood_ratios.f90 translates class_likelihood_ratios from
sklearn 1.6.1 metrics/_classification.py and follows its confusion_matrix
label selection, sequential weighted COO accumulation and nan_to_num behavior.
Source: https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_classification.py
Authors: the scikit-learn developers. Existing BSD-3-Clause copyright/license
terms are retained in LICENSES/scikit-learn-COPYING and LICENSES/scipy-COPYING.
The installed reference file SHA256 is
569fff857c6a27025ad6f4fb61a6ebc30cca07b35c786c8ce026af1fc0b7f7dd.
Changes: scalar Fortran numeric adapters, at-most-two-class discovery, explicit
rank overloads, owned label buffers and quiet IEEE composition. Python warning
emission is omitted. Native API integration, tests, reference harness and example
are MIT. Root LICENSE and the fpm MIT declaration are unchanged; no additional
dependency or public extension algorithm is introduced.

## Weighted categorical classification scores (BSD / MIT)

src/sklearn_categorical_scores.f90 translates sklearn 1.6.1
metrics/_classification.py balanced_accuracy_score, matthews_corrcoef and
cohen_kappa_score, including confusion_matrix selection and nan_to_num rules.
Authors: the scikit-learn developers. Existing sklearn/SciPy BSD licenses remain
under LICENSES/. The installed reference SHA256 is
569fff857c6a27025ad6f4fb61a6ebc30cca07b35c786c8ce026af1fc0b7f7dd.
Source: https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_classification.py

Pairwise/buffered sums follow NumPy 2.2.6. Scalar Matthews dot products adapt
OpenBLAS 0.3.29 kernel/x86_64/ddot.c and ddot_microk_skylakex-2.c, including
fused multiply-add accumulation. Copyright (c) 2014, The OpenBLAS Project.
All rights reserved. The full LICENSES/OpenBLAS-LICENSE and pinned source/license
hashes in the accuracy/zero-one notice above also apply to this adaptation.
No external BLAS, SIMD or Python runtime is required.

Changes: transposed owned Fortran confusion storage, stable merge-sorted numeric
class lookup, explicit typed rank overloads, scalar reduction lanes and complete
IEEE status/mask save/restore. Native API integration, diagnostics, tests,
reference harness and example are MIT. Root LICENSE and fpm's MIT declaration
are unchanged; no dependency or public extension algorithm is added.

## Weighted and normalized confusion matrices (BSD / MIT)

src/sklearn_confusion_matrix.f90 and the internal confusion_values bridge in
src/sklearn_categorical_scores.f90 translate sklearn 1.6.1 confusion_matrix,
metrics/_classification.py, by the scikit-learn developers (BSD-3-Clause).
Source: https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_classification.py
The installed reference SHA256 is
569fff857c6a27025ad6f4fb61a6ebc30cca07b35c786c8ce026af1fc0b7f7dd.
Existing LICENSES/scikit-learn-COPYING, scipy-COPYING and numpy-COPYING retain
the relevant BSD terms. Buffered/pairwise reductions follow NumPy 2.2.6;
weighted cells follow SciPy COO input-order accumulation.

Changes: typed Fortran rank/result overloads, default-integer legacy counts,
real64 weighted/normalized matrices, owned transposed storage, stable numeric
class maps and IEEE status/mask preservation. A private raw-count flag preserves
the existing categorical-score path while permitting normalization before
nan_to_num. Python warning emission is omitted. The internal bridge is not
exported by the sklearn facade. Native adapters, diagnostics, tests, reference
harness and example are MIT integration. Root LICENSE and fpm's MIT declaration
remain unchanged. No dependency or public extension algorithm is introduced.

## Weighted dense and sparse Hamming loss (BSD / MIT)

The hamming_loss additions to src/sklearn_subset_metrics.f90 translate sklearn
1.6.1 metrics/_classification.py hamming_loss and utils/sparsefuncs.py
count_nonzero, by the scikit-learn developers (BSD-3-Clause).
Source: https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_classification.py
Source: https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/utils/sparsefuncs.py
Existing sklearn/SciPy/NumPy BSD licenses remain under LICENSES/. The installed
classification reference SHA256 is
569fff857c6a27025ad6f4fb61a6ebc30cca07b35c786c8ce026af1fc0b7f7dd.
Sparse difference counting follows the independently coalesced SciPy 1.15.3
CSR semantics attributed in the accuracy/zero-one notice above.

Weighted multilabel reductions adapt the same OpenBLAS 0.3.29 ddot.c and
ddot_microk_skylakex-2.c sources already pinned above. Copyright (c) 2014,
The OpenBLAS Project. All rights reserved. The full BSD-3-Clause license is
retained in LICENSES/OpenBLAS-LICENSE. Changes: scalar IEEE fused multiply-add
lanes, contiguous and positive nonunit-stride paths, quiet exceptional results,
int64 shape products and preservation of the caller's IEEE status/masks.
Typed adapters, owned buffers, merge/accumulation counting, diagnostics,
reference harness and example are MIT integration. Existing accuracy/zero-one
function bodies are unchanged. No dependency or public extension algorithm is
added, and the root MIT license/fpm declaration are unchanged.


## Weighted multioutput R2 and explained variance (BSD / MIT)

src/sklearn_variance_scores.f90 translates r2_score, explained_variance_score
and their score assembly from scikit-learn 1.6.1 metrics/_regression.py, by
the scikit-learn developers (BSD-3-Clause).
Source: https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_regression.py
Installed reference SHA256:
60453695ff142bd8242274f894ad141fbc025814996f51b4507660bf6688dfd1.
NumPy 2.2.6 buffered pairwise sums adapt the previously attributed BSD reduction
algorithm; LICENSES/scikit-learn-COPYING and LICENSES/numpy-COPYING retain the
full licenses. Changes include explicit typed rank adapters, owned raw-result
helpers, C-order matrix reduction loops and IEEE state preservation.
Original integration, diagnostics, tests, reference harness and example are
MIT. No dependency or public extension algorithm is added. Root LICENSE and
fpm's MIT declaration remain unchanged.


## Weighted multioutput regression errors (BSD / MIT)

src/sklearn_error_metrics.f90 translates mean_squared_error,
root_mean_squared_error, mean_absolute_error and mean_absolute_percentage_error
from scikit-learn 1.6.1 metrics/_regression.py, by the scikit-learn developers
(BSD-3-Clause). Source:
https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_regression.py
Installed reference SHA256:
60453695ff142bd8242274f894ad141fbc025814996f51b4507660bf6688dfd1.
NumPy 2.2.6 reductions reuse the buffered pairwise algorithm already attributed
above. Full BSD licenses remain in LICENSES/scikit-learn-COPYING and
LICENSES/numpy-COPYING. Changes include explicit typed rank adapters, C-order
matrix reductions, owned raw-output helpers and IEEE status/mask preservation.
Original integration, diagnostics, tests, batched reference driver/harness and
example are MIT. Root LICENSE and fpm's MIT declaration remain unchanged.
No dependency or public extension algorithm is added.


## Weighted median absolute error and column max error (BSD / MIT)

src/sklearn_order_errors.f90 translates scikit-learn 1.6.1
metrics/_regression.py median_absolute_error/max_error and utils/stats.py
_weighted_percentile/stable cumulative-search behavior, by the scikit-learn
developers (BSD-3-Clause). Sources:
https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_regression.py
https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/utils/stats.py
The installed regression source SHA256 is
60453695ff142bd8242274f894ad141fbc025814996f51b4507660bf6688dfd1.
The existing sklearn_numpy_ordering helper adapts Intel x86-simd-sort revision
9a1b616d5cd4eaf49f7664fb86ccc1d18bad2b8d, as bundled in NumPy 2.2.6.
Copyright (C) 2022 Intel Corporation, BSD-3-Clause; the full notice is retained
in LICENSES/x86-simd-sort-BSD and its source header. That helper is unchanged.
Buffered output reductions reuse the previously attributed NumPy algorithm.
Full sklearn/NumPy BSD licenses remain in LICENSES/. Typed adapters, owned raw
results, IEEE preservation, diagnostics, reference harness and example are MIT
integration. Root LICENSE/fpm MIT declarations are unchanged. No dependency,
new core estimator type or public extension algorithm is introduced.


## Weighted logarithmic and direct deviance errors (BSD / MIT)

src/sklearn_distribution_errors.f90 translates scikit-learn 1.6.1
metrics/_regression.py mean_squared_log_error, root_mean_squared_log_error,
mean_poisson_deviance, mean_gamma_deviance and their p=1/p=2 Tweedie kernels,
by the scikit-learn developers (BSD-3-Clause). Source:
https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_regression.py
Installed reference SHA256:
60453695ff142bd8242274f894ad141fbc025814996f51b4507660bf6688dfd1.
The NumPy 2.2.6 buffered reduction algorithm reuses the adaptation attributed
above; full sklearn/NumPy BSD licenses remain under LICENSES/. Changes include
explicit typed ranks, C-runtime log1p calls, source-order arithmetic, owned raw
results, IEEE preservation and RMSLE legacy keyword/module adapters. The old
non-RMSLE regression-metric bodies remain unchanged. Original integration,
diagnostics, batched driver/reference harness and example are MIT. Root LICENSE
and fpm's MIT declaration are unchanged. No dependency or ML extension is added.


## General weighted Tweedie deviance and D2 (BSD / MIT)

src/sklearn_tweedie_scores.f90 translates mean_tweedie_deviance,
d2_tweedie_score and _mean_tweedie_deviance from scikit-learn 1.6.1
metrics/_regression.py, by the scikit-learn developers (BSD-3-Clause).
Source: https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_regression.py
Installed source SHA256:
60453695ff142bd8242274f894ad141fbc025814996f51b4507660bf6688dfd1.
NumPy 2.2.6 buffered sums reuse the previously attributed reduction adaptation.
Full sklearn/NumPy BSD licenses remain in LICENSES/. Changes include explicit
rank adapters, source-order power arithmetic under quiet IEEE masks, serial
null-model evaluation and state preservation. Existing non-Tweedie/D2 bodies
remain unchanged. Typed adapters, diagnostics, reference harness and example
are MIT integration. No dependency or ML extension is added; root LICENSE/fpm
MIT declarations are unchanged.


## Pinball loss and D2 quantile scores (BSD / MIT)

src/sklearn_quantile_losses.f90 translates mean_pinball_loss, d2_pinball_score
and d2_absolute_error_score from sklearn 1.6.1 metrics/_regression.py, plus
utils/stats.py weighted-percentile and NumPy percentile/reduction semantics
(BSD-3-Clause). Sources:
https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_regression.py
https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/utils/stats.py
The regression source SHA256 is
60453695ff142bd8242274f894ad141fbc025814996f51b4507660bf6688dfd1.
The existing Intel x86-simd-sort scalar adaptation is unchanged; copyright
(C) 2022 Intel Corporation, revision 9a1b616d5cd4eaf49f7664fb86ccc1d18bad2b8d,
with full notice in LICENSES/x86-simd-sort-BSD. sklearn/NumPy full BSD licenses
remain in LICENSES/. Changes include explicit ranks, typed modern/legacy
keyword adapters, owned raw results, quiet source-order arithmetic and IEEE
preservation. The old regression implementation is replaced by a compatibility
facade. Original integration, diagnostics, harness and example are MIT; root
LICENSE/fpm MIT declarations remain unchanged. No dependency or ML extension
is introduced.


The added nearest-pair dissimilarities also adapt SciPy 1.15.3
`spatial/distance.py`, `spatial/src/distance_impl.h`, and the numerical formulas
in `spatial/src/distance_metrics.h`. SciPy BSD notices are retained in
`LICENSES/scipy-COPYING`; the distance implementation's Damian Eads (2007, 2008)
BSD notice is additionally retained in `LICENSES/scipy-distance-BSD`.
Pinned source: https://github.com/scipy/scipy/blob/v1.15.3/scipy/spatial/src/distance_impl.h.
The native streaming CSR Bray-Curtis adapter uses sklearn's dense numerical
contract instead of the source CSR exhausted-buffer reads. It is explicitly
identified in API.md and the validation comparison methods. Original native
integration remains MIT; applicable upstream BSD terms continue to apply.


Parameterized nearest-pair distances and identical-input handling adapt
sklearn 1.6.1 `metrics/pairwise.py` (parameter precomputation and fallback
self-diagonals), `_dist_metrics.pyx.tp` (weighted Minkowski/standardized Euclidean),
and `_pairwise_distances_reduction/_base.pyx.tp` / `_argkmin.pyx.tp` (auto strategy
and heap merging). SciPy 1.15.3 `spatial/src/distance_impl.h` supplies the
Mahalanobis quadratic-form contract; NumPy 2.2.6 supplies sample covariance,
scalar inverse failure and mean-reduction reference behavior. Existing sklearn,
SciPy/Damian Eads and NumPy BSD notices are retained. Native streamed covariance,
pivoted inversion, storage-alias mapping and checked precision shapes are MIT
integration; no external numerical dependency is linked by these additions.


`sklearn_kernel_dispatch` adapts sklearn 1.6.1 `metrics/pairwise.py` named kernel
dispatch, parameter filtering, precomputed validation and callable self order,
plus the existing attributed `sklearn_gp_kernels` matrix interface. Dense
accumulation reconstructs OpenBLAS 0.3.29 SkylakeX dot/GEMV/small-TN order:
`kernel/x86_64/ddot_microk_skylakex-2.c`, `dgemv_t_4.c`,
`dgemv_t_microk_haswell-4.c`, `dgemm_small_kernel_tn_skylakex.c` and
`dgemm_small_kernel_permit_skylakex.c`. Existing dot/GEMV BSD notices remain in
`LICENSES/OpenBLAS-LICENSE`; the 2021 OpenBLAS Project small-kernel notice is
retained separately in `LICENSES/OpenBLAS-small-kernel-BSD`. These are scalar
Fortran adaptations, with no OpenBLAS runtime dependency added. Original row
views, storage/typed adapters and IEEE composition remain MIT integration.

## KernelRidge expansion

Weighted multioutput KernelRidge adapts sklearn 1.6.1 `kernel_ridge.py` and
`linear_model/_ridge.py` (`_solve_cholesky_kernel`), including sample-weight
transformation, shared versus per-target penalties, upper-triangle positive
solves and the shared-penalty least-squares fallback. The existing sklearn
BSD notice is retained in `LICENSES/scikit-learn-COPYING`; shared kernel and
native SVD attributions remain applicable. Typed adapters, owned storage,
ensemble wiring and validation integration are MIT. No numerical runtime
dependency was added.

## Dummy baseline expansion

Weighted multioutput Dummy baselines adapt sklearn 1.6.1 `dummy.py`,
`utils/multiclass.py` (`class_distribution`) and `utils/stats.py`
(`_weighted_percentile`). Existing sklearn BSD notices remain in
`LICENSES/scikit-learn-COPYING`. Stratified sampling follows NumPy 2.2.6
`numpy/random/src/legacy/legacy-distributions.c` (`legacy_random_multinomial`)
through the existing attributed legacy binomial and MT19937 helpers; the
existing NumPy BSD/MIT notices apply. Typed storage, CSR adapters, IEEE
composition and ensemble integration are original MIT contributions. No
external runtime dependency was introduced.

Dummy weighted-percentile sorting reuses `sklearn_numpy_ordering`'s existing
scalar adaptation of NumPy 2.2.6's Intel x86-simd-sort index ordering. Its
BSD notice remains in `LICENSES/x86-simd-sort-BSD`. Tie ordering is observable
for signed weights and a nonmonotone cumulative weight vector.

## Bernoulli raw feature mode and discrete counts

Raw Bernoulli feature handling and batch count accumulation adapt sklearn
1.6.1 `naive_bayes.py`, with the existing sklearn BSD notice retained.
Scalar dense counting follows OpenBLAS 0.3.29
`kernel/x86_64/dgemv_n_4.c`, `dgemv_n_microk_skylakex-4.c` (2014 OpenBLAS
Project) and `dgemm_small_kernel_nt_skylakex.c` (2021 OpenBLAS Project), plus
the existing attributed dot helper. The existing notices in
`LICENSES/OpenBLAS-LICENSE` and `LICENSES/OpenBLAS-small-kernel-BSD` apply.
The singleton-class NumPy 2.2.6 pairwise reduction reuses the native GPR
adaptation of `loops_utils.h.src`; NumPy BSD notices remain applicable.
Typed mode selection, signed range guards and storage integration are MIT.
No external BLAS/NumPy runtime is linked by these additions.

## Covariance functional APIs

The four public covariance functions adapt sklearn 1.6.1
`covariance/_empirical_covariance.py` and `covariance/_shrunk_covariance.py`.
The existing BSD notice in `LICENSES/scikit-learn-COPYING` applies. Pairwise
summation reuses the attributed NumPy 2.2.6 `loops_utils.h.src` adaptation;
NumPy BSD notices remain applicable. Inner products reuse the existing
attributed scalar OpenBLAS dot helper. Typed overloads, batch/result storage
and IEEE composition are original MIT integration. No runtime dependency
was added and the package license remains MIT.

## One-way ANOVA

`f_oneway` adapts sklearn 1.6.1 `feature_selection/_univariate_selection.py`,
with the existing sklearn BSD notice retained. Its singleton-feature reduction
uses the existing scalar adaptation of NumPy 2.2.6 `loops_utils.h.src`; NumPy
BSD notices apply. F survival probabilities reuse the package's existing
incomplete-beta implementation. Owned ragged sample/result adapters, sparse
storage and IEEE composition are original MIT integration. No runtime
dependency was added.

## Functional dictionary learning and callbacks

The batch/online functions and callback scheduling adapt sklearn 1.6.1
`decomposition/_dict_learning.py`, with the existing sklearn BSD notice retained.
Objective accumulation reuses the native NumPy 2.2.6 `loops_utils.h.src`
pairwise reduction and scalar OpenBLAS inner-product helpers, with existing
NumPy and OpenBLAS BSD notices applicable. No NumPy or BLAS runtime is linked.
Typed result storage, fixed-shape callback views, integration and validation
are original MIT contributions.

## Dummy feature and covariance likelihood

`add_dummy_feature` and `log_likelihood` adapt sklearn 1.6.1
`preprocessing/_data.py` and `covariance/_empirical_covariance.py`; existing
sklearn BSD notices apply. CSR conversion/coalescing follows SciPy 1.15.3
`sparse/_coo.py` and [sparsetools/csr.h](https://github.com/scipy/scipy/blob/v1.15.3/scipy/sparse/sparsetools/csr.h),
with the existing notice in `LICENSES/scipy-COPYING` retained. The index
introsort is original Fortran matching observed source ordering; no C++ or
sparse runtime is linked. Likelihood reduction reuses the attributed NumPy
pairwise summation. LU, typed integration and IEEE composition are original
MIT contributions.

## Weighted Lloyd KMeans

The shared solver and functional entry point adapt sklearn 1.6.1
`cluster/_kmeans.py`, `_k_means_lloyd.pyx` and `_k_means_common.pyx`; the existing
sklearn BSD notice applies. Initialization reuses the attributed legacy NumPy
RNG and k-means++ implementation. Farthest-row ordering reuses the attributed
NumPy/x86-simd-sort helper. Row norms adapt NumPy 2.2.6
`numpy/_core/src/multiarray/einsum_sumprod.c.src`, copyright (c) 2011 Mark Wiebe,
University of British Columbia, under the retained NumPy BSD notice. Assignment
and query products reuse the existing scalar OpenBLAS reconstruction. Existing
NumPy, x86-simd-sort and OpenBLAS license notices remain applicable. Typed
storage, CSR composition and integration are original MIT contributions; no
external BLAS or Python runtime is linked.

## Elkan KMeans

The dense/CSR Elkan bounds, pruning and final assignment adapt sklearn 1.6.1
`cluster/_k_means_elkan.pyx` (author Andreas Mueller, BSD 3-clause) and
`cluster/_kmeans.py`. The retained notice in `LICENSES/scikit-learn-COPYING`
applies, along with the existing weighted KMeans numerical-helper notices
above. Shared center updates and typed integration remain covered by their
existing notices. The package license remains MIT; no runtime dependency was
added.

## Classification reports

Report composition, average selection and target-name handling adapt sklearn
1.6.1 `metrics/_classification.py`; the existing BSD notice in
`LICENSES/scikit-learn-COPYING` applies. Classification reductions reuse the
existing attributed NumPy pairwise summation, now retaining the positive-zero
ufunc identity. Existing NumPy notices remain applicable. Owned row storage,
Fortran text formatting and integration are original MIT contributions.
Shortest decimal support text reuses the package's native resampling helper;
no Python or NumPy runtime dependency was added. The package remains MIT.

## Chunked pairwise distances

Chunk planning, metric dispatch, callback order and reduction validation adapt
sklearn 1.6.1 `metrics/pairwise.py` and `utils/_chunking.py`, under the retained
sklearn BSD notice. Distance kernels reuse the attributed sklearn/SciPy
implementations in the nearest-pair module; existing
`LICENSES/scipy-distance-BSD` and `LICENSES/scipy-COPYING` notices apply.
Euclidean row norms retain the NumPy 2.2.6 einsum_sumprod.c.src adaptation,
copyright (c) 2011 Mark Wiebe, University of British Columbia, under the retained
NumPy BSD notice. Gram products reuse the existing attributed scalar OpenBLAS
reconstruction. Owned iterators, typed reducer payloads, sparse row storage and
integration are original MIT contributions. No runtime dependency was added;
the package remains MIT.

## Ridge estimator solver integration

Dense/CSR weighted preprocessing, solver dispatch and intercept recovery adapt
scikit-learn 1.6.1 `linear_model/_base.py` and `linear_model/_ridge.py` under
the retained `LICENSES/scikit-learn-COPYING` BSD notice. CG/LSQR stopping and
norm calculations follow SciPy 1.15.3 `sparse/linalg/_isolve/iterative.py` and
`lsqr.py`; `LICENSES/scipy-COPYING` applies. Weighted CSR multiplication order
follows SciPy's sparse multiplication, retaining the same SciPy notice.
Pairwise sums reuse the attributed NumPy adaptation.

Scalar matrix-vector arithmetic follows OpenBLAS 0.3.29
`kernel/x86_64/dgemv_n_4.c`, `dgemv_t_4.c` and
`dgemv_n_microk_skylakex-4.c` (copyright 2014 The OpenBLAS Project), under
the existing OpenBLAS BSD notice. The local real64 BLAS updates in vendored
L-BFGS-B reuse the attributed scalar OpenBLAS dot-product reconstruction and
fused multiply-add operations. Vendor provenance records both these updates
and a print-control patch; upstream license notices are retained. Typed fit,
prediction, scoring and composition integration are original MIT contributions.
The project remains MIT and adds no runtime dependency.

## Functional SMACOF and seeded MDS

The metric/nonmetric SMACOF implementation and restart selection adapt
scikit-learn 1.6.1 `manifold/_mds.py`, copyright the scikit-learn developers,
under the retained BSD notice in `LICENSES/scikit-learn-COPYING`. Isotonic
regression reuses the existing attributed native implementation. Row-major
pairwise sums follow NumPy 2.2.6 reduction loops with the retained NumPy BSD
notice. Initialization reuses the attributed legacy NumPy RandomState adapter.
Distance and Guttman products reuse the attributed scalar OpenBLAS kernel
reconstruction and NumPy row norms. Existing NumPy and OpenBLAS notices apply.
Owned results, typed keyword adapters and estimator integration are original
MIT contributions. No dependency or algorithm outside scikit-learn was added.

## Functional graphical lasso

The public functional adapter, zero-iteration/zero-penalty behavior and
asymmetric-input solver routing adapt scikit-learn 1.6.1
`covariance/_graph_lasso.py`. The retained BSD notice in
`LICENSES/scikit-learn-COPYING` applies. The implementation reuses the existing
attributed coordinate-descent and LARS solvers. Lower-triangle pseudo-inverse
semantics follow SciPy's `linalg.pinvh` API, under the retained SciPy BSD notice;
the numerical eigensolver and inverse remain the package's existing native
implementations. Owned results and IEEE-state integration are original MIT
contributions. No dependency or algorithm extension was added.

## Functional and seeded FastICA

The public functional interface, eigh whitening, contrast callback integration,
clipped symmetric decorrelation and unit-variance unmixing adapt scikit-learn
1.6.1 `decomposition/_fastica.py`, under the retained scikit-learn BSD notice.
Initialization reuses the attributed legacy NumPy RandomState implementation.
Pairwise sums and einsum accumulation follow NumPy 2.2.6 under its retained
BSD notice. Matrix products reuse the attributed scalar OpenBLAS reconstruction;
the existing OpenBLAS notices apply. Typed callback/result storage and IEEE
composition are original MIT contributions. The native eigensolver/SVD remain
existing package implementations. No dependency or algorithm extension was added.


## Weighted and sparse LinearRegression

Weighted centering, square-root rescaling, dense SVD cutoff and implicit sparse
LSQR routing adapt scikit-learn 1.6.1 `linear_model/_base.py`, under the retained
BSD notice in `LICENSES/scikit-learn-COPYING`. The implementation reuses the
attributed native SVD, NNLS, LSQR, sparse moments and Ridge preprocessing.
The unweighted sparse adjoint reduction follows NumPy 2.2.6 pairwise sums;
the retained NumPy BSD notice applies. Typed overloads, owned target storage,
large sparse regression tests and IEEE integration are original MIT contributions.
No new dependency or algorithm outside scikit-learn was added.


## GaussianMixture initialization and continuation

GaussianMixture initialization modes, explicit parameters, covariance formulas,
Cholesky precision factors, restart selection, warm continuation, fit_predict
and grouped sample routing adapt scikit-learn 1.6.1 `mixture/_base.py` and
`mixture/_gaussian_mixture.py`. The retained scikit-learn BSD notice applies.
Seeded KMeans and k-means++ reuse the existing attributed implementations with
optional private RNG stream/index plumbing. Sampling reuses the attributed
NumPy 2.2.6 legacy MT19937, Gaussian and binomial inversion/BTPE helpers, and
pairwise reductions follow NumPy's existing retained BSD notice. Matrix
products reuse the attributed scalar OpenBLAS reconstruction. Full/tied
sampling uses the existing native SVD backend, with documented differences
from NumPy SVD axes. Fixed-rank precision storage, typed integration and IEEE
state composition are original MIT contributions. No dependency or algorithm
outside scikit-learn was added.


## Direct SVD QDA and log posteriors

The direct thin-SVD QDA fit/scoring path, regularized-variance rank diagnostic,
raw prior broadcasting, first-NaN prediction, max-shifted QDA log posteriors,
and binary LDA sigmoid/complement rounding and log clipping adapt
installed scikit-learn 1.6.1 `discriminant_analysis.py`, under the retained
scikit-learn BSD notice. SVD and null-basis completion reuse the existing native
implementations. Pairwise reductions follow NumPy 2.2.6 under its retained BSD
notice; matrix products reuse the attributed scalar OpenBLAS reconstruction.
Owned ragged-factor storage and IEEE composition are original MIT contributions.
No dependency or algorithm outside scikit-learn was added.

## Joint neighbor regression

Joint-target KNN/radius regression, self-excluding training queries, inverse
distance weighting and empty-radius behavior adapt installed scikit-learn
1.6.1 `neighbors/_regression.py`, `neighbors/_base.py` and `base.py`
RegressorMixin under the retained scikit-learn BSD notice. Pairwise summation
follows NumPy 2.2.6 under its retained BSD notice. Ordered Euclidean geometry
reuses the existing attributed pairwise-reduction implementation. Typed target
storage, streaming integration, stable native tie selection and frozen wrapper
dispatch are original MIT contributions. No additional dependency was imported.

## Joint KNN classification

Joint KNN target encoding, column-target squeezing, per-output classes,
self-excluding queries, probability votes and weighted-mode predictions adapt
installed scikit-learn 1.6.1 `neighbors/_base.py`, `neighbors/_classification.py`,
`utils/extmath.py` weighted_mode and `base.py` ClassifierMixin under the retained
scikit-learn BSD notice. Existing accuracy and ordered-distance routines retain
their attributions. Pairwise summation follows NumPy 2.2.6 under its retained
BSD notice. Owned typed probability lists, shared streaming integration and
fitted-state adapters are original MIT contributions. No dependency or algorithm
outside scikit-learn was added.

## Joint radius-neighbor classification

Joint radius target encoding, per-output most-frequent/explicit outlier labels,
empty-neighborhood probabilities, object-array inverse-distance rules and
first-NaN probability argmax adapt installed scikit-learn 1.6.1
`neighbors/_classification.py`, `neighbors/_base.py` and `base.py`
ClassifierMixin under the retained scikit-learn BSD notice. Existing ordered
pairwise distances, NumPy-style reductions and accuracy retain their notices.
Owned probability storage, legacy parameter adapters, streaming integration and
IEEE composition are original MIT contributions. Fixed-kind Fortran labels do
not implement Python dtype promotion or warning objects. No dependency was added.

## Functional neighbor graphs and CSR value sorting

`src/sklearn_neighbor_functions.f90` and fitted overloads in
`sklearn_neighbors.f90` adapt scikit-learn 1.6.1 `neighbors/_graph.py` free graph
builders and `_check_params`, and `neighbors/_base.py` include-self queries,
stored precomputed selection, `sort_graph_by_row_values` and `_is_sorted_by_data`.
The Source fast-path empty-boundary behavior is retained. Raw CSR Manhattan/l2
traversals follow `metrics/_dist_metrics.pyx.tp`; sparse Euclidean dispatch follows
`metrics/_pairwise_distances_reduction/_dispatcher.py`. These retain the existing
scikit-learn BSD notice. Numerical row kernels, raw norms, sparse products and
streaming reuse the already attributed pairwise implementations. The portable
stable merge sorter follows NumPy's ordering contract without importing a new
implementation. Owned CSR returns, fitted-metadata adapters and IEEE composition
are original MIT contributions. No dependency or algorithm outside sklearn was
added.

## Serial KNN selection

`src/sklearn_neighbor_selection.f90` adapts sklearn 1.6.1
`utils/_heap.pyx` fixed-size max-heap comparisons, `utils/_sorting.pyx`
simultaneous median-of-three quicksort and
`metrics/_pairwise_distances_reduction/_argkmin.pyx.tp` serial heap merge.
The automatic one-thread strategy follows `_base.pyx.tp` with the default
256-row chunk size. These adaptations retain the existing scikit-learn BSD
notice. Cosine/dense precomputed fallback selection reuses the already
attributed NumPy ordering implementation. KNN classification/regression select
on Source surrogate distances and preserve unfilled finite heap sentinels.
One-based owned buffers and integration with native streaming and IEEE
preservation are original MIT contributions. No dependency was added.

## Automatic functional neighbor graphs and KD queries

`src/sklearn_neighbor_tree.f90` adapts sklearn 1.6.1
`neighbors/_binary_tree.pxi.tp` depth-first single-tree queries, heap cutoffs,
radius traversal and whole-node acceptance, and `_kd_tree.pyx.tp` reduced
bounding distances. `sklearn_neighbor_functions.f90` follows `_base.py` automatic
backend rules, reduced-radius comparisons and sparse fallbacks. The existing
scikit-learn BSD terms remain under `LICENSES/scikit-learn-COPYING`.

`src/sklearn_tree_partition.f90` adapts the coordinate/original-index comparator
in sklearn `neighbors/_partition_nodes.pyx`. Its nth-element median/partition
ordering reuses the already attributed Microsoft STL revision
8eca13a3bfd44300c848bb93153cded88168aea4. Copyright (c) Microsoft Corporation;
Apache-2.0 WITH LLVM-exception and NOTICE remain in the existing Microsoft-STL
license files. This preserves partial leaf storage order rather than replacing
it with a full coordinate sort.

`src/sklearn_density.f90` also uses this shared partition implementation for
KernelDensity KDTree and BallTree construction, including the stored index
order used to accumulate child centroids and node weights.

`src/sklearn_neighbor_gram.f90` adapts the accumulation used by the installed
SciPy OpenBLAS 0.3.28 SkylakeX backend: the TN small kernel's vector-lane
reductions and tail ordering, and generic GEMM depth blocking. Primary sources:

- https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/kernel/x86_64/dgemm_small_kernel_tn_skylakex.c
- https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/kernel/x86_64/dgemm_small_kernel_permit_skylakex.c
- https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/driver/level3/level3.c
- https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/param.h

Copyright (c) 2021, The OpenBLAS Project, with the retained BSD terms in
`LICENSES/OpenBLAS-small-kernel-BSD`; depth blocking is Copyright 2009, 2010
The University of Texas at Austin, with its terms retained in
`LICENSES/OpenBLAS-level3-BSD`. Row norms reuse the existing attributed scalar
OpenBLAS dot adapter. Scalar FMA, owned tree buffers, one-based interfaces and
streaming integration are native MIT contributions. These helpers are internal
core implementations and are not exported as extension estimators. No new
runtime dependency was introduced.

`src/sklearn_neighbor_ball_tree.f90` follows sklearn 1.6.1
`neighbors/_ball_tree.pyx.tp` centroid/radius initialization and point-to-node
bounds, and `_binary_tree.pxi.tp` depth-first nearest-neighbor/radius traversal.
Distances reuse the attributed `_dist_metrics.pyx.tp` scalar adapters. Partial
partitions reuse the Microsoft STL implementation attributed above. The
scikit-learn BSD terms remain in `LICENSES/scikit-learn-COPYING`; owned arrays,
one-based indices and Fortran interfaces are native MIT contributions.

Functional graphs also follow sklearn `_base.py` automatic BallTree selection
and `_pairwise_distances_reduction/_dispatcher.py` Boolean/Hamming exclusions.
Brute haversine uses `_dist_metrics.pyx.tp` reduced cutoffs; Bray-Curtis uses
the DistanceMetric denominator rather than the SciPy pairwise fallback.
`sklearn_numpy_ordering.f90` now adapts x86-simd-sort's NaN-aware comparator and
its MSVC `std::sort`/`std::nth_element` fallback, using the existing pinned
Microsoft STL implementation and retained Intel BSD/Microsoft license terms.

`src/sklearn_neighbor_query.f90` follows sklearn 1.6.1 `neighbors/_base.py`
fit-time backend selection, query routing and own-sample exclusion. Its numeric
brute routes reuse the attributed scalar DistanceMetric/BLAS/heap adapters;
pairwise fallback routes reuse the attributed chunk iterator and NumPy index
ordering. `sklearn_neighbors.f90` binds this engine to dense NearestNeighbors
and fitted functional graphs. Source alias checks and numeric brute radius
validation follow `_base.py` and `_radius_neighbors.pyx.tp`. The existing sklearn
BSD, Intel BSD and Microsoft STL notices apply. Owned Fortran buffers, CSR/dense
return adapters and temporary identity checks are native MIT contributions.

Sorted bound radius graphs follow sklearn 1.6.1 `neighbors/_base.py`,
`metrics/_pairwise_distances_reduction/_radius_neighbors.pyx.tp` and
`neighbors/_binary_tree.pxi.tp`: reduced-key sorting in numeric brute queries,
tree distance sorting, stable pairwise fallback order and own-index removal.
The existing scikit-learn BSD notice and attributed simultaneous-sort helper
apply. Connectivity-mode handling follows `_base.py` as well.

Dense cosine self-products follow NumPy 2.2.6
`numpy/_core/src/umath/matmul.c.src` self-transpose SYRK dispatch, with the
retained NumPy BSD notice in `LICENSES/numpy-COPYING`. Scalar accumulation in
`sklearn_kernel_dispatch` follows OpenBLAS 0.3.29
`driver/level3/syrk_kernel.c`, `driver/level3/level3_syrk.c`, `param.h`,
`kernel/x86_64/KERNEL.SKYLAKEX` and `kernel/x86_64/dgemm_kernel_16x2.c`.
The existing `LICENSES/OpenBLAS-LICENSE` and `LICENSES/OpenBLAS-level3-BSD`
retain the project and University of Texas at Austin notices. Small-matrix
tail reductions follow `dgemm_small_kernel_tn_skylakex.c`, with the 2021
OpenBLAS Project notice in `LICENSES/OpenBLAS-small-kernel-BSD`.
These are scalar Fortran adaptations; no OpenBLAS binary is linked or shipped.
Independent numerical/storage chunk adapters and owned Fortran results are
native MIT contributions, not additional estimator algorithms.

`sklearn_distance_metrics.f90` adapts sklearn 1.6.1
`metrics/_dist_metrics.pyx.tp` factory aliases and specialization, scalar and
raw CSR metric kernels, pairwise traversal, persistent Mahalanobis work buffers,
callback behavior and reduced-distance conversions. The scikit-learn BSD terms
remain in `LICENSES/scikit-learn-COPYING`. The NumPy half-power conversion rule
uses the existing NumPy BSD notice in `LICENSES/numpy-COPYING`. Existing scalar
distance helpers retain their SciPy/Damian Eads notices where reused.
Owned Fortran state, assumed-rank parameter dispatch, native covariance inversion,
controlled Cython-sentinel errors and undefined-access diagnostic masks are MIT
integration. No native out-of-allocation access is performed to imitate Source
undefined behavior; those results are explicitly marked rather than claimed as
reference parity. No dependency or additional estimator algorithm was introduced.


## Weighted dense/CSR Huber regression and warm optimization

`src/sklearn_huber_solver.f90` and the Huber-specific bindings in
`src/sklearn_linear_model.f90` adapt scikit-learn 1.6.1
`linear_model/_huber.py`: the weighted Huber objective/gradient, scale bound,
warm initial point, outlier mask and optimizer settings. The original BSD
notice is retained in `LICENSES/scikit-learn-COPYING`. Native typed overloads,
CSR traversal and clone/registry/search integration are MIT contributions.

The opt-in norm-square updates in `vendor/lbfgsb/src/lbfgsb.f90` follow SciPy
1.15.3 `scipy/optimize/__lbfgsb.c`, Copyright (C) 2024 SciPy developers; full
terms are retained in `LICENSES/scipy-lbfgsb-BSD`. They are enabled for Huber;
existing callers retain the original default update path. The observed
Windows norm reduction follows OpenBLAS `kernel/x86_64/nrm2.S`, Copyright
2009, 2010 The University of Texas at Austin, with full retained terms in
`LICENSES/OpenBLAS-nrm2-BSD`. Scalar exponent rescaling is native integration.
The shared transpose-vector accumulation in `sklearn_kernel_dispatch` moves
the existing attributed Ridge OpenBLAS microkernel reconstruction without
changing its finite arithmetic order. The internal Huber bagging adapter
preserves NumPy advanced-column-selection's F-contiguous reduction route;
it is excluded from the public facade. Existing OpenBLAS and vendored
L-BFGS-B notices continue to apply. No new runtime dependency is introduced.

Primary references:
- https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/linear_model/_huber.py
- https://github.com/scipy/scipy/blob/v1.15.3/scipy/optimize/__lbfgsb.c
- https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.29/kernel/x86_64/nrm2.S


## Weighted and multioutput RANSAC controls

The RANSAC bindings and iteration loop in `src/sklearn_linear_model.f90`
adapt scikit-learn 1.6.1 `linear_model/_ransac.py`: typed minimum samples,
weighted subset/final fitting, joint residual reductions, callback phases,
best-consensus comparisons (including NaN scores), dynamic trial limits,
skip budgets and diagnostics. Upstream BSD terms remain in
`LICENSES/scikit-learn-COPYING`. Sampling reuses the existing attributed
`sklearn_bagging_sampling` implementation of sklearn `utils/_random.pyx`
and the NumPy 2.2.6 RandomState stream. Existing NumPy BSD/MIT notices apply.
Typed callbacks, CSR row copies, owned result/parameter state and native
search/dispatch bindings are original MIT integration. The base solver is
the existing attributed dense/CSR LinearRegression backend. No new runtime
dependency or extension algorithm is introduced.

## Weighted GLM powers, links and warm starts

The generalized linear model contracts and loss derivatives in
`src/sklearn_linear_model.f90` follow scikit-learn 1.6.1
`linear_model/_glm/glm.py`, `_loss/loss.py`, and `_loss/_loss.pyx.tp`.
Scikit-learn is BSD-3-Clause; its notice is retained in
`LICENSES/scikit-learn-COPYING`. The Fortran damped eigen/Newton optimizer,
overloads, parameter adapters and clone integration are native MIT code.
This does not import scikit-learn's L-BFGS or Newton-Cholesky solver.

## GLM L-BFGS and direct CSR evaluation

`src/sklearn_glm_lbfgs.f90` follows sklearn 1.6.1
`linear_model/_glm/glm.py`, `linear_model/_linear_loss.py` and
`_loss/_loss.pyx.tp` for weighted loss/gradient formulas, optimizer settings,
intercept/penalty conventions and stopping contracts. Scikit-learn's
BSD-3-Clause notice remains in `LICENSES/scikit-learn-COPYING`. Native Fortran
CSR integration, IEEE-state preservation, typed APIs and status adapters are
MIT code. The existing L-BFGS-B vendor license/notices remain unchanged;
its optional `MaxLineSearch` argument preserves the existing 20-step default
for all callers while allowing the GLM's Source-compatible limit of 50.

## GLM Newton-Cholesky contracts and projected-gradient NaNs

`src/sklearn_glm_newton.f90` follows sklearn 1.6.1
`linear_model/_glm/_newton_solver.py`, `linear_model/_linear_loss.py`, and
`_loss/_loss.pyx.tp` for curvature treatment, backtracking, convergence and
fallback accounting. The scikit-learn BSD notice is retained. The native
Cholesky solve, exact inverse one-norm condition computation and direct CSR
integration are independent MIT implementations, not copies of LAPACK.

The projected-gradient NaN check in `vendor/lbfgsb/src/lbfgsb.f90` follows
SciPy 1.15.3 `scipy/optimize/__lbfgsb.c` (projgr), copyright 2024 SciPy
developers, BSD-3-Clause. See `LICENSES/scipy-lbfgsb-BSD` and the primary source
https://github.com/scipy/scipy/blob/v1.15.3/scipy/optimize/__lbfgsb.c .
This preserves an undefined norm instead of reporting false convergence.

The same vendor file now evaluates lower/upper Cauchy bound distances only
inside their corresponding bound branches. This is an independent native
Fortran correction: logical AND does not require short-circuit evaluation,
and an absent bound's local distance was previously uninitialized. Original
vendor licenses and attribution remain intact.

## Weighted BayesianRidge and likelihood history

`src/sklearn_bayesian_ridge_core.f90` and its estimator adapters follow
scikit-learn 1.6.1 `linear_model/_bayes.py` and `_base.py` for weighted centering,
row rescaling, MacKay precision updates, posterior covariance and marginal
likelihood history. The scikit-learn BSD-3-Clause notice is retained in
`LICENSES/scikit-learn-COPYING`. Native SVD integration, IEEE-state handling,
Fortran rank/weight adapters and clone/parameter integration are MIT code.


## ARDRegression posterior paths and likelihood history

`src/sklearn_ard_core.f90` follows scikit-learn 1.6.1
`linear_model/_bayes.py` for ARD update order, pruning, evidence scores and
Woodbury covariance construction. The Hermitian pseudoinverse cutoff and
lower-triangle convention follow SciPy 1.15.3 `scipy/linalg/_basic.py` pinvh.
Retained BSD notices are in `LICENSES/scikit-learn-COPYING` and
`LICENSES/scipy-COPYING`. The native Jacobi integration, signed log determinant,
Fortran target adapters and clone/parameter integration are MIT implementations.


QuantileRegressor dense/CSR target and sample-weight adapters and the all-zero
weight result follow sklearn 1.6.1 `linear_model/_quantile.py` and `_base.py`.
Direct CSR tableau assembly, sparse prediction, IEEE-safe accumulation and
native diagnostic integration are independent MIT implementations. The
existing scikit-learn BSD notice is retained; no HiGHS code is linked/adapted.


QuantileRegressor constructor-only cloning, per-fold fit weights, dense
GridSearchCV/RandomizedSearchCV parameter handling and final-estimator Pipeline
dispatch follow sklearn 1.6.1 base.py, model_selection/_validation.py,
model_selection/_search.py and pipeline.py. Typed Fortran adapters are independent
MIT code; the retained scikit-learn BSD notice remains applicable.


Fresh per-fold typed regression estimator copies, constructor-state reset for
supported warm-started models and training-only weight slicing follow sklearn
1.6.1 base.py and model_selection/_validation.py clone/fit-and-score semantics.
The Fortran CV overloads and regression test are independent MIT integration;
retained scikit-learn BSD notices remain applicable.


KernelPCA randomized eigensolving follows sklearn 1.6.1
`decomposition/_kernel_pca.py`, `utils/extmath.py` _randomized_eigsh and
`utils/validation.py` PSD checks. Signed singular-value recovery, selected-spectrum
validation and eigenpair ordering retain the scikit-learn BSD attribution in
LICENSES/scikit-learn-COPYING. Native integration reuses the existing MIT/BSD
randomized-SVD and seeded NumPy-compatible RNG modules; no external eigensolver
runtime is linked.


KernelPCA CSR storage and mixed-query adapters follow sklearn 1.6.1
`decomposition/_kernel_pca.py` and `metrics/pairwise.py`. Sparse row norm
accumulation in the shared kernel dispatcher follows stored-entry semantics of
`utils/extmath.py` row_norms and CSR normalization. Existing BSD notices are
retained. Owned Fortran CSR caches, common centered-kernel projection and
storage adapters are independent MIT integration.

IncrementalPCA CSR batching follows sklearn 1.6.1
sklearn/decomposition/_incremental_pca.py (fit and transform): convert each
sparse row batch to dense and reuse the existing incremental decomposition.
The Source rejection of sparse partial_fit is retained. Source BSD-3-Clause
copyright/license is preserved in LICENSES/scikit-learn-COPYING. The native
Fortran adapter and tests are original MIT-licensed contributions.

IncrementalPCA singleton/constant variance behavior, corrected two-pass updates
and projection-before-centering follow sklearn 1.6.1 decomposition/_incremental_pca.py,
decomposition/_base.py and utils/extmath.py. Scalar OpenBLAS-compatible projection
reductions reuse the existing attributed kernel helpers. Retained BSD licenses
remain in LICENSES; original Fortran integration and tests use the project MIT
license.

CSR spectral estimator overloads, precomputed_nearest_neighbors connectivity
and SpectralEmbedding's sparse nearest_neighbors-to-rbf fallback follow
sklearn 1.6.1 manifold/_spectral_embedding.py and cluster/_spectral.py. Neighbor
selection and RBF use the existing attributed native backends. The sklearn
BSD-3-Clause notice remains in LICENSES/scikit-learn-COPYING; new typed adapters
and tests are original project MIT contributions.

Spectral discretization follows sklearn 1.6.1 cluster/_spectral.py::discretize,
with the default ARPACK RNG advancement documented in manifold/_spectral_embedding.py
and utils/_arpack.py. The sklearn BSD-3-Clause notice remains in
LICENSES/scikit-learn-COPYING. The typed adapter, status-returning SVD interface,
orthogonal-vector completion and tests are original MIT contributions. No new
external implementation or numerical runtime has been imported.

SpectralClustering built-in kernel controls, n_components assignment dimensions,
parameter checks and shared RNG follow sklearn 1.6.1 cluster/_spectral.py.
Symmetry handling, shift-nearest default selection and Laplacian diagonal follow
manifold/_spectral_embedding.py and utils/validation.py. Pairwise kernels reuse
the existing attributed dispatcher. Retained sklearn BSD-3-Clause copyright and
license are in LICENSES/scikit-learn-COPYING; new typed Fortran integration and
tests are original MIT contributions.

The spectral_cluster_qr assignment adapter follows sklearn 1.6.1
cluster/_spectral.py::cluster_qr. Householder pivot selection, partial-norm
updates and reflector application adapt LAPACK 3.12.0 DLAQP2, DLARFG and DLARF:
https://github.com/Reference-LAPACK/lapack/tree/v3.12.0/SRC .
Their BSD-3-Clause copyright/license remains in LICENSES/lapack-LICENSE;
the sklearn notice remains in LICENSES/scikit-learn-COPYING. The typed Fortran
interface, estimator integration and tests are MIT project contributions.
Existing attributed SVD and BLAS-compatible reduction helpers are reused;
no external QR/SVD runtime is linked.

BayesianRidge's final evidence-score argument pairing follows sklearn 1.6.1
linear_model/_bayes.py: last-loop coef_ with the final recomputed residual.
Scaled posterior products follow its NumPy multi_dot expression order. Existing
sklearn and NumPy BSD notices in LICENSES remain applicable; typed Fortran
integration and the closed-form regression test are project MIT contributions.

CSR NMF follows sklearn 1.6.1 decomposition/_nmf.py coordinate descent,
multiplicative updates, sparse beta divergence, initialization and functional
contracts. Source X.min() canonicalization follows SciPy 1.15.3 sparse/_data.py;
owned sorting/coalescing reuses the project's existing attributed CSR helper.
Sparse randomized initialization reuses the attributed randomized SVD/RNG code.
Existing sklearn, NumPy and SciPy BSD notices are retained in LICENSES. New
Fortran CSR adapters, streamed products and tests are project MIT contributions.

CSR MiniBatchNMF follows sklearn 1.6.1 decomposition/_nmf.py streaming updates,
restart/convergence state and operation-specific validation/storage behavior.
Unsorted sparse prediction-data ordering follows its _special_sparse_dot helper;
SciPy CSR sorting/coalescing follows the existing attributed helper. Existing
sklearn/NumPy/SciPy BSD notices remain in LICENSES. New Fortran storage adapters,
streamed kernels, IEEE-state integration and tests are project MIT contributions.

MiniBatchNMF's dense operation-specific validation, finite-motion checks at zero
tolerance, and distinct None/NaN convergence state follow sklearn 1.6.1
 decomposition/_nmf.py and its SciPy linalg.norm calls. Existing sklearn/NumPy/
SciPy BSD notices remain applicable. Typed Fortran monitor flags, quiet-state
integration and regression tests are project MIT contributions.


### CSR HDBSCAN minimum spanning trees

`src/sklearn_hdbscan.f90` additionally adapts sklearn 1.6.1 sparse
`cluster/_hdbscan/_reachability.pyx` and `hdbscan.py` stored-neighbor, symmetry,
max-distance fallback and sparse MST orchestration. HDBSCAN component notices
remain in `LICENSES/hdbscan-BSD.md` and sklearn terms in
`LICENSES/scikit-learn-COPYING`. Stable-weight Kruskal selection and CSR output
ordering follow Jake Vanderplas's SciPy minimum-spanning-tree implementation,
BSD, copyright 2011:
[scipy/sparse/csgraph/_min_spanning_tree.pyx, v1.15.3](https://github.com/scipy/scipy/blob/v1.15.3/scipy/sparse/csgraph/_min_spanning_tree.pyx).
The SciPy BSD notice is retained in `LICENSES/scipy-COPYING`. Existing
NumPy/x86-simd-sort ordering helpers and their notices are reused. Owned CSR
integration, sparse checks and original Fortran adapters remain MIT; no new
external runtime dependency is linked.


### CSR BernoulliRBM and expit

`src/sklearn_rbm.f90` additionally adapts sklearn 1.6.1 `neural_network/_rbm.py`
sparse positive-phase products, feature totals and pseudo-likelihood corruption.
Its sparse corruption follows the canonical/general CSR addition ordering in
[SciPy 1.15.3 sparse/sparsetools/csr.h](https://github.com/scipy/scipy/blob/v1.15.3/scipy/sparse/sparsetools/csr.h).
RBM sigmoid evaluation follows
[SciPy 1.15.3 special/xsf/log_exp.h](https://github.com/scipy/scipy/blob/v1.15.3/scipy/special/xsf/log_exp.h).
The retained sklearn and SciPy BSD notices are in `LICENSES/scikit-learn-COPYING`
and `LICENSES/scipy-COPYING`. Existing NumPy-compatible RNG notices remain.
Owned CSR integration, IEEE-state handling and finite-dot overflow recovery
are original MIT adapters. No additional runtime dependency is linked.

## CSR SVR, NuSVR and OneClassSVM

`src/sklearn_kernel_svm.f90` follows sklearn 1.6.1 `svm/_base.py`,
`svm/src/libsvm/svm.cpp` and `libsvm_sparse_helper.c` for sparse validation,
scale gamma, sorted-node dot/distance kernels, support-vector layout and the
positive-weight filtered support-index convention. sklearn's BSD license and
the LIBSVM copyright notice remain in `LICENSES/`. SciPy 1.15.3
[`sparse/sparsetools/csr.h`](https://github.com/scipy/scipy/blob/v1.15.3/scipy/sparse/sparsetools/csr.h)
specifies row sorting via `std::sort`. The native bounded partition/insertion
sort reproduces the tested wheel's tie ordering using an independent MIT
implementation; no C++ runtime is linked. Owned storage, typed CSR overloads,
native solver integration, tests and validation are MIT contributions.

## CSR primal LinearSVC and LinearSVR

`sklearn_linear_svm` retains sklearn 1.6.1 / LIBLINEAR primal L2 squared-hinge
and squared-epsilon-insensitive objectives, weighted OVR class costs and the
regularized synthetic intercept. Sparse derivatives, Hessian-vector products,
preconditioned conjugate gradients, Armijo integration and typed CSR overloads
are independent native MIT implementations. No LIBLINEAR binary or C++ source
is linked. Existing sklearn BSD and LIBLINEAR copyright notices remain in
`LICENSES/`. Validation references installed `svm/_classes.py`, `_base.py`,
`svm/src/liblinear/linear.cpp` and `tron.cpp`, and distinguishes native optimality
certificates from retained strict Source output differences.

## LinearSVR dual losses and seeded coordinate optimization

`sklearn_linear_svm` additionally follows sklearn 1.6.1
`svm/src/liblinear/linear.cpp` solve_l2r_l1l2_svr for both dual regression losses,
shrinking and stopping, and `svm/src/newrand/newrand.h` for MT19937/Lemire bounded
draws. The sklearn `_base.py` seed bridge is retained using the existing
NumPy-compatible legacy RNG. Existing sklearn BSD, NumPy RNG and LIBLINEAR
notices apply. Typed solver/loss selection, shared dense/CSR integration,
zero-norm handling, certificate diagnostics and tests are native MIT additions;
no LIBLINEAR or C++ runtime is linked.

## Primal LinearSVR TRON

`sklearn_linear_svm` follows sklearn 1.6.1's bundled LIBLINEAR `tron.cpp` and
`linear.cpp` squared-regression objective, gradient and active-row Hessian
products. Trust-region/truncated-CG updates, accepted-step counts and stopping
conditions are translated into Fortran. The existing OpenBLAS-compatible
inner-product helper is reused; virtual-bias storage and derivative verification
are native MIT integration. Existing LIBLINEAR and sklearn BSD notices remain
in `LICENSES/`; no C++ source or binary is linked at runtime.

## LinearSVC hinge dual solvers and primal TRON

`sklearn_linear_svm` additionally translates sklearn 1.6.1 bundled LIBLINEAR
`linear.cpp` solve_l2r_l1l2_svc, classification objective/gradient/Hessian products,
class grouping and weighted costs, and `tron.cpp` primal trust-region fitting.
The `newrand.h` shuffle and existing NumPy-compatible seed bridge are shared
with dual regression, including a single stream across OVR channels. Existing
sklearn BSD, LIBLINEAR and NumPy RNG notices in `LICENSES/` apply. Typed controls,
owned dense/CSR integration, opt-in original-row alpha certificates and tests
are native MIT contributions. The package remains MIT with these retained
third-party notices; no LIBLINEAR or C++ runtime is linked.

## Joint Crammer-Singer LinearSVC

`sklearn_linear_svm` translates sklearn 1.6.1 bundled LIBLINEAR `linear.cpp`
Solver_MCSVM_CS: class-index shrinking, sorted block subproblems, coefficient
updates, seeded row permutations and shrinking/stopping tolerances. The
wrapper's grouping, class costs and binary coefficient collapse follow
`svm/_base.py`, `_classes.py` and `_liblinear.pyx`. Existing sklearn BSD and
LIBLINEAR notices in `LICENSES/` apply. Dense/CSR integration, safe joint
iteration metadata, optional original-row alpha storage, certificate replay
and tests are native MIT contributions. No LIBLINEAR/C++ runtime is linked.

## L1-regularized squared-hinge LinearSVC

`sklearn_linear_svm` translates sklearn 1.6.1 bundled LIBLINEAR `linear.cpp`
solve_l1r_l2_svc: signed column-node traversal, coordinate Newton directions,
line search, active-feature shrinking and relative subgradient-sum stopping.
Existing sklearn BSD and LIBLINEAR notices in `LICENSES/` apply. The existing
MT19937/Lemire shuffle and seed bridge are reused. Typed penalty selection,
owned dense/CSR transpose storage, refit integration, minimum-norm subgradient
diagnostics and tests are native MIT contributions; no C++ runtime is linked.

## CSR SGDOneClassSVM

`sklearn_sgd_one_class` extends its existing sklearn 1.6.1 translations of
`linear_model/_stochastic_gradient.py`, `_base.py` (make_dataset), `_sgd_fast.pyx.tp`,
`utils/_weight_vector.pyx.tp` and `_seq_dataset.pyx.tp` to stored CSR entries,
including make_dataset's .01 sparse intercept decay, averaging, shuffling and
mixed streaming/warm-start behavior. Existing sklearn BSD and NumPy-compatible
RNG notices remain in `LICENSES/`. Typed CSR overloads, validation, owned input
handling, memory checks and test integration are native MIT contributions.

## Weighted C-SVC and multiclass decision contracts

`sklearn_svm` translates sklearn 1.6.1 bundled LIBSVM `svm.cpp` C-SVC second-
order working-set selection, float Q rounding, unequal-capacity pair updates
and calculate_rho. The solver now also translates Solver::do_shrinking,
be_shrunk, reconstruct_gradient and active_set index recovery. Full working
arrays retain float-rounded Q values and omit the Source cache-budget layer.
Sample/class costs, fitted dual/support layout and binary sign conventions
follow `svm/_base.py`, `_classes.py` and LIBSVM's train grouping; OVR confidence
scores follow `utils/multiclass.py`. Existing LIBSVM and sklearn BSD notices
remain in `LICENSES/`. Typed weight APIs, original support mapping, native
counter/KKT diagnostics, dispatch integration and tests are MIT contributions.

## CSR C-SVC and shared LIBSVM sparse helpers

`sklearn_svm` adds sklearn 1.6.1 `svm/_base.py` and bundled sparse LIBSVM
contracts for CSR fitting, gamma scale, raw-node kernels, support storage,
query conversions and sparse linear coefficient algebra. Existing sklearn
and LIBSVM BSD notices remain in `LICENSES/`. `sklearn_libsvm_sparse` factors
the previously attributed sorting/gather/raw-kernel implementation out of
sklearn_kernel_svm without changing regression contracts; sorting preserves
the tested SciPy wheel's std::sort tie convention through existing native MIT
code. Typed storage adapters, owned inputs, canonical sparse coefficient
assembly, refit integration and validation are native MIT contributions.

## Precomputed C-SVC matrices and query indexing

`sklearn_svm` follows sklearn 1.6.1 `svm/_base.py`, `_libsvm.pyx`, bundled
LIBSVM `svm.cpp` and `libsvm_helper.c` for dense precomputed shape checks,
row-oriented kernel access, unused gamma, empty support-vector storage and
compressed support-index prediction after zero-weight filtering. Existing
sklearn and LIBSVM BSD notices in `LICENSES/` apply. Typed storage/refit
integration, original-row diagnostic replay, explicit behavior notes and
comparison fixtures are native MIT contributions.


## CSR NuSVC

`sklearn_nu_classification` extends the translated LIBSVM Solver_NU path to
owned CSR nodes using the shared `sklearn_libsvm_sparse` helpers, attributed
above to sklearn 1.6.1, bundled LIBSVM and SciPy CSR sorting behavior. Sparse
gamma scaling follows `svm/_base.py`; sparse query kernels retain raw duplicate
node semantics. Typed storage adapters, sparse coefficient assembly, refit
management and validation harnesses are MIT contributions. Existing BSD notices
in `LICENSES/` are retained.


NuSVC's asymmetric precomputed path follows bundled LIBSVM
`Kernel::kernel_precomputed`, `SVC_Q::get_Q`, Solver_NU cache updates and
threshold normalization. Native original-row query adapters, storage cleanup
and the expanded validation harness are MIT contributions; the existing
LIBSVM/sklearn BSD notices remain applicable.


## LIBSVM OneClassSVM solver

`sklearn_libsvm_solver` translates sklearn 1.6.1 bundled `svm.cpp` Solver::Solve,
select_working_set, swap_index, do_shrinking, be_shrunk, reconstruct_gradient
and calculate_rho. The OneClassSVM adapter follows solve_one_class's weighted
prefix initialization and ONE_CLASS_Q float cache, double diagonal and
precomputed row indexing. Existing LIBSVM/sklearn BSD notices remain in
`LICENSES/`. Dense/CSR typed adapters, diagnostics and validation harnesses
are MIT contributions. SVR/NuSVR retain their separately attributed optimizer.


## LIBSVM epsilon-SVR adapter

`sklearn_kernel_svm` now follows bundled LIBSVM solve_epsilon_svr and SVR_Q:
two signed copies, zero initial duals, epsilon +/- target linear terms,
sample-specific C*weight boxes, unsigned float kernel rounding followed by
sign application, double diagonals and alpha-plus-minus reconstruction. It
uses the attributed shared Solver port. Native typed adapters, canonical
signed-dual diagnostics, weighted score forwarding and tests are MIT
contributions. Existing sklearn/LIBSVM BSD notices remain in `LICENSES/`.


## LIBSVM NuSVR Solver_NU adapter

`sklearn_libsvm_solver::libsvm_solve_nu` translates the bundled Solver_NU
selection, four-bound shrinking, gradient reconstruction and two threshold
calculations. `sklearn_kernel_svm` follows solve_nu_svr's weighted mirrored
prefix, signed target terms, SVR_Q mapping and unscaled signed-dual output.
Native diagnostic storage, clipped/signed threshold fields and tests are MIT
contributions. Existing sklearn/LIBSVM BSD notices remain in `LICENSES/`.

Small-width dense training diagonals also follow the installed SciPy BLAS
scalar ddot behavior used by sklearn/utils/_cython_blas.pyx. The implementation
uses standard IEEE fused accumulation; no external BLAS runtime dependency is
introduced. Backend-specific numerical validation is recorded in COVERAGE.md.


### Passive-aggressive warm fitting and parameter clones

Warm-fit state transitions follow scikit-learn 1.6.1's
`linear_model/_passive_aggressive.py` and `_stochastic_gradient.py`;
average finalization follows `utils/_weight_vector.pyx.tp` (DAXPY then DSCAL).
The installed Source BLAS uses fused multiply-add for DAXPY, reproduced using
Fortran `ieee_fma`. The original scikit-learn BSD-3-Clause attribution and
license above apply. Native typed clone/search adapters and validation harnesses
are original MIT code. No additional third-party repository was imported.


### Passive-aggressive validation-based early stopping

The validation split/callback contracts follow scikit-learn 1.6.1
`linear_model/_stochastic_gradient.py` and `_sgd_fast.pyx.tp`; seeded holdouts use
the existing Fortran translations of `model_selection/_split.py` and its
approximate-mode class allocation. Standard coefficients, score-based patience,
training-row exclusion and public sample-clock behavior retain the original
scikit-learn BSD-3-Clause attribution above. Native validation-mask diagnostics,
typed clone/search adapters and test harnesses are original MIT code.


### Perceptron controls through the shared SGD engine

`sklearn_perceptron.f90` follows scikit-learn 1.6.1
`linear_model/_perceptron.py`: fixed loss='perceptron' and learning_rate='constant'
forwarded to BaseSGDClassifier. Existing translations of `_stochastic_gradient.py`,
`_sgd_fast.pyx.tp`, `_weight_vector.pyx.tp`, `_seq_dataset.pyx.tp` and model-selection
splits supply training and stopping semantics. The scikit-learn BSD-3-Clause
license and attribution above apply. Native typed storage, scalar initializer
adapters, parameter-only clones, wrapper/search adapters and harnesses are MIT.
No additional external repository was imported.


### Signed SGD and Perceptron training weights

Signed sample/class products and validation sample masks follow scikit-learn
1.6.1 `linear_model/_stochastic_gradient.py`, `_sgd_fast.pyx.tp` and the
`_perceptron.py` wrapper. Classifier validation callbacks use the existing
translated accuracy metric, attributed above to sklearn/NumPy/OpenBLAS.
Regression validation retains the translated weighted R2 metric. The existing
scikit-learn BSD-3-Clause attribution applies; native finite-input diagnostics
and test/typed adapter integration are MIT code.


### Averaged SGD classifier intercept publication

Standard/average intercept continuation follows scikit-learn 1.6.1
`linear_model/_stochastic_gradient.py` (`fit_binary`, `_fit_binary`,
`_fit_multiclass`) and `_sgd_fast.pyx.tp` average-intercept updates. Source binary
scalar retention and multiclass writes through prior averaged publication are
reproduced. Existing scikit-learn BSD-3-Clause license/attribution applies.
The private native publication flag, owned-buffer adapter and test harnesses
are original MIT integration code.


### SGD averaging-control buffer lifecycle

Threshold changes, average=False transitions, retained private arrays across
unaveraged full fits, and standard/average publication follow scikit-learn 1.6.1
`linear_model/_stochastic_gradient.py`, `_sgd_fast.pyx.tp` and
`utils/_weight_vector.pyx.tp`. Regression scalar retention, binary scalar
publication and multiclass shared intercept arrays retain Source behavior.
Existing scikit-learn BSD-3-Clause attribution applies. Native owned-buffer
origin bookkeeping, layout guards and harnesses are MIT integration code.


Signed discrete Naive Bayes updates and log-count normalization follow installed
scikit-learn 1.6.1 naive_bayes.py (_BaseDiscreteNB, MultinomialNB, BernoulliNB,
ComplementNB), with its BSD-3-Clause notice retained in LICENSES/scikit-learn-COPYING.
Weighted accuracy follows sklearn's classifier/metric contracts. Native finite
counter guards, quiet IEEE integration and Fortran test/example interfaces remain
part of this MIT-licensed package.


CategoricalNB signed batch updates follow scikit-learn 1.6.1 naive_bayes.py,
including weighted NumPy bincount and class-indicator reduction behavior.
The pairwise sum order follows NumPy 2.2.6 loops_utils.h.src; existing sklearn
and NumPy BSD notices/licenses are retained. Native finite-count guards, quiet
IEEE composition and owned table/example interfaces remain MIT integration.


GaussianNB signed moments and near-zero/zero-total update behavior follow
scikit-learn 1.6.1 naive_bayes.py and its Chan-Golub-LeVeque online moment merge.
NumPy 2.2.6 axis/pairwise reduction ordering retains existing NumPy BSD notices.
Native range guards, quiet IEEE adapters and owned Fortran API integration remain
MIT; the retained sklearn BSD license is in LICENSES/scikit-learn-COPYING.

Histogram gradient boosting interaction constraints follow scikit-learn 1.6.1
`BaseHistGradientBoosting._check_interaction_cst` in
`sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py` and
`TreeGrower._compute_interactions` in the adjacent `grower.py`. The existing
scikit-learn BSD-3-Clause attribution and license above apply to these
translations. Native group indices are one-based.

Histogram max_features sampling follows scikit-learn 1.6.1
`ensemble/_hist_gradient_boosting/splitting.pyx` and `gradient_boosting.py`
under the retained BSD-3-Clause notice above. The native PCG64 and scalar
uint32 SeedSequence translation follows NumPy v2.2.6:
https://github.com/numpy/numpy/blob/v2.2.6/numpy/random/src/pcg64/pcg64.h
https://github.com/numpy/numpy/blob/v2.2.6/numpy/random/bit_generator.pyx
The MIT notices are retained in LICENSES/numpy-PCG64-LICENSE.md and
LICENSES/numpy-SEEDSEQUENCE-LICENSE.md (Melissa O'Neill, Robert Kern, and
NumPy Developers). Boolean Fisher-Yates shuffle and rejection-mask intervals
follow NumPy `_generator.pyx` and `src/distributions/distributions.c`, covered
by the existing NumPy BSD/NCSA notices. The package license remains MIT.

The integer-only feature-set helper in `src/sklearn_feature_sets.f90` adapts
CPython 3.13.3 `Objects/setobject.c`, written and maintained by Raymond D.
Hettinger and derived from `Objects/dictobject.c`:
https://github.com/python/cpython/blob/v3.13.3/Objects/setobject.c
Copyright (c) 2001-2024 Python Software Foundation; All Rights Reserved.
The upstream license agreements are retained in LICENSES/cpython-LICENSE.txt.
Summary of changes: translated probing, resizing, insertion, set merging and
set difference to Fortran arrays for nonnegative feature indices only;
removed Python objects, reference counting, callbacks, and runtime locking.
This supplies sklearn interaction-group iteration and seeded feature-mask
ordering without embedding Python. The main project remains MIT licensed;
the retained PSF terms apply to the CPython-derived portions.

Histogram validation holdouts and loss-based early stopping follow
scikit-learn 1.6.1 `BaseHistGradientBoosting.fit`,
`_check_early_stopping_loss` and `_should_stop` in
`sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py`.
The native shuffle/stratified-shuffle splitters now optionally accept and
advance a legacy RNG state, reusing their existing translations of
`model_selection/_split.py` and `utils/extmath.py` class allocation.
The existing scikit-learn BSD-3-Clause notice applies; the package license
remains MIT. Native zero validation_fraction denotes Python None, and a
positive validation_count denotes Python's integer validation_fraction.

Histogram recursive partial dependence follows scikit-learn 1.6.1
`ensemble/_hist_gradient_boosting/_predictor.pyx` `_compute_partial_dependence`,
`gradient_boosting.py` `BaseHistGradientBoosting._compute_partial_dependence_recursion`,
and `inspection/_partial_dependence.py` dispatch and response selection.
The existing scikit-learn BSD-3-Clause attribution applies. Native callbacks
and histogram overloads retain fixed-rank outputs for recorded source binary
reshape failures; those checks are identified separately from public-API
comparisons. The package license remains MIT with retained third-party notices.


Histogram boosting named scorer dispatch, automatic stopping and training-score
subsampling follow scikit-learn 1.6.1 ensemble/_hist_gradient_boosting/
gradient_boosting.py, metrics/_scorer.py and utils/_indexing.py under the retained
BSD-3-Clause terms above. Baseline reductions follow NumPy 2.2.6 contiguous
float64 pairwise summation under the retained NumPy BSD terms. These adaptations
are native Fortran implementations; project code remains MIT licensed.


Categorical histogram binning, ordinal preprocessing, category-set split scans,
bitset prediction and grower/predictor partition handling follow scikit-learn
1.6.1 ensemble/_hist_gradient_boosting/{binning.py,_binning.pyx,splitting.pyx,
grower.py,_predictor.pyx,gradient_boosting.py} and the numeric OrdinalEncoder
contract under the retained BSD-3-Clause terms. The native implementation calls
the platform C qsort with the reference category comparator and retains the
reference's one-category/missing predictor bitset behavior. No third-party
repository is imported by this increment; project code remains MIT licensed.


Histogram estimator Pipeline/CV/search integration follows scikit-learn 1.6.1
base.py clone contracts, pipeline.py and model_selection/{_validation.py,
_search.py}. The typed dispatch, nullable parameter representation and
parameter-only histogram copying are original native MIT adapter code. Existing
BSD-3-Clause algorithm attribution and the main MIT package license remain.


The dense positive-definite sample generator follows scikit-learn 1.6.1
`datasets/_samples_generator.py::make_spd_matrix`, retained under the existing
BSD-3-Clause notice. Its native interface and RNG adapters are MIT contributions.
It reuses the existing SciFort-derived Jacobi SVD in sklearn_nystroem_svd;
SciFort's copyright and LICENSES/scifort-linalg-LICENSE.md remain applicable.
No additional upstream source or runtime dependency is imported by this change.


SVMlight/libsvm dataset parsing and writing follow scikit-learn 1.6.1
`datasets/_svmlight_format_io.py` and `_svmlight_format_fast.pyx`, under the
existing BSD-3-Clause notice. Native owned result types, real64 text adapters
and Fortran I/O are MIT contributions. Short-list label sorting adapts
count_run/binarysort from CPython 3.13.3 `Objects/listobject.c` (PSF license):
https://github.com/python/cpython/blob/v3.13.3/Objects/listobject.c.
The existing LICENSES/cpython-LICENSE.txt retains the PSF terms and notices.
No new runtime dependency or extension algorithm is imported.


Boosting bases in multiclass reductions follow scikit-learn 1.6.1
`multiclass.py` OVR/OVO/output-code and `base.py` clone contracts, under the
existing BSD-3-Clause attribution. The typed dispatch, dense child validation
and integration adapters are original MIT contributions. Existing histogram
and classic boosting notices apply; no new dependency or extension algorithm
is imported by this increment.


Boosting independent-output and chain adapters follow scikit-learn 1.6.1
`multioutput.py`, `utils/_response.py` and `model_selection/_validation.py`
under the existing BSD-3-Clause notice. Native typed dispatch, child-validation
layering and constructor-copy integration are original MIT contributions.
Existing classic/histogram boosting attribution applies. No new third-party
source repository, runtime dependency or extension algorithm is imported.


Boosting calibration adapters follow scikit-learn 1.6.1 `calibration.py`,
`utils/_response.py`, `model_selection/_validation.py` and `base.py`, under the
existing BSD-3-Clause attribution in LICENSES/scikit-learn-COPYING. Native typed
dispatch, constructor-copy hooks, and child validation adapters are original MIT
contributions. Existing boosting and calibration notices apply; no additional
third-party repository, runtime dependency, or extension algorithm is imported.


Boosting voting/stacking validation and response-shape adapters follow
scikit-learn 1.6.1 `ensemble/_voting.py`, `ensemble/_stacking.py`, `base.py`
and `model_selection/_validation.py`, under the existing BSD-3-Clause notice.
Native dense dispatch/shape adapters are original MIT contributions. Existing
boosting attribution applies; no new repository or dependency is imported.


Boosting bagging validation adapters follow scikit-learn 1.6.1
`ensemble/_bagging.py`, `ensemble/_base.py`, `base.py` and existing boosting
implementations under the retained BSD-3-Clause attribution. Native dense child
validation/constructor adapters are original MIT contributions. No additional
third-party repository, dependency or extension algorithm is imported.


Compiled bundled datasets (scikit-learn 1.6.1 datasets/_base.py, its data and
rst descriptions) retain scikit-learn BSD-3-Clause notices in
LICENSES/scikit-learn-COPYING and original authors/citations in data/sklearn_toy.
Native output/ownership adapters and table generator are MIT contributions.
Numeric data/metadata are encoded in src/sklearn_toy_data.f90 without changing
source values; diabetes scaling, digit filtering and image reshaping are native
loader options. No Python runtime or external data path is required.

The four UCI data assets (Iris: R. A. Fisher; Wine: S. Aeberhard/M. Forina;
Wisconsin Diagnostic Breast Cancer: W. Wolberg/O. Mangasarian/N. Street/W. Street;
Optical Handwritten Digits: E. Alpaydin/C. Kaynak, using sklearn's test subset)
retain CC BY 4.0 data terms. Full citations/DOIs/source URLs and modifications
are documented in data/sklearn_toy/README.md. LICENSES/CC-BY-4.0.txt retains the
license text. Diabetes/LARS credits B. Efron, T. Hastie, I. Johnstone and
R. Tibshirani; Linnerud credits M. Tenenhaus, with full source descriptions
preserved. These data notices do not relicense the native MIT loader code.


Folder load_files behavior follows scikit-learn 1.6.1 datasets/_base.py under
retained BSD-3-Clause notices. Native owned record/filters, standard UTF-8/ASCII/
Latin-1 decoder, and portable filesystem C interop are original MIT contributions.
The existing NumPy-compatible legacy RNG notices apply to seeded shuffling.
Python codecs are executed only by independent validation; no Python codec
implementation or additional runtime dependency is imported. Dataset contents
are caller-provided and are not bundled by this loader.


load_files codec normalization and alias names follow CPython 3.13.3
encodings/__init__.py and encodings/aliases.py; the existing PSF notice in
LICENSES/cpython-LICENSE.txt is retained. Native typed lookup and byte decoding
remain original MIT contributions. Python is not a runtime dependency.


load_files Windows-1252 mapping/aliases and UTF-16/UTF-32 contracts follow
CPython 3.13.3 encodings/cp1252.py, UTF-16/32 codec modules and actual codec
execution. Existing LICENSES/cpython-LICENSE.txt PSF terms/notices are retained.
Native scalar decoding, owned UTF-8 output and Fortran endian/unit adapters
are original MIT contributions. No Python codec code or runtime is linked.


Threshold/boosting workflow contracts and validation fixtures refer to
scikit-learn 1.6.1 model_selection/_classification_threshold.py, ensemble/_gb.py,
ensemble/_hist_gradient_boosting/gradient_boosting.py, metrics/_scorer.py and
utils/_response.py. Existing scikit-learn BSD-3-Clause attribution and
LICENSES/scikit-learn-COPYING apply. Native integration and independent test
harness additions remain MIT; no third-party Fortran repository is imported.


Typed LabelEncoder workflows follow scikit-learn 1.6.1
preprocessing/_label.py, utils/_encode.py and utils/validation.py. Existing
BSD-3-Clause attribution and LICENSES/scikit-learn-COPYING are retained. Native
typed storage, merge sorting, binary search and independent validation harness
are MIT contributions. No external Fortran implementation is imported.


StratifiedGroupKFold: src/sklearn_group_stratification.f90 translates
scikit-learn 1.6.1 model_selection/_split.py, by the scikit-learn developers.
Existing BSD-3-Clause terms in LICENSES/scikit-learn-COPYING are retained.
The source explicitly attributes its original heuristic to Jakub Wasikowski:
https://www.kaggle.com/jakubwasikowski/stratified-group-k-fold-cross-validation
and identifies that implementation as subject to Apache License 2.0.
The Apache terms are retained in LICENSES/Apache-2.0.txt, obtained from
https://www.apache.org/licenses/LICENSE-2.0.txt. The derived heuristic retains
those terms; the project license remains MIT with third-party terms preserved.
Modifications by fscikit-learn contributors (2026): Fortran typed split API,
stable merge ordering, explicit reduction order, one-based owned indices and
warning-flag adapter. Independent integration and validation additions are MIT.
No other algorithm from the referenced kernel or repository is imported.


GroupKFold shuffled unique-group partitioning and unshuffled count-order
contracts follow scikit-learn 1.6.1 model_selection/_split.py (BSD-3-Clause,
LICENSES/scikit-learn-COPYING). The existing NumPy-compatible ordering helper
is reused without changes; its Intel x86-simd-sort BSD and Microsoft STL
Apache-2.0 WITH LLVM-exception notices remain in LICENSES/x86-simd-sort-BSD
and LICENSES/Microsoft-STL-* as documented above. Existing NumPy RNG notices
also remain. Native splitter integration and independent validation are MIT.


KFold/StratifiedKFold ordered-index, class-order, warning and seeded shuffle
contracts follow scikit-learn 1.6.1 model_selection/_split.py (scikit-learn
developers, BSD-3-Clause; LICENSES/scikit-learn-COPYING retained). Shuffled
paths reuse existing repeated splitters and the existing NumPy RandomState
compatibility implementation; its NumPy RNG licenses/notices remain. Native
interface integration and independent validation additions remain MIT.


train_test_split size controls, index ordering and shared shuffle/stratified
allocation contracts follow scikit-learn 1.6.1 model_selection/_split.py and
utils/extmath.py (BSD-3-Clause, LICENSES/scikit-learn-COPYING). Native typed
size arguments and index-return adapters are MIT integration contributions.
Existing NumPy RandomState/MT19937 attribution and licenses are retained;
no additional third-party implementation or runtime dependency is imported.


sample_without_replacement: src/sklearn_random.f90 translates scikit-learn
1.6.1 utils/_random.pyx and utils/random.py. Authors: the scikit-learn
developers; BSD-3-Clause terms are retained in LICENSES/scikit-learn-COPYING.
The source credits Python core random.sample for tracking/pool algorithms,
and Robert Kern for the reservoir implementation at
http://mail.scipy.org/pipermail/numpy-discussion/2010-December/054289.html.
Those credits are retained; existing Python license notices are available in
LICENSES/Python-3.13.3-LICENSE. The existing NumPy MT19937/RandomState license
notices remain. Native open-addressed storage, typed seed/state dispatch and
independent integration/validation are MIT contributions. No external Fortran
repository or additional runtime dependency is imported.


Int64 sampling bounded draws follow NumPy 2.2.6
numpy/random/src/distributions/distributions.c (masked random_bounded_uint64)
and numpy/random/src/mt19937/mt19937.h (word composition). Existing notices in
LICENSES/numpy-DISTRIBUTIONS-LICENSE.md and numpy-MT19937-LICENSE.md apply.
Pinned source URLs/hashes are in validation/sampling64_numpy_sources.json.
The Fortran typed adapters and XOR-folded membership storage are original
MIT contributions; sampling algorithms retain sklearn BSD attribution.
No C source is linked or required at runtime. The explicit-int64 RandomState
subclass exists only in reference validation to identify the Windows default
randint-width difference without modifying the reference installation.


weighted_mode: src/sklearn_extmath.f90 translates scikit-learn 1.6.1
utils/extmath.py, by the scikit-learn developers (BSD-3-Clause,
LICENSES/scikit-learn-COPYING retained). Source describes weighted_mode as
an extension of scipy.stats.mode; no additional SciPy implementation is
imported here. Native rank/result/broadcast adapters and exact integer
grouping are MIT contributions. Existing quiet IEEE/pairwise-reduction and
label-encoding helper notices remain. No new runtime dependency is added.


### Public randomized range finder

The public randomized_range_finder and core range entry points follow
scikit-learn 1.6.1 utils/extmath.py, retained under BSD-3-Clause in
LICENSES/scikit-learn-COPYING. Source cites Halko, Martinsson and Tropp (2009),
Finding structure with randomness, algorithm 4.3; and Szlam et al. (2014),
An implementation of a randomized algorithm for principal component analysis.
Native dense/CSR storage adapters are MIT contributions. Existing native
pivoted LU, Householder QR and attributed NumPy-compatible RNG are reused;
no new SciPy source or runtime dependency is incorporated. The range path
retains LAPACK's identity-reflector convention for already triangular columns;
existing randomized SVD calls preserve their previous QR behavior.


### Public randomized SVD

sklearn_randomized_svd and its opt-in public backend contract follow
scikit-learn 1.6.1 utils/extmath.py randomized_svd and svd_flip, including
iteration/transpose routing, sign decisions and RNG draw order. Source is
BSD-3-Clause; LICENSES/scikit-learn-COPYING and the existing randomized range
finder research citations apply. Native typed results, scalar/state RNG
wrappers, Jacobi reduced SVD orientation and orthonormal null completions are
MIT contributions. Existing attributed native LU/QR and NumPy-compatible RNG
are reused. No additional SciPy/LAPACK source or runtime is incorporated.


### safe_sparse_dot and CSR multiplication

sklearn_sparse_dot follows scikit-learn 1.6.1 utils/extmath.py safe_sparse_dot
and its dense tensor contraction/sparse routing contract (BSD-3-Clause;
LICENSES/scikit-learn-COPYING). The symbolic CSR product bound and linked
accumulation/output order adapt SciPy 1.15.3 sparse/sparsetools/csr.h
csr_matmat_maxnnz and csr_matmat (BSD-3-Clause). Its exact license/copyright
is retained in LICENSES/scipy-sparsetools-BSD. Source credits Randolph E.
Bank and Craig C. Douglas, Sparse Matrix Multiplication Package (SMMP).
Source URL/revision/SHA256 and license SHA256 are pinned in
validation/safe_sparse_dot_scipy_sources.json. The validation helper fetches
missing reference headers into ignored results and verifies the hash; these
headers are development references, not build/runtime dependencies.
Native rank/output adapters, quiet IEEE FMA handling and tests are MIT
contributions. No SciPy/BLAS runtime or additional C++ code is linked.


### Learned text CSR and shared analyzers

The expanded CountVectorizer, TfidfVectorizer and TfidfTransformer contracts
follow sklearn 1.6.1 feature_extraction/text.py: analyzer routing, n-grams,
stop-word filtering, DF/term-frequency pruning, vocabulary remapping/storage
order, stored-entry IDF, sparse logarithmic weighting and normalization/state
behavior. Retained BSD terms: LICENSES/scikit-learn-COPYING. Existing attributed
HashingVectorizer analyzers and English stop words are reused. Dynamic class
sorting uses the existing typed LabelEncoder helper; finite ordering uses the
existing NumPy/x86-simd-sort helper under its retained Intel BSD and Microsoft
STL Apache/LLVM notices. No additional external source or runtime is imported.
Native character/exact-string and dense/CSR adapters are MIT contributions.


### Fixed vocabulary and inverse text APIs

The fixed vocabulary and inverse transformation contracts follow sklearn
1.6.1 feature_extraction/text.py _validate_vocabulary, _check_vocabulary,
CountVectorizer fixed fitting/transform and inverse_transform (BSD-3-Clause;
LICENSES/scikit-learn-COPYING). Native set/clear configuration adapters, copied
mapping arrays and sorted lookup cache reuse the attributed typed string label
encoder. Sparse inverse retains the SciPy nonzero-entry ordering observed by
Source. Trailing NUL removal follows Source's NumPy Unicode-array conversion;
exact getters preserve original labels. Existing upstream notices apply; no
additional external source/runtime is incorporated. Native adapters are MIT.


### Unicode 15.1 shared text analysis

The shared analyzers follow sklearn 1.6.1 text.py Unicode preprocessing,
word/character n-gram and stop-word contracts (retained sklearn BSD notice).
Generated word/space/lowercase data follow Python 3.13.3 Unicode 15.1 behavior.
Cased and Case_Ignorable properties come from Unicode 15.1
DerivedCoreProperties.txt; SpecialCasing.txt and CPython v3.13.3 unicodeobject.c
are pinned development references for contextual mappings. Data copyright
(c) 2023 Unicode, Inc.; retained Unicode License V3 is in
LICENSES/Unicode-15.1-LICENSE.txt. Python terms remain in
LICENSES/Python-3.13.3-LICENSE; the additional CNRI/Secret Labs/Fredrik Lundh
notice from unicodeobject.c is in LICENSES/CPython-unicode-NOTICE.txt.
Source revisions/URLs/SHA256 and canonical license SHA256 are recorded in
validation/unicode_text_sources.json. Missing development references are
fetched with hash verification into ignored results. Generated Fortran tables
are committed; no reference C code, Python or Unicode runtime is linked.
Native UTF-8 decoding/encoding, lookup/context mechanics and adapters are MIT.


Text accent stripping data and contracts

The strip_accents_unicode/strip_accents_ascii APIs follow sklearn 1.6.1
feature_extraction/text.py, covered by LICENSES/scikit-learn-COPYING.
The generated sklearn_accent_tables.f90 contains behavior-derived Unicode
15.1 NFKD mappings with nonzero combining classes removed, using Python
3.13.3 unicodedata. UnicodeData.txt and NormalizationTest.txt are pinned
with raw SHA256 in validation/unicode_text_sources.json and used as
validation references. Existing LICENSES/Unicode-15.1-LICENSE.txt,
LICENSES/Python-3.13.3-LICENSE and LICENSES/CPython-unicode-NOTICE.txt retain
the upstream terms. Native Fortran mechanics and storage adapters are MIT
contributions. No upstream code or data notice is replaced by project MIT.


Public norm and softmax utilities

sklearn_numeric_extmath.f90 follows the real64 contracts of row_norms,
squared_norm and softmax in scikit-learn 1.6.1 utils/extmath.py, including
CSR stored-entry norms from utils/sparsefuncs_fast.pyx. The Source code is
covered by the retained LICENSES/scikit-learn-COPYING. Native rank/storage
adapters, FMA reduction and quiet IEEE-state handling are MIT contributions.
The existing attributed NumPy-order reduction helper is reused for softmax.
No new vendored code or runtime dependency is introduced.


Public stable_cumsum

sklearn_cumulative.f90 follows sklearn 1.6.1 utils/extmath.py stable_cumsum
(BSD-3-Clause, retained LICENSES/scikit-learn-COPYING). It reuses the existing
attributed NumPy pairwise-sum helper from sklearn_boosting_loss, with default
NumPy 2.2.6 reduction-buffer ordering. The NumPy terms remain in
LICENSES/numpy-COPYING and the existing numerical-reduction notices. Native
rank/dtype adapters, owned outputs, warning flag and IEEE-state preservation
are MIT contributions. No additional runtime dependency or vendored source.


Public fast_logdet and internal LU control

The public fast_logdet adapter follows sklearn 1.6.1 utils/extmath.py,
covered by LICENSES/scikit-learn-COPYING. sklearn_logdet_core.f90 translates
left-looking GETF2/recursive GETRF and SSE2 IDAMAX max/find controls from
OpenBLAS v0.3.29 lapack/getf2/getf2_k.c, lapack/getrf/getrf_single.c and
kernel/x86_64/iamax_sse2.S. These credit Copyright 2009, 2010 The University
of Texas at Austin, All rights reserved. Their full BSD-2-Clause notice is
retained unchanged in LICENSES/OpenBLAS-level3-BSD; the OpenBLAS project
notice is in LICENSES/OpenBLAS-LICENSE. Source/control references, including
architecture kernel configuration and the parallel GETRF development reference,
are pinned by raw SHA256 in validation/fast_logdet_sources.json. The retained
license header is verified canonically. No C/assembly runtime is added.
Changes: portable Fortran storage/control, independent rounded products and
reductions, explicit IEEE-state preservation, wrapper and factor evidence entry.
Original native adapters and validation/certificate machinery are MIT
contributions; upstream terms continue to apply to translated controls.
The NumPy ILP64 DLL factor oracle is development-only and is not redistributed
or required by the fpm package.


Public svd_flip and density utilities

sklearn_numeric_extmath.f90 additionally follows svd_flip and density in
sklearn 1.6.1 utils/extmath.py (BSD-3-Clause). The retained source license is
LICENSES/scikit-learn-COPYING. Native optional-factor/subroutine, numeric dtype,
rank/CSR storage and quiet IEEE-state adapters are MIT contributions. No new
vendored code or runtime dependency is added.


Public cartesian utility

sklearn_cartesian.f90 follows sklearn 1.6.1 utils/extmath.py cartesian,
covered by LICENSES/scikit-learn-COPYING. Original Fortran ragged-axis storage,
numeric promotion/casting dispatch, streamed coordinate generation, owned/
supplied-buffer adapters and IEEE-state preservation are MIT contributions.
No additional upstream code or runtime is vendored. NumPy 2.2.6 provides the
local development-only promotion/cast/order oracle.


Public safe_sqr (2026-11-29)

The safe_sqr contract follows scikit-learn 1.6.1 utils/extmath.py and its
validation behavior, under the retained BSD-3-Clause scikit-learn license
(LICENSES/scikit-learn-COPYING). Native typed owned/in-place adapters, modular
integer convolution and IEEE-state preservation are original MIT contributions.
NumPy 2.2.6 and SciPy 1.15.3 are development reference oracles, not runtime
dependencies; no new upstream source is vendored.


Public make_nonnegative (2026-11-29)

The make_nonnegative contract follows scikit-learn 1.6.1 utils/extmath.py,
under the retained BSD-3-Clause license (LICENSES/scikit-learn-COPYING).
SciPy 1.15.3 CSR minimum/canonicalization and NumPy 2.2.6 numeric operations
are development reference oracles. The module reuses the existing native
CSR sorter; no new upstream source is vendored. Native typed output-argument
and promotion adapters, modular integer addition and IEEE-state handling are
original MIT contributions. No Python/SciPy runtime dependency is introduced.


Public CSR moments (2026-11-29)

mean_variance_axis and incr_mean_variance_axis follow scikit-learn 1.6.1
utils/sparsefuncs.py and utils/sparsefuncs_fast.pyx under retained BSD-3-Clause
terms (LICENSES/scikit-learn-COPYING). Source credits the corrected two-pass
and incremental variance methods of T. Chan, G. Golub and R. LeVeque,
Algorithms for computing the sample variance: recommendations, The American
Statistician 37(3), 242-247 (1983). Native CSR axis, scalar/count, owned-output,
implicit-weight and IEEE-state adapters are original MIT contributions. The
existing native NumPy reduction helper is reused with its retained notices.
NumPy/SciPy/sklearn are development oracles, not new runtime dependencies.


Public CSR extrema and scaling (2026-11-29)

min_max_axis and the general/CSR row/column scaling names follow scikit-learn
1.6.1 utils/sparsefuncs.py and utils/fixes.py under retained BSD-3-Clause terms
(LICENSES/scikit-learn-COPYING). Reduction and canonicalization behavior follows
SciPy 1.15.3 sparse/_data.py, _compressed.py, _csr.py, _csc.py and _coo.py; its
retained terms are LICENSES/scipy-COPYING and LICENSES/scipy-sparsetools-BSD.
The implementation reuses existing native CSR sort helpers, with original MIT
axis/storage adapters, direct factor loops and IEEE-state isolation. No new
upstream source is vendored or runtime dependency introduced. NumPy/SciPy are
development reference oracles; existing NumPy notices remain applicable.


Public CSR count_nonzero and reference dot order (2026-11-29)

count_nonzero follows scikit-learn 1.6.1 utils/sparsefuncs.py under retained
BSD-3-Clause terms (LICENSES/scikit-learn-COPYING). Private scalar reconstructions
of double/complex dot order follow OpenBLAS 0.3.29 kernel/x86_64/ddot.c,
ddot_microk_skylakex-2.c, zdot.c, zdot_microk_haswell-2.c and
driver/others/blas_l1_thread.c. Copyright (c) 2014, 2015 The OpenBLAS Project;
level-one partitioning Copyright 2009, 2010 The University of Texas at Austin.
Full retained BSD notices are LICENSES/OpenBLAS-count-dot-BSD. Official source
URLs and SHA256 pins are validation/count_nonzero_sources.json, with ignored
development downloads. No assembly, C++ or BLAS runtime dependency is added.
Native CSR/count operands, owned polymorphic results, typed/broadcast adapters,
modular integer arithmetic, backend controls and IEEE isolation are original
MIT contributions. NumPy/SciPy remain development reference oracles.

Named scorer registry and response dispatch (2026-11-29)

The scorer names, loss signs, averaging defaults, response preference and
positive-label processing follow scikit-learn 1.6.1 metrics/_scorer.py and
utils/_response.py, under BSD-3-Clause (LICENSES/scikit-learn-COPYING).
Metric implementations retain their existing attribution. The owned native
configuration, explicit typed target methods and estimator dispatch integration
are original MIT contributions. No upstream Fortran project is imported;
scikit-learn/NumPy/SciPy remain development validation dependencies only.

Multiclass ROC AUC and named top-k integration (2026-11-29)

Multiclass ROC AUC follows scikit-learn 1.6.1 metrics/_ranking.py and
metrics/_base.py, including Hand-Till one-vs-one pair averaging, one-vs-rest
support weighting and micro ordering. Named scorer bindings follow
metrics/_scorer.py and utils/_response.py. Retained BSD-3-Clause license:
LICENSES/scikit-learn-COPYING. Quiet arithmetic, owned raw-result and typed
Fortran adapters are MIT integration. Existing NumPy reduction attribution
and retained license apply to buffered pairwise averaging.

Multilabel ranking and matrix prediction scoring (2026-11-29)

Multilabel ROC AUC and average precision aggregation follow scikit-learn 1.6.1
metrics/_base.py and metrics/_ranking.py. Named sample scorers and typed matrix
prediction dispatch follow metrics/_scorer.py and classification/regression
metric contracts. BSD-3-Clause retained license: LICENSES/scikit-learn-COPYING.
NumPy reduction attribution and retained LICENSES/numpy-COPYING continue to
apply. The owned raw results, explicit model/target type adapters and quiet
arithmetic integration are original MIT contributions. No new third-party
runtime library or external Fortran repository is added.

Matrix response scorers and multiclass average precision (2026-11-29)

Response selection, fitted-class metadata processing and metric aggregation
follow scikit-learn 1.6.1 metrics/_scorer.py, utils/_response.py,
metrics/_ranking.py, metrics/_base.py, multioutput.py and multiclass.py.
BSD-3-Clause retained license: LICENSES/scikit-learn-COPYING. Existing NumPy
reduction attribution applies. Typed model registries, owned response/raw
arrays and native error/quiet-arithmetic integration are MIT contributions.
No additional runtime dependency or external Fortran repository is imported.

Matrix-target cross-validation follows scikit-learn 1.6.1
model_selection/_validation.py and _split.py, base.py, metrics/_scorer.py,
utils/_response.py, multioutput.py and multiclass.py. Fold cloning, target
encoding, response ordering, default routing and scoring contracts retain the
existing BSD attribution in LICENSES/scikit-learn-COPYING. The typed matrix
registry, callback ABI, response containers and facade integration are original
MIT contributions. No external Fortran implementation is imported.


Matrix learning/validation curves follow scikit-learn 1.6.1
model_selection/_validation.py (learning_curve, validation_curve,
_translate_train_sizes, _incremental_fit_estimator), _split.py, base.py,
multioutput.py, multiclass.py and utils/_metadata_requests.py. Seeded shuffling
uses the existing NumPy legacy RandomState translation. The existing sklearn
and NumPy BSD notices are retained. Typed rank-two overloads, callback ABI,
parameter/base-prototype adapters and native result storage are MIT integration.


Matrix parameter search follows scikit-learn 1.6.1 model_selection/_search.py,
_validation.py, _split.py, base.py and the estimator/scorer source files already
attributed above. Candidate evaluation, score aggregation/ranking, refit
selection and estimator delegation retain the existing scikit-learn BSD notice.
Typed matrix callbacks, external base prototypes, explicit owned response
containers and Fortran facade adapters are original MIT integration.


Matrix permutation significance tests follow scikit-learn 1.6.1
model_selection/_validation.py permutation_test_score, _permutation_test_score
and _shuffle, with existing _split.py and NumPy legacy RandomState translations.
Joint/grouped target shuffling, repeated fit lifecycle and p-value comparisons
retain the existing sklearn/NumPy BSD notices. Typed matrix callback plumbing,
owned result storage and Fortran overloads are original MIT contributions.


Neighbor/dummy matrix adapters follow scikit-learn 1.6.1 neighbors/_base.py,
_classification.py, _regression.py, dummy.py, metrics/_scorer.py,
utils/_response.py and the previously attributed model_selection contracts.
Existing sklearn and NumPy BSD notices remain retained. The native component
implementations are reused; registry, typed response conversion, parameter
mapping and model-selection integration are original MIT contributions.


MLP matrix adapters follow scikit-learn 1.6.1 neural_network/
_multilayer_perceptron.py, _stochastic_optimizers.py, preprocessing/_label.py
and the previously attributed model_selection and scorer contracts. Existing
sklearn and NumPy BSD notices are retained. Constructor-only copies, explicit
Fortran parameter mapping and typed registry integration are original MIT
contributions. Project licensing remains MIT with retained third-party notices.


Covariance precision storage, getters and Gaussian scoring follow sklearn
1.6.1 covariance/_empirical_covariance.py and SciPy linalg.pinvh cutoff
semantics. Existing sklearn BSD attribution is retained. Native owned-array
storage, cache lifecycle and typed Fortran tests are original MIT work; no
additional SciPy source code is imported.


Affinity-propagation preference broadcasting, equal-similarity handling,
functional entry point and update lifecycle follow sklearn 1.6.1
cluster/_affinity_propagation.py. Feature Gram construction follows
metrics/pairwise.py and utils/extmath.py through previously attributed native
NumPy/OpenBLAS accumulation helpers. Perturbations reuse the attributed NumPy
legacy RNG translation. Existing BSD notices remain retained; owned Fortran
result records and typed interfaces are original MIT contributions.


Functional dbscan and mean_shift contracts follow sklearn 1.6.1
cluster/_dbscan.py and cluster/_mean_shift.py. Existing DBSCAN/MeanShift
algorithm translations and BSD attribution remain retained. Fixed owned
result records, dense/CSR generic interfaces and Fortran constructor
disambiguation are original MIT integration.


Functional spectral embedding, normalization/first-vector controls and
Laplacian scaling follow sklearn 1.6.1 manifold/_spectral_embedding.py and
SciPy csgraph Laplacian contracts. Existing sklearn/SciPy attribution and
BSD notices are retained. The native dense eigensolver remains the existing
implementation; typed generic entry points and owned dense/CSR adapters are
original MIT contributions.


Matrix regression Pipeline routing, repeated-fit behavior and weighted score
contracts follow sklearn 1.6.1 pipeline.py and the existing regressor/metric
translations. Constructor-only MLP resets follow the already attributed
model-selection and neural-network contracts. The lower-level typed matrix
regression dispatch and explicit Fortran matrix methods are original MIT
integration. Existing BSD notices remain retained.


Custom metric scorers in src/sklearn_metric_scorers.f90 follow scikit-learn
1.6.1 metrics/_scorer.py (make_scorer, _Scorer) and utils/_response.py:
response-method preference, sign reversal, fitted-class validation, binary
probability extraction/margin orientation and multilabel probability handling.
The typed callback interface, owned parameter storage and native CV/search
integration are original MIT contributions. Existing scikit-learn BSD notices
remain in LICENSES/scikit-learn-COPYING. No external Fortran code is imported.


Matrix classification Pipelines and multilabel ridge classifiers follow
scikit-learn 1.6.1 pipeline.py, linear_model/_ridge.py, preprocessing/_label.py,
utils/class_weight.py, model_selection/_validation.py and utils/_response.py.
This includes LabelBinarizer nonzero-value preservation, multiplicative
balanced class weights, subset accuracy, response metadata, cross-validation
and penalty refitting. Ridge weighted centering additionally follows NumPy
2.2.6 pairwise reduction in loops_utils.h.src; existing NumPy BSD notices are
retained. Typed response records, module boundaries and Pipeline bridges are
original MIT integration. No external Fortran implementation is imported.


Vector MLP model-selection integration follows scikit-learn 1.6.1
neural_network/_multilayer_perceptron.py, model_selection/_validation.py,
metrics/_scorer.py and utils/_response.py, including its solver availability
and response-column conventions. Existing BSD attribution is retained in
LICENSES/scikit-learn-COPYING. The Fortran adapters and validation drivers are
MIT project contributions; no additional external Fortran code was imported.


MLP meta-estimator adapters follow scikit-learn 1.6.1 ensemble/_voting.py,
ensemble/_bagging.py, ensemble/_stacking.py, multioutput.py, compose/_target.py,
model_selection/_classification_threshold.py, feature_selection/_from_model.py
and the previously attributed neural-network and cross-validation sources.
Existing BSD attribution remains in LICENSES/scikit-learn-COPYING. The Fortran
dispatch, clone integration, drivers and tests are MIT project contributions.
No additional third-party Fortran implementation was imported.


SelectFromModel MLP joint and incremental adapters follow scikit-learn 1.6.1
feature_selection/_from_model.py, feature_selection/_base.py,
neural_network/_multilayer_perceptron.py, preprocessing/_label.py and
utils/multiclass.py. This includes prefit copying, partial-fit method
availability, first-call cloning and boolean multilabel training conversion.
Retained BSD attribution remains in LICENSES/scikit-learn-COPYING. The Fortran
adapters, driver and differential tests are MIT project contributions.


The GaussianNB SelectFromModel streaming adapter follows the same sklearn 1.6.1
feature-selection clone contract and naive_bayes.py constructor/update interface.
Existing sklearn BSD notices cover these sources; the Fortran adapter and
additional reference tests are MIT project contributions.


Incremental SelectFromModel discrete naive Bayes, Perceptron and passive
aggressive adapters follow scikit-learn 1.6.1 feature_selection/_from_model.py,
feature_selection/_base.py, naive_bayes.py, preprocessing/_label.py,
linear_model/_stochastic_gradient.py, linear_model/_perceptron.py and
linear_model/_passive_aggressive.py. This includes first-call cloning,
label-binarization counts and post-fit balanced streaming behavior. Existing
BSD attribution is retained in LICENSES/scikit-learn-COPYING. The Fortran
adapters, regression drivers and differential tests are MIT contributions.


Independent multioutput and chain adapters for discrete naive Bayes,
Perceptron and passive aggressive estimators follow scikit-learn 1.6.1
multioutput.py, base.py, naive_bayes.py, linear_model/_perceptron.py,
linear_model/_passive_aggressive.py and linear_model/_stochastic_gradient.py.
Constructor cloning, streaming state, sample-weight routing and response
availability retain the existing sklearn BSD attribution in
LICENSES/scikit-learn-COPYING. The native adapters and added tests are MIT
project contributions; no additional Fortran implementation was imported.


SelfTrainingClassifier expanded native base dispatch and clone/refit lifecycle
follow scikit-learn 1.6.1 semi_supervised/_self_training.py, base.py and the
previously attributed naive Bayes, neural-network, stochastic-gradient,
tree, dummy and boosting classification sources. Probability availability,
quiet IEEE states and source-conditioned warm history tests retain the sklearn
BSD notices in LICENSES/scikit-learn-COPYING. Native adapters, stable cutoff
ranking and added tests are MIT project contributions; no additional Fortran
repository was imported.

CategoricalNB dense dtype conversion and incremental indicator-row encoding adapt
scikit-learn 1.6.1 naive_bayes.py and preprocessing/_label.py. Shared categorical
classifier adapters follow the corresponding voting, bagging, stacking, threshold,
self-training and callback SelectFromModel contracts. Existing scikit-learn BSD
notices remain applicable; original Fortran implementation is MIT licensed.

Categorical MultiOutputClassifier and ClassifierChain adapters follow sklearn
1.6.1 multioutput.py cloning, partial-fit class metadata, probability outputs,
response-method selection and cross-validation contracts. Original native
Fortran dispatch and clone plumbing remain MIT licensed; the existing sklearn
BSD notices in LICENSES/scikit-learn-COPYING remain applicable.


CategoricalNB multiclass reductions follow scikit-learn 1.6.1 multiclass.py,
naive_bayes.py and base.py (BSD-3-Clause; retained in
LICENSES/scikit-learn-COPYING). The native OVR/OVO/output-code dispatch and
constructor-only categorical streaming clones are original MIT Fortran code.


Discrete naive Bayes calibration adapters follow scikit-learn 1.6.1
calibration.py and naive_bayes.py (BSD-3-Clause; retained in
LICENSES/scikit-learn-COPYING). Explicit native categorical and multinomial-
family dispatch, including Bernoulli and complement bases, is MIT integration.


Weighted and incremental multinomial/Bernoulli/complement multiclass reductions
follow scikit-learn 1.6.1 multiclass.py, naive_bayes.py and base.py under the
retained BSD-3-Clause notice in LICENSES/scikit-learn-COPYING. Constructor-only
native polymorphic clones and explicit weight dispatch are MIT integration.

Sparse multiclass adapters follow scikit-learn 1.6.1 multiclass.py and its
base-estimator sparse contracts (BSD-3-Clause; retained in
LICENSES/scikit-learn-COPYING). Borrowed dense/CSR feature views, typed public
overloads and native sparse dispatch are original MIT Fortran integration.

Weighted direct LinearRegression/Ridge multiclass adapters follow scikit-learn
1.6.1 multiclass.py and linear_model/_base.py/_ridge.py under the retained
BSD-3-Clause notice. Explicit dense/CSR weight forwarding and concrete native
backend eligibility checks are original MIT integration.

Independent MultiOutputRegressor and MultiOutputClassifier CSR adapters follow scikit-learn 1.6.1 multioutput.py cloning, per-output classes, streaming and scoring contracts. The original Fortran sparse dispatch and tests are MIT licensed; existing scikit-learn BSD-3-Clause attribution is retained in LICENSES/scikit-learn-COPYING. Native sparse base behavior follows the already attributed linear_model, naive_bayes and neural_network implementations.

RegressorChain and ClassifierChain CSR augmentation follows scikit-learn 1.6.1 multioutput.py and the associated SciPy sparse hstack/LIL-to-CSR storage behavior. Existing sklearn BSD-3-Clause notices remain in LICENSES/scikit-learn-COPYING. Original Fortran owned canonicalization, sparse augmentation, row-selection integration and typed response dispatch are MIT licensed.

Signed MultinomialNB/ComplementNB prediction follows sklearn 1.6.1 naive_bayes.py _BaseDiscreteNB._check_X and model joint-likelihood contracts. Nonnegativity remains a training-count restriction. The original Fortran distinction between training validation and dense/CSR query validation is MIT integration under the existing retained sklearn BSD notices.


The sparse neighbor query helper follows sklearn 1.6.1 neighbors/_base.py, metrics/_pairwise_distances_reduction/_datasets_pair.pyx.tp and the Euclidean/L2 and Manhattan CSR metric kernels in metrics/_dist_metrics.pyx.tp. Existing sklearn BSD-3-Clause notices are retained in LICENSES/scikit-learn-COPYING. Original Fortran owned storage, iterator dispatch and typed result adapters are MIT contributions.

KNeighborsRegressor and KNeighborsClassifier CSR fit/prediction adapters follow sklearn 1.6.1 neighbors/_base.py, _regression.py and _classification.py. Existing sklearn BSD notices remain in LICENSES/scikit-learn-COPYING. Original Fortran sparse feature dispatch, owned target metadata and shared typed aggregation adapters are MIT contributions.

RadiusNeighborsRegressor and RadiusNeighborsClassifier CSR fitting and mixed-storage prediction follow sklearn 1.6.1 neighbors/_base.py, _regression.py and _classification.py. Existing sklearn BSD notices remain in LICENSES/scikit-learn-COPYING. Original Fortran owned sparse storage, graph reduction and typed dispatch adapters are MIT contributions.

Scalar uniform RadiusNeighborsClassMode outlier handling follows sklearn 1.6.1 metrics/_pairwise_distances_reduction/_radius_neighbors_classmode.pyx.tp, including its literal most_frequent parameter dispatch. The existing retained sklearn BSD license applies.

KNeighborsTransformer and RadiusNeighborsTransformer CSR feature fitting and mixed-storage graph queries follow sklearn 1.6.1 neighbors/_graph.py and _base.py. Existing sklearn BSD notices remain in LICENSES/scikit-learn-COPYING. Original Fortran owned CSR storage, graph result construction and explicit identity adapters are MIT contributions.

Stored-entry CSR cosine neighbor reductions follow sklearn 1.6.1 cosine normalization and SciPy sparse multiplication accumulation order. Existing sklearn/SciPy/NumPy notices apply; the original native scalar storage adapters are MIT contributions.

LocalOutlierFactor dense/CSR reachability, ratio means, contamination offsets and novelty dispatch follow scikit-learn 1.6.1 neighbors/_lof.py and _base.py. The retained scikit-learn BSD license applies. Shared NumPy-compatible sums and percentile interpolation retain their existing attribution. Original typed CSR storage, owned result and dispatch adapters are MIT contributions.

LabelPropagation/LabelSpreading CSR feature routes, sparse KNN affinity, hard/soft clamping, iteration tests and disconnected-query NaNs follow scikit-learn 1.6.1 semi_supervised/_label_propagation.py and neighbors/_base.py (BSD-3-Clause). Laplacian degree normalization and COO-to-CSR ordering follow SciPy 1.15.3 sparse/csgraph/_laplacian.py; existing LICENSES/scipy-COPYING and sparse notices apply. Dense diffusion uses the existing NumPy/OpenBLAS-compatible scalar accumulation helpers with their retained BSD notices. Original typed storage, owned features, quiet IEEE and status adapters are MIT contributions.

CSR MiniBatchKMeans fitting/partial updates, sampled initialization, early stopping and reassignment follow scikit-learn 1.6.1 cluster/_kmeans.py, _k_means_minibatch.pyx, _k_means_lloyd.pyx and _k_means_common.pyx. Raw sparse reassignment follows utils/sparsefuncs_fast.pyx assign_rows_csr; candidate distances retain SciPy sparse-product stored-entry order. Existing sklearn/SciPy/NumPy BSD notices apply. Original typed CSR row selection, owned results and streaming adapters remain MIT contributions.

Dense/CSR BisectingKMeans hierarchy, initialization, split selection and prediction follow scikit-learn 1.6.1 cluster/_bisect_k_means.py and the shared _kmeans.py, _k_means_common.pyx, _k_means_lloyd.pyx and _k_means_elkan.pyx kernels. SciPy CSR row storage behavior retains the existing SciPy attribution. Existing BSD notices remain in LICENSES/scikit-learn-COPYING and LICENSES/scipy-COPYING. Original typed storage, recursive sparse subsets and native metadata adapters are MIT contributions.

CSR BIRCH fitting, mixed streaming, last-entry row insertion, CF statistics and clipped Euclidean prediction follow scikit-learn 1.6.1 cluster/_birch.py and metrics/pairwise.py. The existing sklearn BSD notice applies. NumPy 2.2.6 two-lane einsum norms retain the NumPy BSD attribution, including Copyright (c) 2011 Mark Wiebe, University of British Columbia. Existing scalar OpenBLAS-compatible accumulation helpers retain their OpenBLAS BSD notices. Original typed CSR iteration, owned tree and query adapters are MIT contributions.

CSR OPTICS core/radius queries, reachability updates, estimator precomputed diagonals and Xi/DBSCAN extraction follow scikit-learn 1.6.1 cluster/_optics.py, neighbors/_base.py and metrics/pairwise.py. The retained sklearn BSD notice applies. Sparse normalization and stored-entry products retain the existing sklearn/SciPy BSD notices. Shared explicit-diagonal storage follows SciPy 1.15.3 sparse/_compressed.py. Original typed graph overloads, owned sparse subsets and controlled diagnostics are MIT contributions.

OPTICS core-neighbor batching follows scikit-learn 1.6.1 cluster/_optics.py _compute_core_distances_ and utils/_chunking.py get_chunk_n_rows under the retained sklearn BSD notice. Explicit per-call memory configuration and batch/shortfall diagnostics are original MIT Fortran adapters for the Source configuration and warning contracts.

CSR AffinityPropagation fitting, exemplar selection/storage, prediction and retained feature centers follow scikit-learn 1.6.1 cluster/_affinity_propagation.py and metrics/pairwise.py under the retained sklearn BSD notice. Stored-entry transpose/product accumulation follows SciPy sparse CSR multiplication, with existing SciPy BSD attribution. Preference cycling/truncation follows NumPy flat-iterator assignment with retained NumPy BSD attribution. Original typed sparse center containers, owned row extraction and IEEE-state adapters are MIT contributions.

Stored-entry CSR pairwise kernel products follow scikit-learn 1.6.1 metrics/pairwise.py and SciPy 1.15.3 sparse/_compressed.py and sparse/sparsetools/csr.h multiplication traversal. The retained sklearn and SciPy BSD licenses apply. Original native transpose indexing, typed kernel routing and owned dense result integration are MIT contributions.

Mixed CSR/dense pairwise kernel products in either orientation follow scikit-learn 1.6.1 metrics/pairwise.py and SciPy 1.15.3 sparse/_base.py reverse multiplication, sparse/_compressed.py multivector dispatch and sparse/sparsetools/csr.h stored-entry vector accumulation. Existing sklearn/SciPy BSD notices apply. Original typed row views, native mixed-product traversal and quiet IEEE integration remain MIT contributions.

Dense pairwise-kernel row norms and cosine normalization follow scikit-learn 1.6.1 metrics/pairwise.py, preprocessing/_data.py and utils/extmath.py. C-row norm reduction follows NumPy 2.2.6 numpy/_core/src/multiarray/einsum_sumprod.c.src, Copyright (c) 2011 Mark Wiebe, University of British Columbia, under the retained NumPy BSD notice. Named dense self-transpose products reuse the existing OpenBLAS 0.3.29 SkylakeX SYRK scalar reconstruction under its retained BSD notices. Original typed layout/identity dispatch and quiet IEEE integration remain MIT contributions.

Dense missing-value CART and standalone ExtraTree training follows the installed scikit-learn reference tree/_splitter.pyx (best/random search and routing), _partitioner.pyx (missing-tail partition and shifting), _criterion.pyx (missing sums and child statistics), _utils.pyx (_any_isnan_axis0 mask) and _classes.py validation. The retained scikit-learn BSD-3-Clause notice applies. Original typed validation, owned feature/index storage, quiet unordered comparisons and Fortran control adapters remain MIT contributions. Version-specific mask and Poisson child-slice behavior are documented in API.md.

Dense missing-feature random-forest and ExtraTrees fitting, bootstrap/class weighting, OOB and warm validation follow the installed scikit-learn ensemble/_forest.py and tree/_classes.py reference. Component missing routing and version-specific mask behavior retain the tree splitter/partitioner/criterion/_utils BSD attribution above. Original typed forest feature validation, owned component storage and native warm/OOB integration remain MIT contributions.

Unchecked IsolationForest feature validation, null missing-feature-mask component fitting, warm feature selection and path scoring follow scikit-learn ensemble/_iforest.py, ensemble/_bagging.py and tree/_classes.py, with shared tree/_splitter.pyx, _partitioner.pyx and _criterion.pyx behavior. Existing sklearn BSD notices apply. Original typed internal fit/scoring adapters, quiet float32 conversion and finite empty-root identities remain MIT contributions.

RandomTreesEmbedding missing-feature fitting and warm encoder reconstruction follow scikit-learn 1.6.1 ensemble/_forest.py, preprocessing/_encoders.py and the shared ExtraTree missing-value implementation attributed above. Existing sklearn BSD-3-Clause notices apply. Original native feature validation and dense/CSR integration remain MIT contributions.

BernoulliNB vector smoothing follows scikit-learn 1.6.1 naive_bayes.py, including class-count broadcasting before reshaping, single-class expansion and streaming recomputation. Existing sklearn BSD-3-Clause attribution applies. Original typed shape validation, owned Fortran storage and quiet dense/CSR integration remain MIT contributions.

Raw CSR Laplacian kernels follow scikit-learn 1.6.1 metrics/pairwise.py and metrics/_pairwise_fast.pyx sparse Manhattan traversal, with SciPy 1.15.3 sparse/_compressed.py and sparse/sparsetools/csr.h row sorting and duplicate summation. Existing sklearn and SciPy BSD notices in LICENSES remain applicable. The native owned canonical copies, immutable caller contract, typed dispatch and bounded sparse workspace are MIT contributions.

Standalone CART/ExtraTree monotonic split checks, inherited prediction bounds, criterion-specific midpoint calculations and node-value clipping follow scikit-learn 1.6.1 tree/_classes.py, _splitter.pyx, _criterion.pyx and _tree.pyx. Existing sklearn BSD-3-Clause attribution applies. Original typed constraint validation, owned frontier bounds, quiet arithmetic and explicitly documented single-class/empty-median safety contracts remain MIT contributions.

RandomForest/ExtraTrees monotonic component controls, outer missing-mask fitting, first-component query validation, unchecked OOB queries and warm validation timing follow scikit-learn 1.6.1 ensemble/_forest.py and tree/_classes.py. Missing-only split checks and node-clipping priority follow tree/_splitter.pyx and _criterion.pyx. Existing sklearn BSD-3-Clause attribution applies. Original owned Fortran controls and typed internal fit/query adapters remain MIT contributions.

Standalone classifier class-weight expansion follows scikit-learn 1.6.1 tree/_classes.py and utils/class_weight.py, including original-label balancing, per-output products and multiplication after direct sample-weight validation. Existing sklearn BSD-3-Clause attribution applies. Original owned map controls and quiet expanded-weight integration remain MIT contributions.

Public Manhattan distances and the shared Laplacian distance core follow scikit-learn 1.6.1 metrics/pairwise.py and metrics/_pairwise_fast.pyx, with SciPy 1.15.3 sparse CSR conversion, sorting and duplicate summation. Existing sklearn/SciPy BSD notices remain in LICENSES. Original typed dense/CSR overloads, immutable owned inputs, facade integration and IEEE-state preservation are MIT contributions.

Public Euclidean distances follow scikit-learn 1.6.1 metrics/pairwise.py: norm validation, stored-entry CSR row norms, safe products, ordered norm additions, clipping and identity diagonals. Shared products/norm reductions retain the existing sklearn, SciPy, NumPy and OpenBLAS BSD notices, including NumPy einsum attribution to Mark Wiebe (2011, University of British Columbia). The native typed norm-hint adapters, immutable views, facade integration and IEEE-state preservation are MIT contributions.

Public linear_kernel/cosine_similarity and typed CSR result helpers follow scikit-learn 1.6.1 metrics/pairwise.py and preprocessing/_data.py normalization. Sparse result emission follows SciPy 1.15.3 sparse/sparsetools/csr.h csr_matmat traversal and its SMMP attribution to Bank and Douglas, with existing sklearn/SciPy notices (including LICENSES/scipy-sparsetools-BSD) retained. Shared dense products retain the NumPy/OpenBLAS attribution already recorded. Original typed return bindings, compact feature indexing, symbolic capacity checks and owned CSR integration are MIT contributions.

Direct RBF, polynomial and sigmoid kernels follow scikit-learn 1.6.1 metrics/pairwise.py, including direct-function parameter constraints, real polynomial degrees and the Hidden(ndarray) gamma-broadcast route. NumPy 2.2.6 typed unary negation semantics are retained for legacy RBF gamma arrays; existing NumPy BSD notices apply. Shared norm/product helpers retain the sklearn/SciPy/NumPy/OpenBLAS attribution above. SVM model adapters retain the existing integer-power/stable-distance numerical contracts and LIBSVM notices, while dense KernelPCA routes through sklearn-style pairwise dispatch. Original typed parameter adapters, owned views and IEEE preservation are MIT contributions.

FeatureAgglomeration callable pooling, ordered group extraction, default mean accumulation and vector/matrix inverse reconstruction follow scikit-learn 1.6.1 cluster/_feature_agglomeration.py and _agglomerative.py under the retained sklearn BSD-3-Clause notice. Named median and maximum reduction behavior follows NumPy 2.2.6 with its retained BSD notice. Original typed borrowed procedure bindings, owned group buffers, inverse overloads and quiet IEEE integration are MIT contributions.

Batched estimate_bandwidth follows scikit-learn 1.6.1 cluster/_mean_shift.py, neighbors/_base.py and metrics/_pairwise_distances_reduction under the retained sklearn BSD-3-Clause notice. Batch summation reuses the existing NumPy-compatible reduction and its retained attribution. Generic neighbor-product tail accumulation follows OpenBLAS 0.3.28 driver/level3/level3.c and kernel/x86_64/dgemm_kernel_16x2_skylakex.c (https://github.com/OpenMathLib/OpenBLAS/tree/v0.3.28); existing OpenBLAS and University of Texas at Austin level-3 BSD notices apply. Original owned batch adapters, typed integration and IEEE preservation remain MIT contributions.

MeanShift radius-neighbor hill climbing, center suppression, final nearest-center labeling and brute prediction follow scikit-learn 1.6.1 cluster/_mean_shift.py, neighbors/_base.py and metrics/pairwise.py under the retained sklearn BSD-3-Clause notice. One-feature mean reduction and convergence norms reuse the existing NumPy/OpenBLAS-compatible helpers and retained BSD attributions. Original typed seed forwarding, fitted-width state, owned compact neighbor integration and IEEE preservation are MIT contributions.

Public MurmurHash3 integer/boolean keys, uint32 seeds, positive results and shaped int32 arrays follow scikit-learn 1.6.1 utils/murmurhash.pyx under the retained sklearn BSD-3-Clause notice. The original Fortran byte kernel and bounded uint32 arithmetic retain the Austin Appleby public-domain provenance recorded above. New typed scalar/rank adapters, portable int64 result storage and facade integration are original MIT contributions; no C++ hash implementation or external hash binary is distributed or linked.


Public MinCovDet/EllipticEnvelope correction and reweighting follow scikit-learn
1.6.1 covariance/_robust_covariance.py and _empirical_covariance.py under the
retained scikit-learn BSD notice. Fixed-probability chi-square inversion in
src/sklearn_robust_quantiles.f90 adapts SciPy 1.15.3 special/xsf/cephes/igami.h,
igam.h, igam_asymp_coeff.h, lanczos.h, gamma.h, ndtr.h and unity.h. Inverse-gamma
and Lanczos contributions are Copyright John Maddock 2006 under Boost-1.0;
see LICENSES/Boost-1.0. Cephes kernels retain Stephen L. Moshier and SciPy
copyrights and BSD terms in LICENSES/scipy-cephes-igam-BSD. The translation
specializes to the two probabilities and positive half-integer shapes used
by these public methods. Original typed method adapters, owned output arrays,
IEEE guards and the scalar C pow runtime bridge are MIT contributions.


Robust fitting now routes raw-state correction and reweighting through the
public methods described above, following scikit-learn 1.6.1. The original
MIT scalar bridge uses the compiler's standard long-double log/exp/pow with
a temporarily selected thread-local x87 precision on supported Windows GNU
x86 builds; its control-word handling is original adapter code. Cephes/Boost
kernel expressions and coefficients retain the previously listed notices.
No MinGW runtime implementation source or SciPy binary is distributed here.


FastMCD concentration partitioning, candidate ordering, shortest-half location
and selected-row variance follow scikit-learn 1.6.1 covariance/_robust_covariance.py,
with NumPy 2.2.6 _methods.py/fromnumeric.py reduction and index-order contracts.
Existing scikit-learn and NumPy BSD notices apply. Index sorting/partitioning
reuse the Intel x86-simd-sort adaptation and its retained BSD notice (plus
its existing Microsoft STL NaN fallback notice). Determinant evaluation reuses
the native OpenBLAS-derived LU core under its retained BSD terms. Original
buffered reduction, selected-row storage and IEEE adapters are MIT contributions.


Successive-halving grid/randomized search scheduling, fold subsampling,
resource assignment, candidate elimination and final-round best selection follow
scikit-learn 1.6.1 model_selection/_search_successive_halving.py. The original
scikit-learn developers retain copyright under BSD-3-Clause; full terms remain
in LICENSES/scikit-learn-COPYING. Parameter enumeration/sampling and resample use
the existing attributed sklearn/NumPy translations. NumPy-compatible argsort
reuses the existing Intel BSD adaptation and Microsoft STL NaN fallback under
the notices already retained above. Typed Fortran search types, result storage,
scalar/matrix callback integration and validation adapters are MIT contributions.
No new third-party runtime dependency is introduced.


The internal symmetric real64 ARPACK backend is a namespaced, free-form subset
of ARPACK-NG 3.9.1 (https://github.com/opencollab/arpack-ng), with its required
reference BLAS/LAPACK 3.9.1 routines
(https://github.com/Reference-LAPACK/lapack). Their full retained BSD terms are
in LICENSES/ARPACK-NG-BSD-3-Clause and LICENSES/Reference-LAPACK-BSD-3-Clause,
and duplicated in vendor/arpack. Original copyrights include Rice University,
Scilab Enterprises, the University of Tennessee, University of California
Berkeley and University of Colorado Denver, with other authors retained in the
original source headers and notices. vendor/arpack/PROVENANCE.json records
release archive hashes, selected original source hashes, normalized adapted
source hashes and mechanical symbol/source-form changes. Only the symmetric
DSAUPD/DSEUPD dependency closure is included; all symbols and COMMON blocks are
prefixed fsk_arpack_. The upstream no-timing implementation avoids an ETIME
runtime dependency. No external BLAS/LAPACK/ARPACK library is required. Original
typed reverse-communication and IEEE-state adapters are MIT contributions.


PCA's dense/CSR ARPACK dispatch, implicit column centering, variance/noise
updates, projected transform/inverse and negative-noise precision/scoring follow
scikit-learn 1.6.1 decomposition/_pca.py and _base.py, and SciPy 1.15.3 sparse
linalg/_eigen/_svds.py (ARPACK normal-operator, QR and posterior-SVD contract).
Existing scikit-learn BSD terms apply; SciPy developers' retained BSD terms
are in LICENSES/scipy-COPYING. ARPACK/LAPACK BSD terms are listed above.
QR/SVD reuse existing attributed native kernels. The negative-
noise inverse reuses the existing OpenBLAS-derived LU core under its retained
BSD notice. Typed CSR products, reverse-communication callbacks, constructor
clones and IEEE adapters are original MIT contributions.


### TruncatedSVD ARPACK integration

The original Fortran TruncatedSVD ARPACK dispatch, tolerance, fit-transform and
variance integration follows sklearn 1.6.1 decomposition/_truncated_svd.py and
SciPy 1.15.3 sparse/linalg/_eigen/_svds.py. Existing scikit-learn BSD terms and
LICENSES/scipy-COPYING apply to their respective translated contracts. The
shared numerical backend retains the ARPACK-NG and reference LAPACK notices
and provenance listed above. Original project contributions remain MIT.


### KernelPCA ARPACK and auto selection

KernelPCA solver routing, uniform starting vectors, direct tolerance and maximum
iteration handling follow scikit-learn 1.6.1 decomposition/_kernel_pca.py and
utils/_arpack.py, with SciPy 1.15.3 sparse/linalg/_eigen/arpack/arpack.py eigsh
contracts. Existing scikit-learn BSD and LICENSES/scipy-COPYING terms apply to
their respective portions. Numerical kernels retain the previously recorded
ARPACK-NG/reference LAPACK BSD notices and provenance. Original typed adapter
and integration contributions remain MIT.


### SpectralEmbedding shift-invert and LOBPCG integration

Spectral solver selection, Laplacian scaling, shift-invert convention, random
starts, dense/sparse exception behavior and LOBPCG fallbacks follow scikit-learn
1.6.1 manifold/_spectral_embedding.py and SciPy 1.15.3 sparse/csgraph/_laplacian.py,
sparse/linalg/_eigen/arpack/arpack.py and sparse/linalg/_eigen/lobpcg/lobpcg.py.
The standard real symmetric LOBPCG control flow is translated with retained
SciPy BSD attribution; full SciPy terms are in LICENSES/scipy-COPYING. Existing
scikit-learn, ARPACK-NG, reference LAPACK and OpenBLAS LU notices remain in force.
Original typed solve integration, diagnostics and tests remain MIT.


### SpectralClustering solver state and functional interface

SpectralClustering solver dispatch, shared mutable random-state sequencing,
label assignment integration and functional defaults follow scikit-learn 1.6.1
cluster/_spectral.py and manifold/_spectral_embedding.py. Existing scikit-learn
BSD terms apply to translated portions. ARPACK, SciPy LOBPCG and LU helpers
retain their previously documented notices. Original typed interfaces,
diagnostics and validation harnesses remain MIT contributions.


### Logistic L-BFGS loss and optimizer integration

Binary and multinomial logistic losses and gradients follow scikit-learn 1.6.1
_loss/_loss.pyx.tp and linear_model/_linear_loss.py. L-BFGS-B settings and
iteration reporting follow linear_model/_logistic.py and SciPy 1.15.3
optimize/_lbfgsb_py.py. Existing scikit-learn BSD, SciPy COPYING and vendored
L-BFGS-B terms apply to their translated portions. Matrix reductions reuse
the existing attributed OpenBLAS-derived native kernels. Original typed
dense/CSR integration, numerical diagnostics and tests remain MIT.


### Logistic class weights and multiclass controls

Original-label dictionary weighting, per-binary-mask balanced weighting,
multinomial/OvR dispatch, binary multinomial coefficient conventions and
probabilities follow scikit-learn 1.6.1 linear_model/_logistic.py, _base.py
and utils/class_weight.py. Existing scikit-learn BSD terms apply. The existing
attributed L-BFGS and loss kernels are reused. Typed class-weight setters,
per-head status storage, CSR integration and validation adapters are MIT.


### LogisticRegressionCV class-indexed paths

Independent OvR scoring/C selection, compressed binary multinomial paths with
full optimizer-state continuation, fold averages and final refitting follow
scikit-learn 1.6.1 linear_model/_logistic.py (_log_reg_scoring_path,
_logistic_regression_path and LogisticRegressionCV.fit). Existing scikit-learn
BSD notices and attributed L-BFGS/loss terms apply. Typed multidimensional path
storage, legacy views, status aggregation and validation adapters are MIT.


### Sparse LogisticRegressionCV

CSR fold extraction and dense/CSR cross-validation fitting/scoring follow
scikit-learn 1.6.1 linear_model/_logistic.py and SciPy CSR row-indexing contracts.
Existing scikit-learn/SciPy BSD terms and the previously attributed logistic
loss/optimizer kernels apply. Shared typed preparation, stored-entry fold
copies, 64-bit capacity checks and native score/storage adapters are MIT.


### LogisticRegression warm starts and clone boundaries

Warm coefficient/intercept packing, binary multinomial initialization and OvR
row reuse follow scikit-learn 1.6.1 linear_model/_logistic.py
(LogisticRegression.fit and _logistic_regression_path). Constructor-only clone
semantics follow sklearn/base.py. Existing scikit-learn BSD attribution and
the previously attributed loss/optimizer terms apply. Native safe copies,
typed clone/search integration and validation adapters are MIT.


### Logistic Newton-CG and strong-Wolfe line search

Truncated Newton/conjugate-gradient stopping and curvature rules, precision
fallback and binary/multinomial Hessian-vector products follow scikit-learn
1.6.1 utils/optimize.py, linear_model/_linear_loss.py and _loss/_loss.pyx.tp.
Wolfe2 expansion, cubic/quadratic zoom interpolation and failure behavior follow
SciPy 1.15.3 optimize/_linesearch.py. Existing scikit-learn and SciPy BSD terms
apply to translated portions. The existing attributed L-BFGS-B dependency now
exposes its unchanged DCSRCH routine for the More-Thuente search; the visibility
patch and normalized hashes are recorded in its PROVENANCE.json. Original
matrix-free dense/CSR adapters, estimator/CV dispatch and validation glue are MIT.
Binary sparse Hessian products also follow SciPy's diagonal-times-CSR duplicate
accumulation and reverse first-touch entry order; native owned row caches are MIT.

### Logistic Newton-Cholesky and symmetric indefinite solves

Newton iterations, cached raw predictions, multinomial gauge reductions,
backtracking, stopping and L-BFGS fallback follow scikit-learn 1.6.1
linear_model/_glm/_newton_solver.py and linear_model/_linear_loss.py.
Existing scikit-learn BSD attribution applies to translated portions.
The Source solver uses SciPy's symmetric indefinite solve; the native adapter
uses the selected Reference-LAPACK 3.12.0 DSYTRF/DSYTRS/DSYCON/DLAMCH closure.
Its original BSD license, upstream archive hash, per-file hashes and namespacing
adaptations are retained in vendor/lapack-symmetric/LICENSE and PROVENANCE.json.
Typed dense/CSR integration, capacity checks and validation glue are MIT.

### LIBLINEAR logistic regression

L2 primal logistic objectives/Hessian products and trust-region Newton updates,
L2 dual coordinate descent and L1 primal Newton/coordinate descent follow the
scikit-learn 1.6.1 copies of svm/src/liblinear/linear.cpp and tron.cpp. Existing
LIBLINEAR and scikit-learn BSD notices in LICENSES/liblinear-COPYRIGHT and
LICENSES/scikit-learn-COPYING apply to translated portions. Backend random
permutations follow the previously attributed newrand.h/NumPy MT19937 contracts.
Grouping, class/sample weights, synthetic bias, cold C paths and the CV final
refit convention follow svm/_base.py and linear_model/_logistic.py. Native typed
CSR storage, ownership, clone/search integration and validation glue are MIT.
OvR probability evaluation follows sklearn linear_model/_base.py and SciPy
1.15.3 special/xsf/log_exp.h (expit); existing SciPy BSD attribution applies.

### Logistic SAG/SAGA and elastic-net cross-validation

Gradient memory, lazy coefficient updates, proximal updates, step sizes,
seeded row sampling, sparse intercept decay and stopping follow scikit-learn
1.6.1 linear_model/_sag.py, linear_model/_sag_fast.pyx.tp,
utils/_seq_dataset.pyx.tp and _loss/_loss.pyx.tp. Base fitting, warm-start
boundaries and joint C/l1-ratio CV selection follow linear_model/_logistic.py.
Existing scikit-learn BSD attribution in LICENSES/scikit-learn-COPYING applies
to translated portions. Native typed state, owned dense/CSR storage, explicit
ratio-axis path arrays, clone/search integration and validation glue are MIT.
Pinned reference file hashes are in validation/logistic_sag_provenance.json.


CSC PolynomialFeatures adapters follow scikit-learn 1.6.1 _polynomial.py and
_csr_polynomial_expansion.pyx (BSD-3-Clause), and SciPy 1.15.3 sparsetools/csr.h
canonical/general sparse binary-product traversal (retained SciPy BSD terms).
Source URLs and LF-normalized hashes are in validation/csc_polynomial_sources.json.
The independent owned-buffer and counting adapters are original MIT code.


### OpenBLAS binary dense classification reduction

The scalar binary chi-squared observed-count remainder reduction in
`src/sklearn_univariate_selection.f90` follows OpenBLAS 0.3.29
`kernel/x86_64/dgemm_small_kernel_nn_skylakex.c` and its small-kernel permit
rule. Copyright (c) 2021, The OpenBLAS Project. The retained BSD terms are in
`LICENSES/OpenBLAS-dense-classification-BSD.txt`. Original typed integration and
IEEE-state handling remain MIT. Versioned source URLs and hashes are recorded
in `validation/dense_classification_sources.json`; no SIMD runtime is required.


## LIBSVM classification probability calibration

`sklearn_svm_probability`, `sklearn_svm` and `sklearn_nu_classification`
translate sklearn 1.6.1 bundled `svm/src/libsvm/svm.cpp` sigmoid_train,
sigmoid_predict, multiclass_probability and svm_binary_svc_probability.
The five-fold C-SVC/NuSVC fitting routes retain sklearn's sorted labels,
weighted subproblems and nested random-seed resets. Bounded draws follow
`svm/src/newrand/newrand.h` with the existing native MT19937 implementation.
LIBSVM copyright (c) 2000-2009 Chih-Chung Chang and Chih-Jen Lin and its
redistribution terms are retained in `LICENSES/libsvm-COPYRIGHT`; sklearn
BSD-3-Clause and NumPy notices remain in `LICENSES/`. These are native Fortran
translations; no LIBSVM C++ source or binary is compiled or linked. The package
retains its MIT license with the required upstream notices.


## Sparse SVM scale-gamma reductions

`sklearn_libsvm_sparse` follows sklearn 1.6.1 `svm/_base.py` scale gamma and
SciPy 1.15.3 sparse `_base.py`, `_data.py`, `_compressed.py` scalar division,
mean and elementwise multiplication contracts. Raw CSR row reductions and
noncanonical duplicate products follow the installed sparse runtime ordering.
The existing NumPy pairwise reduction and C pow reproduce NumPy 2.2.6 scalar
mean squaring. The bounded row-local hash workspace is an original MIT native
adapter; existing sklearn/SciPy/NumPy BSD notices remain in LICENSES.


## Dense SVM scale-gamma reductions and NumPy buffers

`sklearn_libsvm_sparse` also implements dense SVM scale gamma from sklearn
1.6.1 `svm/_base.py` and NumPy 2.2.6 `_core/_methods.py` population variance.
C-order pairwise reductions use the default 8192-element ufunc buffers; the
same outer buffering is retained for long sparse row reductions. The streamed
dense traversal is an original MIT storage adapter. Existing sklearn, SciPy
and NumPy notices remain in LICENSES; package licensing remains MIT.


## Kernel classifier composition adapters

NuSVC shared classifier dispatch, clone reset, voting/multiclass integration
and parameter adapters follow sklearn 1.6.1 base.py, ensemble/_voting.py,
multiclass.py and model_selection/_search.py. SVC/NuSVC calibration response
routing follows calibration.py, including first-class-count pairing of OVO
margin columns. Original typed dispatch/storage adapters are MIT contributions;
existing sklearn and LIBSVM BSD notices remain in LICENSES.
# Isotonic accumulation and interpolation

The isotonic regression pooling order follows SciPy 1.15.3's BSD-3-Clause
PAVA implementation, Copyright SciPy Developers:
https://raw.githubusercontent.com/scipy/scipy/v1.15.3/scipy/optimize/_pava/pava_pybind.cpp
The native translation retains the upstream weighted accumulation order.
Duplicate aggregation follows scikit-learn's `_make_unique`, and interpolation
uses NumPy's slope formulation. The existing SciPy, scikit-learn and NumPy
license notices apply to these adaptations; original contributions remain MIT.
## CSR calibration and pairwise fold slicing

The dense/CSR calibration adapters in `src/sklearn_calibrated_classifier.f90`
follow scikit-learn 1.6.1 `calibration.py`, `model_selection/_validation.py`
and `utils/metaestimators.py` (`_safe_split`). Source ensemble and single-model
fold slicing remain distinct. Existing sklearn BSD-3-Clause terms are retained
in `LICENSES/scikit-learn-COPYING`. Borrowed feature views, owned CSR row/column
gathers and typed dispatch are original MIT integration. No additional public
algorithm extension or external runtime is introduced.
Sigmoid calibration follows scikit-learn 1.6.1 `calibration.py` and the
HalfBinomialLoss joint loss/gradient in `_loss/_loss.pyx.tp`, using the
existing attributed L-BFGS-B dependency with SciPy-compatible stopping,
line-search limits, BLAS reductions and initialization. The negative-tail
probability expression follows SciPy's expit. Existing sklearn/SciPy BSD and
L-BFGS-B notices apply. IEEE isolation and typed callbacks are MIT integration.
## Kernel SVM iteration controls

SVC, NuSVC, SVR, NuSVR and OneClassSVM iteration sentinels follow scikit-learn
1.6.1 `svm/_base.py`, `svm/_classes.py` and the bundled `svm/src/libsvm/svm.cpp`.
The `max_iter=-1` default/unlimited sentinel and zero-update initialization
follow LIBSVM's loop ordering. Existing sklearn and LIBSVM BSD notices remain
in `LICENSES/scikit-learn-COPYING` and `LICENSES/libsvm-COPYRIGHT`. Native typed
control dispatch and tests are MIT integration. No public extension is added.


## Bagging multioutput composition and Naive Bayes normalization

Dense/CSR independent-output and chain dispatch in `src/sklearn_multioutput.f90`
follows scikit-learn 1.6.1 `multioutput.py` and `ensemble/_bagging.py`, retaining
BSD terms in `LICENSES/scikit-learn-COPYING`. Owned cold-clone and explicit
weight/response adapters are original MIT contributions. The weighted
ClassifierChain reference adapter enables sklearn's requested-fit metadata
routing; it does not expose a general native routing protocol.

`src/sklearn_nb_normalization.f90` adapts the real, unweighted, finite-maximum
branch of SciPy 1.15.3 `special/_logsumexp.py`, including maximum multiplicity,
the remaining exponential sum and `log1p` reconstruction. SciPy developers'
BSD terms are retained in `LICENSES/scipy-COPYING`. NumPy-compatible summation
reuses the existing attributed reduction in `sklearn_boosting_loss`; explicit
native IEEE and typed adapters are original MIT integration. Gaussian,
discrete and categorical Naive Bayes call this helper. Primary-source hashes
and pinned versions are recorded by `validation/check_bagging_multioutput.py`.


## Pipeline regressors inside target transforms and joint-target Bagging

`src/sklearn_compose.f90` and the regression bridge in
`src/sklearn_pipeline.f90` follow scikit-learn 1.6.1 `compose/_target.py` and
`pipeline.py`: constructor cloning before fitting, singleton-target squeezing,
joint transformed targets and inversion of predictions. The internal typed
storage/clone bridge in `src/sklearn_transformer_protocol.f90` and recursive
owned-state adapters are original MIT contributions. Existing sklearn BSD
terms remain in `LICENSES/scikit-learn-COPYING`.

Joint-target member training, bootstrap weights and prediction averaging in
`src/sklearn_bagging.f90` follow scikit-learn 1.6.1 `ensemble/_bagging.py`.
`src/sklearn_bagging_joint.f90` provides original MIT dense/CSR adapters to the
existing attributed linear, tree, neighbor, dummy, kernel and MLP estimators.
Matrix adapters in `sklearn_matrix_regression` and `sklearn_matrix_models`
preserve joint fits rather than splitting response columns into independent
estimators. Singleton columns retain Source's vector squeeze. The sklearn
1.6.1 joint-target OOB accumulator fails with incompatible broadcasting; native
fits report this failure explicitly. No upstream license is replaced.


## Direct nested target regressors and delegated weight validation

Direct target-wrapper composition in `src/sklearn_compose.f90` follows
scikit-learn 1.6.1 `compose/_target.py`: clone the configured regressor, squeeze
transformed singleton columns, fit the immediate child, and invert the child's
predictions at each level. Finite signed weights reach the underlying regressor
without a target-wrapper nonnegativity restriction, matching Source fit-parameter
forwarding. Existing sklearn BSD terms remain in
`LICENSES/scikit-learn-COPYING`. Recursive native rank, dense/CSR, constructor
clone and owned-storage adapters are original MIT contributions.


Signed LSQR weight rescaling in `src/sklearn_ridge_solver.f90` follows sklearn
1.6.1 `linear_model/_ridge.py` and SciPy 1.15.3
`sparse/linalg/_isolve/lsqr.py`, retaining negative-weight NaN coefficients and
iteration counts. Existing sklearn/SciPy BSD terms remain in `LICENSES/`.
Atomic IEEE environment preservation in that module and
`src/sklearn_ridge_estimator_core.f90` is original MIT integration; it allows
these Source-defined nonfinite results under checked native trap settings
without leaking modes or clearing pre-existing flags.


## Additional signed Ridge solver routes

The signed-weight policy in `src/sklearn_ridge_solver.f90` follows scikit-learn
1.6.1 `linear_model/_ridge.py` and `_base.py`: sparse-CG, sparse automatic
selection and positive L-BFGS retain Source weight rescaling and results rather
than imposing an early universal nonnegativity check. SciPy 1.15.3
`sparse/linalg/_isolve/iterative.py` and `optimize/_lbfgsb_py.py` provide the
reference CG and positive-optimizer behavior. Existing sklearn/SciPy BSD notices
and vendored optimizer attribution remain. Typed native solver-policy dispatch
is original MIT integration. Existing Source-defined NaN/zero outcomes and
unsupported solver/input rejections are compared explicitly.


## Cross-decomposition vector responses and weighted scores

Vector-response fit/fit_transform, response projection and fitted-shape
metadata in `src/sklearn_cross_decomposition.f90` follow scikit-learn 1.6.1
`cross_decomposition/_pls.py`. Weighted PLSRegression/PLSCanonical/CCA scores
follow `base.RegressorMixin.score` and `metrics/_regression.py` uniform-average
R2. Existing sklearn BSD terms remain in `LICENSES/scikit-learn-COPYING`.
Typed vector/matrix overloads and the explicit one-output predict_vector
adapter are original MIT integration. The established matrix-returning predict
and X-score-only fit_transform interfaces remain documented Fortran adapters.


### Cross-decomposition output feature names

The original MIT implementation of `get_feature_names_out` for the four
cross-decomposition estimators follows scikit-learn 1.6.1's
`ClassNamePrefixFeaturesOutMixin` in `sklearn/base.py` and the validation/name
generation helpers in `sklearn/utils/validation.py`. Upstream scikit-learn
BSD-3-Clause attribution and terms above remain applicable. Fitted-array
widths replace Python's dynamic `_n_features_out` attribute in the typed API.


### Array-valued Johnson-Lindenstrauss dimension bounds

The original MIT elemental interfaces and 64-bit dimension checks follow
scikit-learn 1.6.1 `johnson_lindenstrauss_min_dim` in
`sklearn/random_projection.py`. Upstream scikit-learn BSD-3-Clause attribution
and terms above remain applicable. Fortran scalar expansion/conformant arrays
replace NumPy broadcasting; diagnostic checks reject nonfinite or unrepresentable
dimensions instead of NumPy's invalid integer-cast sentinel.


### Kernel-map output feature names

The original MIT get_feature_names_out methods for RBFSampler,
SkewedChi2Sampler, AdditiveChi2Sampler, Nystroem and PolynomialCountSketch
follow scikit-learn 1.6.1 kernel_approximation.py, ClassNamePrefixFeaturesOutMixin
in base.py and feature-name validation helpers in utils/validation.py.
Upstream scikit-learn BSD-3-Clause attribution and terms above remain
applicable. The shared native name helper is an internal storage adapter;
Fortran character padding is trimmed when building additive-map names.


### NMF inverse transforms across dense ranks and sparse storage

The original MIT rank/storage reconstruction adapters for NMF and
MiniBatchNMF follow scikit-learn 1.6.1 decomposition/_nmf.py
_BaseNMF.inverse_transform, which multiplies codes by fitted components.
Upstream scikit-learn BSD-3-Clause attribution and terms remain applicable.
Fortran rank 1--15, owned CSR/CSC storage, batch flattening and IEEE-state
preservation are native adapters. Sparse accumulation follows compressed
entry order and ignores unused storage beyond the active pointer prefix.


### Isotonic single-column inputs and fitting/scoring weights

The original MIT input-rank and scoring adapters follow scikit-learn 1.6.1
isotonic.py IsotonicRegression, including dropping nonpositive fitting weights,
column input flattening and ignored input_features for get_feature_names_out.
Weighted scoring follows base.py RegressorMixin and metrics/_regression.py.
The upstream scikit-learn BSD-3-Clause attribution and terms above remain
applicable; existing isotonic/PAVA attribution is retained.


### Sigmoid calibration compact-factor batch solve

The opt-in batched triangular solve follows the multiple-right-hand-side
DTRTRS call in SciPy 1.15.3 optimize/__lbfgsb.c, within the retained
BSD-licensed L-BFGS-B dependency. Scalar reciprocal/fused updates are an
original native adapter to that computational path; upstream SciPy,
L-BFGS-B and existing OpenBLAS notices remain applicable. The source
reference is https://github.com/scipy/scipy/blob/v1.15.3/scipy/optimize/__lbfgsb.c.
Sigmoid calibration opts in; the default vendor path is preserved. The MIT
license continues to apply to original project contributions.


### Sigmoid calibration compact Cholesky and blocked triangular updates

The vendor adapters follow OpenBLAS 0.3.28 POTF2_U and generic TRSM_LT
(Copyright 2009, 2010 The University of Texas at Austin), with GEMV_T
reduction order from Copyright (c) 2014, The OpenBLAS Project.
Sources: https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/lapack/potf2/potf2_U.c,
https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/kernel/generic/trsm_kernel_LT.c,
and https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/kernel/x86_64/dgemv_t_4.c.
Retained BSD notices: LICENSES/OpenBLAS-potf2-BSD.txt and
LICENSES/OpenBLAS-LICENSE. Original adapters remain under the project MIT
license, subject to these third-party terms. No OpenBLAS runtime is linked.


### IncrementalPCA generative covariance and precision

The new methods follow scikit-learn 1.6.1 decomposition/_base.py (_BasePCA)
under its retained BSD-3-Clause notice. The private LU adapter follows
OpenBLAS 0.3.28 lapack/getf2/getf2_k.c (Copyright 2009, 2010 The University of
Texas at Austin) and kernel/x86_64/ddot.c, dgemv_n_4.c and
 dgemv_n_microk_skylakex-4.c (Copyright (c) 2014 The OpenBLAS Project).
Sources: https://github.com/OpenMathLib/OpenBLAS/tree/v0.3.28/lapack/getf2
and https://github.com/OpenMathLib/OpenBLAS/tree/v0.3.28/kernel/x86_64.
Full BSD notices are retained in LICENSES/OpenBLAS-level3-BSD and
LICENSES/OpenBLAS-LICENSE. Original adapters remain MIT; no external BLAS
runtime is linked.


### FactorAnalysis generative-model linear algebra

The covariance, precision, posterior-mean and likelihood paths follow sklearn
1.6.1 decomposition/_factor_analysis.py under its retained BSD-3-Clause terms.
The internal shared LU adapter retains the OpenBLAS 0.3.28 GETF2/DDOT/GEMV
attribution described above. Its opt-in direct inverse follows LAPACK DGETRI
and OpenBLAS TRTI2/TRMV order; original adapters remain MIT.
Sources: https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/lapack-netlib/SRC/dgetri.f,
https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/lapack/trti2/trti2_U.c,
and https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.28/driver/level2/trmv_U.c.
Full notices: LICENSES/LAPACK-LICENSE.txt, LICENSES/OpenBLAS-level3-BSD and
LICENSES/OpenBLAS-LICENSE. No BLAS runtime dependency is introduced.


### Mixture covariance sampling SVD

Full and tied Gaussian/Bayesian mixture sampling use NumPy RandomState's raw
SVD factor convention. The original MIT adapter is src/sklearn_mixture_svd.f90;
NumPy/scikit-learn references retain their existing notices. A namespaced internal
DGESDD dependency closure is vendored from Reference LAPACK 3.12.0, including
reference BLAS and helper modules. LAPACK authors and BSD conditions are retained
in vendor/lapack-svd/LICENSE. Upstream archive SHA-256, original/adapted file
hashes, namespaces and conversion details are in vendor/lapack-svd/PROVENANCE.json.
Reproduce with validation/import_svd_lapack.py. Original mathematical bodies are
retained; routine/module/interface symbols are namespaced and fixed source form
is converted to free form. This internal numerical dependency does not change
the MIT license of original fscikit-learn contributions.
Upstream: https://github.com/Reference-LAPACK/lapack/releases/tag/v3.12.0

### Mixture SVD BLAS accumulation

The internal DGEMV/DGER adapters translate OpenBLAS 0.3.29 SkylakeX arithmetic
order into scalar IEEE FMA operations. GEMV and AXPY kernel copyrights are
retained for The OpenBLAS Project (2014); the DGER dispatch retains credit to
The University of Texas at Austin (2009, 2010). Full terms and immutable source
URLs/hashes are in vendor/lapack-svd/OPENBLAS-LICENSE,
OPENBLAS-GER-LICENSE and OPENBLAS-PROVENANCE.json. Native integration remains MIT.
Reference LAPACK/BLAS mathematical bodies are retained with mechanically routed
call sites and their original BSD conditions. These adapters affect only the
namespaced mixture SVD backend and require no installed OpenBLAS runtime.


### Mixture likelihood normalization and Bayesian objective

Internal mixture normalization follows SciPy 1.15.3 special/_logsumexp.py.
Positive gamma, reciprocal-gamma and log-beta paths translate its Cephes
headers gamma.h, rgamma.h and beta.h, credited to Stephen L. Moshier and the
SciPy developers. Full terms remain in LICENSES/scipy-COPYING and
LICENSES/scipy-cephes-gamma-BSD. Pinned source URLs and SHA-256 hashes are in
LICENSES/scipy-mixture-PROVENANCE.json. NumPy pairwise reduction conventions
retain the existing NumPy attribution. Bayesian likelihood/objective ordering
follows scikit-learn 1.6.1 mixture/_bayesian_mixture.py under the existing
scikit-learn BSD terms. Original native integration remains MIT. These helpers
add no public non-scikit-learn algorithm or external binary dependency.


### Bayesian mixture positive digamma

The internal positive real digamma path translates SciPy 1.15.3
special/xsf/cephes/psi.h (Copyright 1984, 1987, 1992, 2000 Stephen L. Moshier;
SciPy C++ translation 2024). Full BSD terms are retained in
LICENSES/scipy-cephes-psi-BSD. Its [1,2] rational approximation is Copyright
John Maddock 2006 under the Boost Software License 1.0, retained in
LICENSES/Boost-1.0. Source URLs/hashes, including the positive-path wrapper
selection, are in LICENSES/scipy-mixture-PROVENANCE.json. Negative and complex
reflection/zero-series routes are not imported. Original Fortran integration
remains MIT; no external runtime is added.


### Bayesian Gaussian statistics and tied Wishart covariance

src/sklearn_bayesian_moments.f90 follows scikit-learn 1.6.1
mixture/_gaussian_mixture.py (_estimate_gaussian_parameters and the four
covariance helpers) and mixture/_bayesian_mixture.py (_estimate_wishart_tied).
The original scikit-learn copyright and BSD conditions remain in
LICENSES/scikit-learn-COPYING. Native integration remains MIT. Source file
hashes and actual-helper reference results are recorded by
validation/compare_bayesian_statistics.py and compare_bayesian_tied_moments.py.
The scalar matrix products reuse the existing attributed kernel-dispatch
implementation; no additional external BLAS runtime is introduced.


### Bayesian full, diagonal and spherical Wishart covariance

The shared internal covariance update additionally translates the full,
diagonal and spherical _estimate_wishart_* methods from scikit-learn 1.6.1
mixture/_bayesian_mixture.py, retaining outer-product, squared-displacement
mean and scalar-normalization grouping. The original BSD terms remain in
LICENSES/scikit-learn-COPYING; original native integration remains MIT.
validation/compare_bayesian_covariance.py calls the actual four upstream
methods and records the source-file SHA-256 alongside each reference inventory.
No new external runtime or public extension is introduced.


### Bayesian default data priors

The internal data-derived mean and covariance priors follow scikit-learn 1.6.1
mixture/_bayesian_mixture.py (_check_means_parameters and
_checkcovariance_prior_parameter), NumPy 2.2.6 lib/_function_base_impl.py cov,
and _core/_methods.py mean/variance reductions. Original BSD notices remain in
LICENSES/scikit-learn-COPYING and LICENSES/numpy-COPYING. Original native
integration remains MIT. The existing attributed self-product dispatch retains
its scalar BLAS convention; no new binary dependency is introduced. Actual
reference-method calls and sklearn/NumPy file hashes are recorded by
validation/compare_bayesian_priors.py.


### Bayesian precision-Cholesky log determinants

The internal precision determinant reduction follows scikit-learn 1.6.1
mixture/_gaussian_mixture.py _compute_log_det_cholesky, using sums of logarithms
of the precision-Cholesky diagonal and spherical scalar scaling. Original BSD
terms remain in LICENSES/scikit-learn-COPYING. Native integration remains MIT;
reference source hashes are recorded by validation/compare_bayesian_logdet.py.


### Bayesian mixture Gaussian probability paths

The internal Gaussian probability helper follows scikit-learn 1.6.1
mixture/_gaussian_mixture.py _estimate_log_gaussian_prob and utils/extmath.py
row_norms. Source hashes are retained by validation/compare_bayesian_logprob.py;
original BSD terms remain in LICENSES/scikit-learn-COPYING. Matrix products,
vector-matrix shifts and spherical row norms reuse the existing attributed
NumPy/OpenBLAS scalar helpers, with terms retained in LICENSES/numpy-COPYING,
OpenBLAS-LICENSE and OpenBLAS-small-kernel-BSD. Original native integration
remains MIT; no new external runtime is introduced.


### Mixture Cholesky and precision-factor backend

src/sklearn_mixture_precision.f90 adapts OpenBLAS 0.3.28 POTRF/POTF2,
strided DDOT and generic triangular-solve structure. POTRF/triangular code is
Copyright 2009, 2010 The University of Texas at Austin; retained BSD terms are
in LICENSES/OpenBLAS-level3-BSD. DDOT/GEMV code is Copyright 2014 The OpenBLAS
Project under LICENSES/OpenBLAS-LICENSE. Exact source URLs/hashes and native
scalar adaptations are in LICENSES/OpenBLAS-mixture-precision-PROVENANCE.json.
Existing internal GEMV and NumPy precision self-product adapters retain their
original attribution. Large panels use scalar updates and retain recorded
source differences; no installed BLAS/LAPACK runtime is linked. Original native
integration remains MIT.


### GaussianMixture shared precision and probability paths

GaussianMixture now reuses the internal Gaussian log-probability, determinant,
precision-product and Cholesky adapters already attributed above. Explicit
precision initialization follows sklearn 1.6.1 mixture/_gaussian_mixture.py
_compute_precision_cholesky_from_precisions, including reversed lower Cholesky
for full/tied matrices. The shared factor-only entry point avoids calculating
an unused precision matrix. Original sklearn/OpenBLAS/NumPy BSD notices remain;
original native integration remains MIT, with no new external runtime.


### RidgeClassifierCV dense explicit-fold final refit

The dense CV preparation/refit dispatch follows sklearn 1.6.1
linear_model/_ridge.py (_BaseRidgeCV.fit and RidgeClassifierCV.fit), with
GridSearchCV final-estimator semantics from model_selection/_search.py.
Original typed integration is MIT. Retain the sklearn BSD-3-Clause license
in LICENSES/scikit-learn-COPYING; source hashes and scope are recorded in
validation/ridge_classifier_explicit_refit_sources.json.


### Ridge economy-size LAPACK SVD

The Ridge SVD and Cholesky least-squares fallback reuse the existing bundled,
namespaced LAPACK 3.12.0 DGESDD dependency closure under vendor/lapack-svd/LICENSE.
Original archive/file hashes and adaptations are retained in its PROVENANCE.json
and OpenBLAS provenance files. Ridge factor/filter semantics follow sklearn
1.6.1 linear_model/_ridge.py and SciPy 1.15.3 linalg/_decomp_svd.py, retaining
LICENSES/scikit-learn-COPYING and the existing SciPy/LAPACK/OpenBLAS notices.
Original typed integration, workspace handling and scalar address padding are
MIT. Source hashes and scope are in validation/ridge_thin_svd_sources.json.


### Positive Ridge SciPy optimizer arithmetic

The shared Ridge L-BFGS call opts into existing ScipyNorm, ScipyTriangular and
ScipyCholesky adapters in vendor/lbfgsb. Their original attribution remains
unchanged. Call semantics follow sklearn 1.6.1 linear_model/_ridge.py and
SciPy 1.15.3 optimize/_lbfgsb_py.py plus __lbfgsb.c. The official pinned C/header
URLs and hashes, inspected for arithmetic/line-search parity, are recorded in
validation/ridge_lbfgs_arithmetic_sources.json. No C optimizer runtime is linked
or added; the existing native Fortran optimizer remains in use. Original typed
integration is MIT with retained SciPy/L-BFGS-B/OpenBLAS BSD conditions.


### Ridge SAG/SAGA dense row norms

Dense Ridge stochastic step-size calculation reuses the NumPy 2.2.6 einsum
row-norm reduction already implemented and attributed in sklearn_kernel_dispatch.
Its Mark Wiebe / NumPy BSD attribution is retained. Dispatch and step-size
semantics follow sklearn 1.6.1 utils/extmath.py and linear_model/_sag.py,
with source hashes in validation/ridge_sag_norm_sources.json. Original typed
integration is MIT; vendor sources and other callers are unchanged.


SelfTrainingClassifier CSR/CSC fitting and query support (2026-12-10)
follows scikit-learn 1.6.1 semi_supervised/_self_training.py and its
metadata-routed weighted score contract. Native compressed row selection,
CSC conversion and sparse learner dispatch reuse existing attributed helpers.
Source revisions/hashes are recorded in validation/self_training_sparse_sources.json.
Original integration is MIT; retained scikit-learn BSD-3-Clause and existing
SciPy sparse attribution continue to apply. No additional dependency is added.


SequentialFeatureSelector generalized bases, CV and compressed storage (2026-12-10)
follow scikit-learn 1.6.1 feature_selection/_sequential.py and _base.py,
model_selection/_validation.py and _split.py, metrics/_scorer.py and
utils/_response.py. Original typed storage/callback integration is MIT. Existing
NumPy reduction and SciPy sparse-indexing helpers retain their prior notices.
Source hashes: validation/sequential_general_sources.json. Existing sklearn
BSD-3-Clause terms remain in force; no dependency or extension is added.


Configured SequentialFeatureSelector Pipeline/search adapters (2026-12-10)
follow sklearn 1.6.1 pipeline.py, feature_selection/_sequential.py, base.py
and model_selection/_search.py/_split.py. Real-label conversion and no-fit
CV target checks follow utils/multiclass.py and utils/_param_validation.py.
Source hashes: validation/sequential_composition_sources.json. Owned native
estimator storage and typed composition/parameter adapters are original MIT
integration. Existing sklearn BSD-3-Clause and SciPy notices remain retained.
No dependency or extension algorithm is added.


CSR/CSC RFE and RFECV integration (2026-12-10) follows scikit-learn 1.6.1
feature_selection/_rfe.py, linear_model/_base.py, model_selection/_split.py
and utils/extmath.py. Source hashes are recorded in
validation/recursive_sparse_sources.json. Original native sparse storage,
dispatch and validation integration is MIT. Existing scikit-learn BSD-3-Clause,
SciPy sparse-indexing and NumPy-compatible ordering notices remain retained;
no additional dependency or public extension is introduced. The raw dense
near-zero OLS ranking difference is retained in the coverage documentation.


General RFE/RFECV native-base and importance adapters (2026-12-10) follow
scikit-learn 1.6.1 feature_selection/_rfe.py and _base.py, base.py,
model_selection/_split.py and utils/extmath.py. Source hashes are recorded in
validation/recursive_general_sources.json. Typed estimator/response dispatch,
callback storage and legacy fitted views are original MIT integration. Existing
sklearn BSD-3-Clause, SciPy sparse helpers and NumPy ordering notices remain
retained. Existing tree/forest, SGD and LIBSVM/LIBLINEAR backend notices apply
to reused numerical implementations. No external dependency or extension
algorithm is added.


RFE fractional counts and recursive-selector name metadata (2026-12-10) follow
scikit-learn 1.6.1 feature_selection/_rfe.py, feature_selection/_base.py and
utils/validation.py. Source hashes: validation/recursive_parameters_sources.json.
Original typed count/fraction controls, owned names and optional argument
adapters are MIT. Existing sklearn BSD-3-Clause and sparse/indexing notices
remain retained. Pandas is used only to construct development reference inputs;
no runtime dependency or public extension is added.


Owned RFE/RFECV estimator configuration (2026-12-10) follows scikit-learn 1.6.1
feature_selection/_rfe.py and base.py cloning behavior. Source hashes are in
validation/recursive_configured_sources.json. Owned native constructor storage,
optional legacy overrides and learned-state reset adapters are original MIT
integration. Existing sklearn BSD-3-Clause and reused numerical-backend notices
remain retained. No external dependency or public extension is added.


Recursive selector Pipeline/search integration (2026-12-10) follows scikit-learn
1.6.1 feature_selection/_rfe.py, pipeline.py, model_selection/_search.py, base.py,
linear_model/_glm/glm.py, metrics/_scorer.py and utils/_metadata_requests.py.
Source hashes are recorded in validation/recursive_composition_sources.json.
BSD attribution remains in LICENSES/scikit-learn-COPYING; existing sparse
backend notices apply. Typed storage/ownership, dispatch, clone adapters and
the direct optional-weight interface are original MIT contributions. RFE GLM
default scoring delegates deviance D2; RFECV's default regression scorer remains
R2. Native typed weights do not implement general Python metadata routing.


Recursive selector fit/scoring weight adapters (2026-12-10) follow scikit-learn
1.6.1 feature_selection/_rfe.py, pipeline.py, model_selection/_search.py and
_validation.py, utils/validation.py and _metadata_requests.py, metrics/_scorer.py,
base.py and linear_model/_glm/glm.py. Source hashes are recorded in
validation/recursive_weights_sources.json. Existing BSD attribution remains in
LICENSES/scikit-learn-COPYING and the existing sparse/solver notices. Original
typed optional-weight interfaces, fold storage/slicing and native dispatch are
MIT contributions. cv_sample_weight is a typed scorer-metadata adapter and does
not add a new algorithm or general Python metadata-routing runtime.


RFECV named/callback scorers and explicit CV plans (2026-12-10) follow
scikit-learn 1.6.1 feature_selection/_rfe.py, metrics/_scorer.py and _ranking.py,
utils/_response.py, _metadata_requests.py, validation.py and metaestimators.py,
model_selection/_split.py, _validation.py and _search.py, and pipeline.py.
Source hashes: validation/recursive_cv_sources.json. Existing scikit-learn BSD
attribution remains in LICENSES/scikit-learn-COPYING; existing sparse/solver
notices apply. Native callback/storage, one-based plans and typed scorer
dispatch are original MIT integration, with no new dependency or extension.

Direct RFE/RFECV log-probability delegation follows scikit-learn 1.6.1
feature_selection/_rfe.py (RFE.predict_log_proba), under the retained
scikit-learn BSD-3-Clause notice. Original dense/CSR/CSC Fortran response
adapters and validation orchestration are MIT-licensed project code.

Recursive matrix-target regression selection follows scikit-learn 1.6.1
feature_selection/_rfe.py and _base.py and metrics/_scorer.py and _regression.py.
Their retained BSD-3-Clause notice applies to upstream material. Original
Fortran matrix storage, callback, Pipeline and model-selection adapters and
validation orchestration remain MIT-licensed project code.

Recursive matrix classification follows scikit-learn 1.6.1 feature_selection/
_rfe.py and _base.py, metrics/_scorer.py, and utils/_response.py. The retained
scikit-learn BSD-3-Clause notice covers upstream material. Original typed
Fortran target/response storage, classifier dispatch, callbacks and validation
orchestration remain MIT-licensed project code.


SequentialFeatureSelector matrix-target selection and default CV behavior
follow scikit-learn 1.6.1 feature_selection/_sequential.py and model-selection
validation (BSD-3-Clause, retained above). Original typed matrix, callback,
sparse-storage and Pipeline adapters are MIT contributions.


Sequential selection weighted fit/scorer routing follows scikit-learn 1.6.1
feature_selection/_sequential.py, model_selection/_validation.py,
metrics/_scorer.py and utils/_metadata_requests.py (retained BSD-3-Clause).
Original explicit Fortran weight routes and callback adapters are MIT.


Sequential forest estimator composition and missing-feature tags follow
scikit-learn 1.6.1 feature_selection/_sequential.py, ensemble/_forest.py and
tree/_classes.py (retained BSD-3-Clause). Original shared Fortran adapter
routing and owned-storage integration are MIT contributions.


Target-optional sequential selection follows scikit-learn 1.6.1
feature_selection/_sequential.py, model_selection/_validation.py and
metrics/_scorer.py (retained BSD-3-Clause). Existing native clustering, mixture,
density, decomposition and covariance primitives retain their own notices.
Original typed optional-target, score-failure and Pipeline adapters are MIT.


Explicit calibration fold plans and class-response alignment follow
scikit-learn 1.6.1 calibration.py, model_selection/_validation.py and
utils/_response.py (retained BSD-3-Clause). Original owned-plan and typed
class-index integration is MIT.


Additional calibration base adapters follow scikit-learn 1.6.1 calibration.py
and utils/_response.py (retained BSD-3-Clause). Existing tree, forest, ridge,
linear SVM, stochastic linear, neural network, dummy and AdaBoost notices apply.
Original typed dispatch and clone integration in sklearn_calibration_bases are MIT.

SGD binomial loss and gradient arithmetic follows scikit-learn 1.6.1
_loss/_loss.pyx.tp (BSD-3-Clause, retained in LICENSES/scikit-learn-COPYING).


SGD classifier/regressor constructor scheduling, step-size, power and shuffle
defaults follow scikit-learn 1.6.1 linear_model/_stochastic_gradient.py
(BSD-3-Clause; retained scikit-learn COPYING). Typed seed handling remains
an explicitly documented native adaptation.


Pipeline calibration integration follows scikit-learn 1.6.1 calibration.py,
pipeline.py, frozen/_frozen.py, utils/_response.py and utils/_tags.py
(BSD-3-Clause; retained scikit-learn COPYING). Typed classifier-fit, storage
decision and input-tag bridges are original MIT integration.


Shared discriminant classifier shapes, single-class LDA and coefficient-based
selection follow scikit-learn 1.6.1 discriminant_analysis.py, calibration.py,
feature_selection/_base.py and _rfe.py (BSD-3-Clause; retained COPYING).
Typed shared-dispatch and storage/weight adapters are MIT integration.

Gaussian-process composition contracts follow scikit-learn 1.6.1
gaussian_process/_gpc.py, _gpr.py, calibration.py, base.py and the ensemble
implementations. Their BSD attribution remains in LICENSES/scikit-learn-COPYING.
New typed registry and parameter-only clone integration is MIT-licensed.

Gaussian-process parameter-grid contracts follow scikit-learn 1.6.1
base.py, gaussian_process/kernels.py, _gpc.py, _gpr.py and
model_selection/_search.py. Their BSD attribution is retained. New owned
kernel parameter values and typed numeric search adapters are MIT integration.

Named GP kernel bounds, subtree updates and batch child-reference contracts
follow scikit-learn 1.6.1 gaussian_process/kernels.py and base.py, with retained
BSD notices. The owned flat-tree mutation adapter and matrix grid storage are
original MIT integration.

CompoundKernel stacking, parameter concatenation and stationarity contracts
follow scikit-learn 1.6.1 gaussian_process/kernels.py with retained BSD notices.
The owned Fortran collection and its public adapters are original MIT code.

PairwiseKernel gamma metadata, finite differences and dispatch contracts follow
scikit-learn 1.6.1 gaussian_process/kernels.py and metrics/pairwise.py, with
retained BSD attribution. The owned native leaf, procedure bridge and typed
parameter routing are original MIT integration.

GPC nonpositive predictive-variance probability behavior follows scikit-learn
1.6.1 gaussian_process/_gpc.py, with its existing BSD attribution retained.

Gaussian-process optimizer constructor defaults follow scikit-learn 1.6.1
gaussian_process/_gpr.py and _gpc.py, with existing BSD attribution retained.
Explicit native fixture configuration and typed integration remain MIT code.

Isomap eigensolver controls, kernel-PCA automatic defaults and reconstruction
error contracts follow scikit-learn 1.6.1 manifold/_isomap.py and
decomposition/_kernel_pca.py. Existing BSD attribution and ARPACK-NG notices
are retained. Typed RNG forwarding and validation integration remain MIT code.

### Random-projection economy pseudoinverse (2026-12-12)

`src/sklearn_projection_pinv.f90` follows SciPy 1.15.3
`scipy/linalg/_basic.py:pinv` and sklearn 1.6.1 `random_projection.py` inverse
construction/cache contracts under the retained SciPy/sklearn BSD-3-Clause
licenses. Economy factors use the existing namespaced LAPACK 3.12.0 DGESDD
closure under `vendor/lapack-svd/LICENSE`; provenance and adapted BLAS terms
remain in that vendor directory. Owned workspaces, IEEE state preservation
and typed dense/CSR integration are original MIT adapters. No dependency
or public algorithm outside the sklearn baseline is added.

### Random-projection composition and names (2026-12-12)

Random-projection feature names follow sklearn 1.6.1 `base.py`
ClassNamePrefixFeaturesOutMixin and `random_projection.py` fitted output
widths; mixed output follows `utils/extmath.py:safe_sparse_dot` dense_output
and input/component storage contracts. Pipeline/FeatureUnion/ColumnTransformer
and constructor cloning/search contracts follow existing sklearn BSD notices.
Native transformer-protocol bindings and typed parameter/storage adapters are
original MIT contributions. No additional public algorithm is introduced.

### Kernel approximation composition adapters (2026-12-12)

`src/sklearn_kernel_composition.f90` follows sklearn 1.6.1
`kernel_approximation.py` estimator/constructor contracts and the existing
Pipeline, FeatureUnion, ColumnTransformer and cloning/search contracts under
retained sklearn BSD-3-Clause notices. Source estimator numerical backends
and licenses are unchanged. Typed ownership, dispatch, read-only Nystroem
working copies and parameter adapters are original MIT contributions.
No additional algorithm or third-party dependency is introduced.

### Imputer cloning, typed search and KNN names (2026-12-12)

The KNNImputer naming contracts and imputer constructor/parameter semantics
follow sklearn 1.6.1 impute/_knn.py and impute/_base.py under the retained
scikit-learn BSD-3-Clause notices. src/sklearn_impute_search.f90 implements
original MIT typed parameter and constructor-only ownership adapters.
Existing numerical imputation backends and attribution remain unchanged.
No external dependency or additional algorithm is introduced.

### IterativeImputer custom regressors and shared forest core (2026-12-12)

Custom estimator cloning, fitting, sequence replay and posterior uncertainty
follow sklearn 1.6.1 impute/_iterative.py under the retained scikit-learn
BSD-3-Clause notices. src/sklearn_imputer_estimators.f90 supplies original MIT
native ownership and estimator dispatch adapters. The existing forest body
was moved unchanged from sklearn_ensemble.f90 into sklearn_forest_core.f90;
its upstream attribution and licenses remain applicable. The public ensemble
module retains its exports. No external dependency or algorithm is added.

### IterativeImputer constructor, parameter and name integration (2026-12-12)

Typed constructor/nested parameter controls and fitted feature-name validation
follow sklearn 1.6.1 impute/_iterative.py and utils/validation.py under retained
scikit-learn BSD-3-Clause notices. Native constructor-copy/reset integration,
owned mutable search transform delegation and deferred-length string storage
are original MIT contributions. Existing numerical imputation and regressor
implementations retain their attribution. No dependency or algorithm is added.

### IterativeImputer compositions and mutable evaluation (2026-12-12)

Composition fit/fit_transform, names, responses and scoring follow sklearn 1.6.1
impute/_iterative.py, pipeline.py and compose/_column_transformer.py under the
retained scikit-learn BSD-3-Clause notices. New internal iterative adapters,
mutable typed dispatch and owned recursive RNG evaluation are original MIT
contributions. Existing numerical estimators and attribution are unchanged;
no dependency or additional algorithm is introduced.


### Stateful Pipeline search scoring (2026-12-12)

Fold evaluation and processed-response reuse follow sklearn 1.6.1
model_selection/_validation.py, metrics/_scorer.py and utils/_response.py
under the retained scikit-learn BSD-3-Clause notices. Typed mutable-owner
routing, response-cache storage and best-estimator query adapters are
original MIT contributions. Existing estimator licenses and attribution
remain applicable. No additional dependency or algorithm is introduced.


### Frozen stateful transformer delegation (2026-12-12)

Frozen no-op fitting, live target transforms, cloning and feature-name
contracts follow sklearn 1.6.1 frozen/_frozen.py, impute/_iterative.py,
pipeline.py and compose/_column_transformer.py under retained scikit-learn
BSD-3-Clause notices. Typed fitted-state recognition, mutable storage bridges
and native string/ownership adapters are original MIT contributions.
Existing estimator and numerical backend attribution remains applicable;
no additional dependency or algorithm is introduced.


### Logistic defaults and public log probabilities (2026-12-12)

Constructor defaults and predict_log_proba contracts follow sklearn 1.6.1
linear_model/_logistic.py under retained scikit-learn BSD-3-Clause notices.
The dense/CSR typed bindings and floating-point-state-preserving log adapter
are original MIT contributions. Existing solver/numerical backend licenses
and attribution remain applicable; no dependency or algorithm is imported.


### Mutable frozen predictor delegation (2026-12-12)

Live frozen prediction/scoring and Pipeline delegation follow sklearn 1.6.1
frozen/_frozen.py, pipeline.py, metrics/_scorer.py and model_selection/_search.py
under retained scikit-learn BSD-3-Clause notices. New mutable storage/metadata
protocols, probability-list storage separation and typed dense/CSR adapters are
original MIT contributions. Existing numerical backends and licenses remain
applicable. No additional dependency or estimator algorithm is introduced.


### Stateful transformed-target queries (2026-12-12)

Target inverse/rank/scoring behavior, regressor cloning, frozen fitting and
search response caching follow sklearn 1.6.1 compose/_target.py, frozen/_frozen.py,
pipeline.py, metrics/_scorer.py and model_selection/_search.py, under the
retained scikit-learn BSD-3-Clause notices. The explicit mutable Fortran
bindings, live-owner delegation and typed dense/CSR adapters are original MIT
contributions. Existing estimator/backend attribution remains applicable.
No additional dependency or estimator algorithm is imported.


### Composed SequentialFeatureSelector bases (2026-12-12)

Candidate/fold cloning, supervised Pipeline fitting and scoring follow sklearn
1.6.1 feature_selection/_sequential.py, model_selection/_validation.py,
pipeline.py, metrics/_scorer.py and utils/_response.py under the retained
scikit-learn BSD-3-Clause notices. Native protocol/storage bindings and mutable
fold ownership adapters are original MIT contributions. Existing estimator
and numerical-backend attribution remains applicable. No additional algorithm
or dependency is imported.


### Target-free selector and density Pipeline delegation (2026-12-12)

Target-optional selection, fold/error behavior, Pipeline delegation and density
score/sample contracts follow sklearn 1.6.1 feature_selection/_sequential.py,
model_selection/_validation.py, pipeline.py, neighbors/_kde.py, and
frozen/_frozen.py, under the retained scikit-learn BSD-3-Clause notices. Native
recursive entry points, mutable ownership/storage adapters, target-free fit
bridges and density clone/metadata integration are original MIT contributions.
Existing numerical-backend attribution remains applicable. No new external
algorithm or dependency is imported.


### Label-preserving named clustering scorers (2026-12-12)

Label-domain and named scoring contracts follow sklearn 1.6.1
metrics/cluster/_supervised.py, metrics/_scorer.py, feature_selection/_sequential.py,
feature_selection/_rfe.py, model_selection/_validation.py and _search.py under
retained scikit-learn BSD-3-Clause notices. Original typed label routing,
public scorer bindings and mutable prepared-response adapters are MIT
contributions. Existing numerical metric/backend attribution remains applicable;
no external algorithm or dependency is imported.


Recursive selector missing-value delegation (2026-12-12): native typed
adapters follow scikit-learn 1.6.1 feature_selection/_rfe.py,
feature_selection/_base.py, tree/_classes.py and ensemble/_forest.py.
The existing scikit-learn BSD-3-Clause notice applies to these adaptations;
original Fortran dispatch and tests are MIT. Upstream notices are retained.


Histogram/bagging recursive selector adapters (2026-12-12) follow
scikit-learn 1.6.1 feature_selection/_rfe.py and _base.py, ensemble/_bagging.py,
ensemble/_hist_gradient_boosting/gradient_boosting.py, and base.py cloning
semantics. Existing scikit-learn BSD-3-Clause notices remain in force.
Original typed dispatch, constructor-copy helpers and tests are MIT.


Sequential ensemble missing-value adapters (2026-12-12) follow scikit-learn
1.6.1 feature_selection/_sequential.py, feature_selection/_base.py and
ensemble/_bagging.py tag/clone behavior. The existing scikit-learn
BSD-3-Clause notice applies. Native typed tag/override dispatch and tests
are original MIT integration; all upstream notices remain retained.


Frozen ensemble composition adapters (2026-12-12) follow scikit-learn 1.6.1
frozen/_frozen.py, feature_selection/_sequential.py, utils/_tags.py and
model_selection/_validation.py. The existing scikit-learn BSD-3-Clause notice
applies. Native typed metadata/tag bridges and quiet-NaN scoring recovery
are original MIT integration; upstream notices remain retained.


Frozen supervised score/response adapters (2026-12-12) follow scikit-learn
1.6.1 frozen/_frozen.py, pipeline.py, base.py, metrics/_classification.py,
metrics/_regression.py and linear_model/_glm/glm.py. Existing scikit-learn
BSD-3-Clause notices remain in force. Original typed read-only bridges and
Fortran integration/tests are MIT; upstream notices remain retained.


SelectFromModel ensemble/missing-value adapters (2026-12-13) follow
scikit-learn 1.6.1 feature_selection/_from_model.py,
feature_selection/_base.py and utils/_tags.py. Existing scikit-learn
BSD-3-Clause attribution remains in force. Native typed dispatch,
cloning adapters and integration tests are original MIT contributions.


SelectFromModel SVM coefficient adapters (2026-12-13) follow scikit-learn
1.6.1 feature_selection/_from_model.py, feature_selection/_base.py and
svm/_base.py/_classes.py, including the sparse-coefficient callback
workaround. Existing scikit-learn, LIBSVM and LIBLINEAR BSD notices remain
retained. Native typed dispatch and integration tests are MIT contributions.


SelectFromModel quantile/prefit coefficient adapters (2026-12-13) follow
scikit-learn 1.6.1 feature_selection/_from_model.py,
feature_selection/_base.py and linear_model/_quantile.py. Existing
scikit-learn BSD-3-Clause notices remain retained. Native typed dispatch,
metadata adapters and integration tests are original MIT contributions.


SelectFromModel Pipeline importance adapters (2026-12-13) follow
scikit-learn 1.6.1 feature_selection/_from_model.py,
feature_selection/_base.py and pipeline.py. Existing scikit-learn
BSD-3-Clause notices remain retained. Native typed importance bridges,
read-only delegation and integration tests are MIT contributions.


Recursive-selector Pipeline adapters (2026-12-13) follow scikit-learn 1.6.1
feature_selection/_rfe.py, feature_selection/_base.py, pipeline.py and
metrics/_scorer.py. Existing scikit-learn BSD-3-Clause notices remain
retained. Native typed fit/response/importance bridges, recursive dispatch
and integration tests are original MIT contributions.


Fitted target-wrapper importance adapters (2026-12-13) follow scikit-learn
1.6.1 compose/_target.py, feature_selection/_from_model.py,
feature_selection/_base.py and feature_selection/_rfe.py. Existing
scikit-learn BSD-3-Clause notices remain retained. Native typed estimator
protocol methods, read-only path lookup and integration tests are original
MIT contributions.


Frozen-estimator importance delegation (2026-12-13) follows scikit-learn
1.6.1 frozen/_frozen.py, feature_selection/_from_model.py and
feature_selection/_base.py. Existing scikit-learn BSD-3-Clause notices remain
retained. Native typed importance readers, metadata adapters and integration
tests are original MIT contributions.


Composed IterativeImputer base adapters (2026-12-13) follow scikit-learn 1.6.1
impute/_iterative.py, pipeline.py, compose/_target.py and frozen/_frozen.py.
Existing scikit-learn BSD-3-Clause notices remain retained. Native combined
prediction/uncertainty protocols, typed clone dispatch and tests are original
MIT contributions.


Dummy predictive uncertainty and sparse posterior adapters (2026-12-13)
follow scikit-learn 1.6.1 dummy.py, impute/_iterative.py and pipeline.py.
Existing scikit-learn BSD-3-Clause notices remain retained. Native typed
rank/storage methods, sparse dispatch and validation are original MIT
contributions.


Configured RANSAC estimator dispatch (2026-12-13) follows scikit-learn 1.6.1
linear_model/_ransac.py, pipeline.py, linear_model/_base.py and _ridge.py.
Existing scikit-learn BSD-3-Clause attribution remains retained. Native typed
estimator storage, callback/rank adapters, clone integration and tests are
original MIT contributions.


RANSAC estimator-owned feature validation (2026-12-13) follows scikit-learn
1.6.1 linear_model/_ransac.py and the existing estimator-specific validation
contracts. Existing scikit-learn BSD-3-Clause notices remain retained. Native
shape/storage dispatch and integration validation are original MIT contributions.


Direct scalar RANSAC base integration (2026-12-13) follows scikit-learn 1.6.1
linear_model/_ransac.py, _bayes.py, _huber.py and _glm/glm.py constructor,
fit/predict and score contracts. Their BSD-3-Clause notices remain retained;
native typed cloning, dispatch and integration validation are MIT additions.


Shared coordinate streams and RANSAC ElasticNet/Lasso (2026-12-13) follow
scikit-learn 1.6.1 linear_model/_ransac.py, _coordinate_descent.py and
_cd_fast.pyx, with the existing NumPy RandomState compatibility layer.
Existing sklearn/NumPy notices remain retained. Native optional RNG forwarding,
constructor cloning and validation plumbing are original MIT contributions.


Shared Ridge streams and direct RANSAC SAG/SAGA integration (2026-12-13)
follow sklearn 1.6.1 linear_model/_ransac.py, _ridge.py, _sag.py and the
existing SAG/dataset Cython contracts. Existing sklearn/NumPy notices remain
retained. Native optional RNG forwarding, typed dispatch and integration
validation are original MIT contributions.


Direct RANSAC SVM/quantile integration and LinearSVR stream forwarding
(2026-12-13) follow sklearn 1.6.1 linear_model/_ransac.py, _quantile.py,
svm/_classes.py and _base.py. Existing sklearn, LIBSVM, LIBLINEAR and NumPy
notices remain retained. Native constructor cloning, typed bridges and
integration validation are original MIT contributions.


Direct RANSAC neighbor/kernel/dummy integration (2026-12-13) follows
sklearn 1.6.1 linear_model/_ransac.py, neighbors/_regression.py, _base.py,
kernel_ridge.py and dummy.py. Existing sklearn/NumPy/SciPy notices remain
retained. Native constructor cloning, rank/query adapters and integration
validation are original MIT contributions.

KernelRidge upper Cholesky reuses lbfgsb_linpack_module:dpotrf_upper, including
its attributed LAPACK/OpenBLAS reciprocal scaling and reduction conventions.
The existing LICENSES/OpenBLAS-potf2-BSD.txt and LICENSES/OpenBLAS-LICENSE
notices apply; typed RANSAC integration and the regression fixture are MIT.

The multi-target KernelRidge forward triangular solve reuses the same
vendor module's attributed dtrsm_upper_transpose. Reverse triangular packing
boundaries and fused updates follow its OpenBLAS generic TRSM conventions
(University of Texas at Austin, 2009/2010; LICENSES/OpenBLAS-potf2-BSD.txt).
Typed matrix adapters and regression integration are original MIT code.

NumPy pairwise sigmoid kernels use a Fortran translation of NumPy 2.2.6
`numpy/_core/src/umath/loops_hyperbolic.dispatch.c.src` SIMD f64 tanh. Its
lookup table and FMA polynomial derive from NumPy/SVML
`linux/avx512/svml_z0_tanh_d_la.s`, Copyright (C) 2023 Intel Corporation,
SPDX-License-Identifier BSD-3-Clause. NumPy Developers' BSD terms and the
Intel copyright/SPDX notice are retained in LICENSES/numpy-SVML-LICENSE;
LICENSES/numpy-COPYING also applies. The scalar typed adapter is original MIT.
Upstream: https://github.com/numpy/numpy/blob/v2.2.6/numpy/_core/src/umath/loops_hyperbolic.dispatch.c.src
This implementation is used by pairwise dispatch and public sigmoid kernels;
LIBSVM's internal dense kernel retains its separate existing arithmetic.


## Direct RANSAC CART and ExtraTree composition

Constructor cloning and shared RandomState consumption follow sklearn 1.6.1
linear_model/_ransac.py, base.py and tree/_classes.py, reusing the existing
attributed tree/_splitter.pyx, _criterion.pyx and _utils.pyx numerical code.
The sklearn BSD notice remains in LICENSES/scikit-learn-COPYING. Typed
constructor-copy, dense/CSR/CSC shared-stream entry points and RANSAC dispatch
are original MIT adapters. No external learning algorithm is introduced.


## Direct RANSAC forest composition

Constructor cloning and mutable RandomState/warm-start seed consumption follow
sklearn 1.6.1 linear_model/_ransac.py, base.py and ensemble/_forest.py. Existing
attributed tree and forest numerical kernels are reused; sklearn BSD notices
remain in LICENSES/scikit-learn-COPYING. Typed constructor-copy, shared-stream
dense/CSR/CSC adapters and direct RANSAC dispatch are original MIT integration.


CSC PCA/TruncatedSVD storage adapters follow scikit-learn 1.6.1's
`sklearn/decomposition/_pca.py`, `_base.py`, `_truncated_svd.py` and sparse
input validation contracts. These original MIT adapters reuse existing
attributed numerical implementations; scikit-learn's BSD-3-Clause attribution
and the existing SciPy/ARPACK notices continue to apply.


Randomized TruncatedSVD variance and raw sparse moment semantics follow
scikit-learn 1.6.1 decomposition/_truncated_svd.py and utils/sparsefuncs_fast.pyx.
The original MIT estimator bridge reuses the existing attributed sparse moment
implementation and quiet IEEE arithmetic. Retained scikit-learn BSD-3-Clause
terms apply to translated numerical routines as previously documented.


IncrementalPCA CSC batching, sparse inverse transformation and thin wide-update
adapters follow scikit-learn 1.6.1 decomposition/_incremental_pca.py and
decomposition/_base.py. Original MIT adapters reuse the existing native Jacobi
SVD and sparse converters; translated sklearn algorithms retain the previously
recorded BSD-3-Clause attribution. The LAPACK diagnostic experiment was not
adopted as a new runtime or solver dependency.


Randomized spectral co-/biclustering controls and SVD dispatch follow
scikit-learn 1.6.1 cluster/_bicluster.py and utils/extmath.py. Original MIT
adapters reuse the existing attributed randomized SVD and centroid kernels;
the previously retained scikit-learn BSD-3-Clause notices apply. No new
external runtime or vendored dependency is introduced.


ARPACK spectral co-/biclustering follows scikit-learn 1.6.1
cluster/_bicluster.py and SciPy 1.15.3 sparse/linalg/_eigen/_svds.py:
smaller-side normal operators, QR/posterior SVD, ascending selected triplets,
discard order, Lanczos basis control and separate legacy RNG consumption.
Original MIT adapters reuse the existing attributed ARPACK-NG, reference
LAPACK, QR/SVD and centroid implementations. Previously retained scikit-learn,
SciPy, ARPACK-NG and LAPACK BSD notices continue to apply; no new vendored
dependency or external runtime is introduced.


Sparse spectral co-/biclustering follows scikit-learn 1.6.1
cluster/_bicluster.py and base.py BiclusterMixin, utils/validation.py,
utils/extmath.py, and SciPy 1.15.3 sparse/_compressed.py and _data.py compressed
normalization/reduction conventions. Original MIT CSR/CSC dispatch, owned
diagnostics, projections and getter adapters reuse the previously attributed
randomized SVD, ARPACK, centroid and sparse helper kernels. Existing sklearn,
SciPy, ARPACK-NG and LAPACK BSD notices remain applicable. No new external
runtime or vendored dependency is introduced; the project remains MIT.


Fixed spectral centroid initialization follows scikit-learn 1.6.1
cluster/_bicluster.py BaseSpectral._k_means and cluster/_kmeans.py array-valued
init, finite/shape validation and single-initialization rules. Original MIT
typed-array adapters reuse the previously attributed KMeans and MiniBatchKMeans
kernels. Existing sklearn/NumPy BSD notices remain applicable. The diagnostic
LAPACK SVD candidate was not adopted; no new runtime or vendored dependency is
introduced. The project MIT license and existing third-party notices remain.


FactorAnalysis economy SVD follows scikit-learn 1.6.1
decomposition/_factor_analysis.py and SciPy 1.15.3 linalg/_decomp_svd.py
full_matrices=False semantics. The original MIT sklearn_economy_svd adapter
reuses namespaced LAPACK DGESDD already present in vendor/lapack-svd, including
its retained reference LAPACK and OpenBLAS BSD notices. Existing sklearn and
SciPy notices apply. No new vendored source or external runtime is introduced;
the project remains MIT with the retained third-party conditions.


FactorAnalysis polar rotations follow scikit-learn 1.6.1
decomposition/_factor_analysis.py _ortho_rotation and NumPy 2.2.6 SVD/power
conventions. Original MIT internal adapters reuse the existing attributed
namespaced LAPACK DGESDD and float64 libm runtime. Existing sklearn, NumPy,
LAPACK and OpenBLAS BSD notices remain applicable; no new vendored source or
external runtime is introduced. The project remains MIT.


The randomized_svd gesvd option also uses Reference LAPACK 3.12.0 DGESVD,
converted to free-form Fortran and namespaced fsk_svd_dgesvd. Upstream BSD
conditions are retained in vendor/lapack-svd/LICENSE; the pinned source/archive
and adapted hashes are in vendor/lapack-svd/GESVD-PROVENANCE.json. The importer
adds this routine without rewriting existing attributed dependencies.


The randomized symmetric eigensolver in src/sklearn_randomized_eigsh.f90
translates scikit-learn 1.6.1 utils/extmath.py _randomized_eigsh (BSD-3-Clause).
The upstream copyright and license are retained in LICENSES/scikit-learn-COPYING.
Original Fortran result/storage/RNG adapters remain under the project MIT license.

## LAPACK symmetric EVR decomposition for RidgeCV

The internal symmetric_eigh adapter uses the Reference LAPACK 3.12.0 DSYEVR
transitive closure, incrementally retained under vendor/lapack-svd/src with
fsk_svd_ names. These 36 added upstream routines retain the LAPACK BSD conditions
in vendor/lapack-svd/LICENSE. Existing adapted BLAS/helpers are reused without
rewriting their files. The integration adapter and CSC/CSR traversal remain MIT.

Upstream source: https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.12.0/SRC/dsyevr.f
Pinned archive: https://codeload.github.com/Reference-LAPACK/lapack/tar.gz/refs/tags/v3.12.0
Archive SHA-256: eac9570f8e0ad6f30ce4b963f4f033f0f643e7c3912fc9ee6cd99120675ad48b

vendor/lapack-svd/EIGH-PROVENANCE.json records the original and converted hashes,
namespace map, reused definitions, retained license hash and source URL.
Reproduce with validation/import_eigh_lapack.py. Fixed source was converted to
free form; upstream comments, literals and numerical tokens are retained.
Unicode comments are stored as UTF-8. This numerical dependency supports
existing sklearn RidgeCV Gram/covariance paths; it adds no runtime dependency.

## RidgeCV sparse products and moment-order adapters

sklearn_ridge_sparse_moments implements native CSR traversal following SciPy
1.15.3 DIA/CSR/CSC multiplication and sklearn 1.6.1 sparse RidgeGCV moments.
The implementation is original Fortran MIT integration. Relevant upstream
sparsetools and sklearn BSD conditions are retained in
LICENSES/scipy-sparsetools-BSD, LICENSES/scipy-COPYING and
LICENSES/scikit-learn-COPYING. Existing OpenBLAS BSD DDOT adapters supply the
square-root-weight and feature-mean dot products. No upstream source bodies or
new runtime dependencies were imported for this addition.


### RidgeCV preprocessing reduction adapters

Original MIT real64 adapters follow scikit-learn 1.6.1 `_preprocess_data` and
NumPy 2.2.6 weighted averages and contiguous pairwise sums. Dense multi-column
means follow C-contiguous sample-axis accumulation; targets and single columns
use pairwise reductions. Existing sklearn and NumPy BSD notices in LICENSES
apply to the referenced algorithms; no additional runtime dependency is added.


### Dense RidgeCV SVD reduction integration

The MIT dense leave-one-out integration reuses the attributed NumPy/sklearn
preprocessing adapters and OpenBLAS DDOT lanes for intercept normalization.
Default-error scores use NumPy-style contiguous pairwise sums. Existing
NumPy, scikit-learn and OpenBLAS BSD notices are retained in LICENSES; no
new upstream source bodies or runtime dependency are added.


### NumPy matrix-vector layout adapters in dense RidgeCV

Original MIT shape/layout integration follows NumPy 2.2.6 cblasfuncs.c
(https://github.com/numpy/numpy/blob/v2.2.6/numpy/_core/src/common/cblasfuncs.c),
with reference provenance in validation/numpy_matvec_reference.json. Retained
LICENSES/numpy-COPYING applies to the referenced dispatch. The integration
reuses existing attributed OpenBLAS 0.3.29 DDOT and GEMV translations, including
scalar AXPY behavior, with their retained BSD notices. No new upstream kernel
bodies or runtime dependency are added.


### RidgeCV eigen/covariance product integration

The MIT spectral integration reuses the NumPy/OpenBLAS layout adapters for
Gram projections and dual products, covariance solves and dense coefficient
recovery. An original adapter follows sklearn 1.6.1 `_decomp_diag`, retaining
NumPy 2.2.6 strided-factor reduction and separate product rounding. Existing
sklearn, NumPy and OpenBLAS BSD notices in LICENSES are retained. No new
upstream kernel bodies or runtime dependency are added.


### RidgeCV weighted covariance product

Original MIT layout integration translates the OpenBLAS 0.3.29 SkylakeX small
NT and generic 16x2 accumulation/dispatch rules for sklearn RidgeGCV weighted
factor products. Copyright 2021 and 2011-2023 The OpenBLAS Project and the
University of Texas at Austin 2009/2010 notices are retained in
LICENSES/OpenBLAS-covariance-BSD and LICENSES/OpenBLAS-level3-BSD. Pinned
reference paths, URLs and hashes are in validation/ridge_covariance_reference.json.
No assembly or external BLAS runtime is required by this Fortran adapter.


### RidgeCV batched sparse leverage

Original MIT sparse-batch/layout integration follows scikit-learn 1.6.1
_RidgeGCV._sparse_multidot_diag and NumPy 2.2.6 C-order dot dispatch.
OpenBLAS 0.3.29 SkylakeX NN small-kernel and generic reduction rules retain
Copyright 2021 The OpenBLAS Project and existing upstream notices in
LICENSES/OpenBLAS-covariance-BSD and LICENSES/OpenBLAS-level3-BSD.
Eight pinned reference files are listed in validation/ridge_leverage_reference.json.
No external BLAS runtime or assembly dependency is added.


### Supervised neighbor fitted queries

Original MIT owned query/graph adapters expose the sklearn 1.6.1
neighbors/_base.py KNeighborsMixin and RadiusNeighborsMixin contracts on
existing supervised neighbor counterparts. They reuse the existing attributed
dense/CSR query engines. Ragged radius rows retain distances and one-based
indices, including empty rows. Existing sklearn BSD notices remain in
LICENSES/scikit-learn-COPYING; no external code or runtime is added.


### Extended supervised neighbor metrics

Original MIT dispatch adapters expose ten additional dense metrics already
translated in the existing attributed sklearn distance/query engines. Dense
supervised predictions share the fitted query and radius-graph paths for
these metrics, following sklearn 1.6.1 neighbors/_base.py, _classification.py
and _regression.py. Existing sklearn/SciPy BSD notices are retained. No
external kernel bodies, runtime dependency or non-sklearn algorithm is added.

Mixed dense-fit/CSR-query adapters additionally follow pinned DistanceMetric
CSR traversal in sklearn 1.6.1 metrics/_dist_metrics.pyx.tp and
_pairwise_distances_reduction/_datasets_pair.pyx.tp, with retained BSD notices.
Bray-Curtis exhausted-row reads are reproduced only within owned allocation
bounds; allocation-boundary fallbacks and fidelity limits are documented.


### Brute neighbor fallback metrics and missing-feature validation

Original MIT adapters expose the existing attributed SciPy/NumPy correlation,
Yule and nan_euclidean pairwise kernels through fitted neighbor queries and
the four supervised K/radius estimators. Dispatch, missing-feature tags and
fitted-versus-live metric validation follow sklearn 1.6.1 neighbors/_base.py,
_classification.py and _regression.py. Existing sklearn, SciPy and NumPy BSD
notices remain in force; no external kernel body or runtime dependency is
added. Native inputs continue rejecting infinities and retain finite target
validation; only the nan_euclidean feature tag permits NaNs.

The weighted classification mode follows sklearn 1.6.1 utils/extmath.py:
masked per-class sums, encoded-zero initialization and NaN-propagating
maximum counts. Its existing sklearn BSD notice is retained.


### Configured DistanceMetric neighbor objects

Original MIT typed adapters expose existing attributed sklearn DistanceMetric
objects to fitted nearest-neighbor and supervised K/radius interfaces. Reduced
keys, metric snapshots, object tree validation and dispatch follow sklearn
1.6.1 neighbors/_base.py, _classification.py, _regression.py and the binary
KD/Ball tree templates. Kernels retain their sklearn/SciPy BSD notices. The
brute radius and optimized scalar/uniform classifier object rejections are
retained Source API behavior. No non-sklearn algorithm or external kernel body
is added. Native scalar/reduced bridges preserve the existing operation order
and avoid distance-root round trips before selection.


### Named neighbor metric parameter adapters

Original MIT typed records adapt sklearn 1.6.1 neighbors/_base.py named
metric_params resolution, owned fitted state and sparse/tree dispatch.
The classifier ClassMode adjustment and explicit mutable entry points follow
neighbors/_classification.py, including its constructor-p override and
nonempty-dictionary update. Existing attributed DistanceMetric kernels and
SciPy Mahalanobis operation-order helpers are reused; their sklearn/SciPy BSD
notices remain in force. The bounded larger-VI interpretation follows SciPy
1.15.3 spatial/distance.py and its Mahalanobis double wrapper. No non-sklearn
algorithm or new external kernel body is added.

Named ArgKmin sentinel handling follows scikit-learn 1.6.1
metrics/_pairwise_distances_reduction/_argkmin.pyx.tp: private Y heaps start
with index -1 while result heaps start with zero. Native queries expose their
one-based equivalents; supervised reductions reproduce NumPy negative-index
target lookup. Native CSR graph construction rejects invalid indices instead
of passing them to an unchecked sparse scatter. The existing sklearn BSD
notice and NumPy attribution apply; these typed safety adapters are MIT.


### Neighbor graph transformer metric adapters

The expanded KNeighborsTransformer/RadiusNeighborsTransformer dispatch and
fitted metric semantics follow scikit-learn 1.6.1 neighbors/_graph.py and
neighbors/_base.py under the retained scikit-learn BSD-3-Clause notice.
The typed Fortran parameter storage, shared query-engine adapters and validation
drivers are original MIT contributions. Numerical helpers retain their existing
scikit-learn, SciPy and NumPy attribution and license notices above.


### Graph transformer composition bridges

CSR-preserving graph transformer composition and clone/name/tag adapters are
original MIT contributions following scikit-learn 1.6.1 pipeline.py,
compose/_column_transformer.py, base.py and neighbors/_graph.py contracts.
The retained scikit-learn BSD-3-Clause notice and numerical helper notices apply.


### Graph transformer search parameters

Typed graph constructor updates and nested model-selection adapters follow
scikit-learn 1.6.1 base.py, neighbors/_graph.py and model_selection/_search.py
under the retained scikit-learn BSD-3-Clause notice. Owned DistanceMetric and
named-metric parameter values, Fortran dispatch and validation drivers are
original MIT contributions. Numerical helpers retain their existing notices.


### Supervised K-neighbor tree and parameter adapters

KNeighborsClassifier/KNeighborsRegressor constructor controls, backend dispatch,
metric-object precedence and clone behavior follow scikit-learn 1.6.1
neighbors/_base.py, _classification.py, _regression.py and base.py under the
retained BSD-3-Clause notice. Typed Fortran constructor/reset/search adapters
and validation drivers are original MIT contributions. Shared tree and scalar
numerical helpers retain their existing sklearn, SciPy and NumPy notices.


### Supervised radius-neighbor backends and typed controls

RadiusNeighborsClassifier/RadiusNeighborsRegressor fitted-backend dispatch,
constructor cloning and outlier/metric controls follow scikit-learn 1.6.1
neighbors/_base.py, _classification.py, _regression.py and base.py under the
retained BSD-3-Clause notice. Fortran typed adapters and validation consumers
are original MIT contributions; existing numerical helper notices still apply.


### LocalOutlierFactor metric and inherited neighbor methods

LOF constructor metric parameters, metric objects, fitted neighbor distances,
novelty response ordering and NaN label comparisons follow scikit-learn 1.6.1
neighbors/_lof.py and _base.py under the retained BSD-3-Clause notice. Owned
Fortran metric snapshots, sparse adapters and validation programs are original
MIT contributions. Existing tree, distance and reduction notices still apply.


### KernelDensity BallTree metrics and typed metric parameters

KernelDensity automatic tree selection, supported metric names, named metric
parameters, callback distances and search controls follow scikit-learn 1.6.1
neighbors/_kde.py, _ball_tree.pyx.tp and metrics/_dist_metrics.pyx.tp under the
retained BSD-3-Clause notice. Fortran owned parameter/callback storage, internal
scalar bridge and typed constructor/search adapters are original MIT work.
Existing kernel, tree, sampling and numerical helper notices still apply.

### DBSCAN metric parameters and callable adapters

`src/sklearn_dbscan.f90` and `src/sklearn_dbscan_search.f90` additionally adapt scikit-learn 1.6.1 `cluster/_dbscan.py` and `neighbors/_base.py` metric selection, radius neighborhoods and constructor contracts, under the retained scikit-learn BSD notice. Typed procedure-pointer parameters, owned CSR callback rows and native constructor dispatch are original MIT contributions.

### OPTICS metric parameters and backend controls

`src/sklearn_optics.f90` and `src/sklearn_optics_search.f90` additionally adapt scikit-learn 1.6.1 `cluster/_optics.py`, `neighbors/_base.py` and `metrics/pairwise.py` core-neighbor, radius, parameter forwarding and constructor contracts under the retained sklearn BSD notice. Typed storage, bounded native query adapters and parameter dispatch are MIT contributions. Existing SciPy distance-kernel notices remain applicable.

OPTICS reachability also reuses the existing original MIT `sklearn_robust_math.c` scalar power adapter for SciPy Windows-wheel Minkowski arithmetic in `sklearn_pairwise_distances.f90`. The SciPy 1.15.3 `spatial/src/distance_metrics.h` Minkowski transform and scalar accumulation contracts retain the existing SciPy BSD attribution; no SciPy binary is linked.

### OPTICS callable estimator and CSR graphs

OPTICS callable-metric estimator, graph and constructor behavior additionally follows sklearn 1.6.1 `cluster/_optics.py` and `neighbors/_base.py` under the retained sklearn BSD notice. Typed procedure associations, CSR vector wrappers, clone dispatch and callback parameter storage are original MIT contributions. Existing DistanceMetric and pairwise-distance notices continue to apply.

### HDBSCAN metric parameters and callbacks

HDBSCAN named-metric parameters, callable pairwise distances and weighted medoid distance forwarding additionally follow sklearn 1.6.1 `cluster/_hdbscan/hdbscan.py` and `metrics/pairwise.py`. The existing sklearn BSD notice, HDBSCAN component notice and SciPy scalar-distance notices apply. Typed procedure associations, parameter storage and native dispatch in `sklearn_hdbscan_search.f90` are original MIT contributions.

### Callable agglomeration connectivity

AgglomerativeClustering and FeatureAgglomeration callable-connectivity resolution and constructor behavior additionally follow sklearn 1.6.1 `cluster/_agglomerative.py` and `_feature_agglomeration.py` under the retained sklearn BSD notice. Owned dense/CSR callback results, typed callback/CSR parameters and native clone/search dispatch are MIT contributions. Existing hierarchy, SciPy and NumPy notices continue to apply.

FeatureAgglomeration transformer composition and generated feature names follow
sklearn 1.6.1 pipeline.py, compose/_column_transformer.py, pipeline.FeatureUnion,
and base.ClassNamePrefixFeaturesOutMixin (retained scikit-learn BSD notice).
The native dispatch and owned pooling callback parameters are MIT contributions.

Agglomerative callable distances follow sklearn 1.6.1 cluster/_agglomerative.py,
metrics/pairwise.py paired_distances and utils/graph.py connectivity completion,
and SciPy hierarchy linkage (retained BSD notices). Native procedure interfaces,
typed parameters and sparse callback dispatch are original MIT contributions.

BIRCH transformer graphs, generated feature names and typed constructor search
follow sklearn 1.6.1 cluster/_birch.py, base.ClassNamePrefixFeaturesOutMixin,
pipeline.py and compose/_column_transformer.py (retained sklearn BSD notice).
Native dense/CSR protocol bindings and constructor adapters are MIT work.

BIRCH global fit_predict estimator dispatch and nested constructor searches
follow sklearn 1.6.1 cluster/_birch.py and base/model_selection clone contracts
(retained sklearn BSD notice). Owned estimator boxes and explicit Fortran
fit/reset adapters are original MIT contributions.

MeanShift stored seeds, constructor/search parameters and pipeline prediction
follow sklearn 1.6.1 cluster/_mean_shift.py, base/pipeline and model_selection
contracts (retained sklearn BSD notice). Native adapters are MIT contributions.

AffinityPropagation typed preferences, final pipelines and prediction/search
bridges follow sklearn 1.6.1 cluster/_affinity_propagation.py, pipeline.py,
base and model_selection contracts (retained sklearn BSD notice). Native
constructor, sparse storage and component-response adapters are MIT work.

SpectralClustering callable affinities, typed constructor controls, precomputed
search slicing and callback-preserving clones follow scikit-learn 1.6.1
cluster/_spectral.py, metrics/pairwise.py and model_selection/_validation.py.
The native procedure-pointer interfaces and typed search adapters are MIT work;
upstream BSD-3-Clause attribution remains in LICENSES/scikit-learn-COPYING.

SpectralEmbedding whole-input affinity callbacks and callback-preserving native
composition/search adapters follow scikit-learn 1.6.1 manifold/_spectral_embedding.py,
pipeline.py and model_selection/_validation.py. The owned dense/CSR callback
interface and typed parameter representation are original MIT contributions;
upstream BSD-3-Clause terms remain in LICENSES/scikit-learn-COPYING.

t-SNE callable distance metrics, callback-preserving constructor clones and
composed search dispatch follow scikit-learn 1.6.1 manifold/_t_sne.py,
metrics/pairwise.py and neighbors/_base.py. Native procedure pointers and
streaming CSR neighbor graph adapters are MIT contributions. Upstream BSD
attribution remains in LICENSES/scikit-learn-COPYING.

Isomap callable metric fitting, fitted callback snapshots, query transforms and
typed constructor/search integration follow scikit-learn 1.6.1 manifold/_isomap.py,
metrics/pairwise.py and neighbors/_base.py. Native callback bindings and storage
adapters are MIT contributions; upstream BSD attribution remains in
LICENSES/scikit-learn-COPYING.

Isomap neighbors_algorithm dispatch and fitted backend integration follow
scikit-learn 1.6.1 manifold/_isomap.py and neighbors/_base.py. The native owned
backend state and typed dispatch are MIT contributions; upstream KD/BallTree
and sklearn BSD attributions remain in this notice and LICENSES/.

LocallyLinearEmbedding neighbor backend fitting, explicit training queries,
live query parameters and composed typed backend searches follow scikit-learn
1.6.1 manifold/_locally_linear.py and neighbors/_base.py. Native owned estimator
state and dispatch adapters are MIT contributions; sklearn BSD attribution and
the retained tree/linear-algebra notices remain in LICENSES/ and this file.

SMACOF/MDS borrowed RandomState execution follows scikit-learn 1.6.1
manifold/_mds.py serial restart and explicit-initialization semantics. Native
legacy_random_state overloads and estimator method arguments are MIT adapters;
the upstream sklearn BSD and retained NumPy RNG notices remain applicable.

SpectralEmbedding functional/estimator borrowed RandomState interfaces follow
scikit-learn 1.6.1 manifold/_spectral_embedding.py and its ARPACK/LOBPCG RNG
semantics. These Fortran stream forwarding adapters are MIT contributions;
existing sklearn BSD and NumPy RNG notices continue to apply.

t-SNE borrowed RandomState initialization follows scikit-learn 1.6.1
manifold/_t_sne.py random/PCA/array initialization semantics. Optional native
legacy_random_state method arguments are MIT adapters; sklearn BSD, NumPy RNG
and existing randomized-SVD attributions remain in this notice and LICENSES/.

The Barnes-Hut zero probability-ratio log guard retains sklearn float32
underflow-to-negative-infinite cost behavior in checked native builds.

SpectralClustering borrowed RandomState function/method adapters follow sklearn
1.6.1 cluster/_spectral.py and manifold/_spectral_embedding.py, sharing one RNG
through eigensolving and label assignment. Native Fortran stream interfaces are
MIT contributions; existing sklearn BSD, NumPy RNG and solver notices apply.

Isomap typed metric_params ownership, effective metric/backend resolution and
search adapters follow sklearn 1.6.1 manifold/_isomap.py and neighbors/_base.py.
Native typed storage/dispatch are MIT contributions; upstream sklearn BSD and
existing DistanceMetric/KDTree/BallTree attributions continue to apply.

t-SNE typed metric_params exact distances and Barnes-Hut neighborhood dispatch
follow sklearn 1.6.1 manifold/_t_sne.py, metrics/pairwise.py and neighbors/_base.py.
Native typed ownership and search/clone adapters are MIT contributions; sklearn
and retained SciPy distance/neighbor BSD notices continue to apply.

CSC overloads for KernelPCA, Isomap, TSNE, SpectralEmbedding and
SpectralClustering follow sklearn 1.6.1 sparse-validation/conversion behavior.
Native owned CSC-to-CSR method adapters are MIT contributions and reuse the
existing attributed SciPy compressed-format conversion and sklearn solvers.

PCA borrowed RandomState adapters follow sklearn 1.6.1 decomposition/_pca.py
and its randomized-SVD and scipy.sparse.linalg.svds initialization contracts.
Native optional Fortran stream arguments are MIT contributions; retained
sklearn BSD, SciPy BSD and NumPy RNG notices continue to apply.

NeighborhoodComponentsAnalysis borrowed RandomState initialization and automatic
PCA dispatch follow sklearn 1.6.1 neighbors/_nca.py and decomposition/_pca.py.
The independent PCA module preserves the prior attributed numerical routines.
Native module organization and optional stream adapters are MIT contributions;
existing sklearn, SciPy, NumPy RNG and L-BFGS-B notices remain applicable.

TruncatedSVD borrowed RandomState method adapters follow sklearn 1.6.1
decomposition/_truncated_svd.py, randomized_svd and _init_arpack_v0.
Native optional stream arguments are MIT contributions. Existing sklearn BSD,
SciPy SVD/ARPACK and NumPy RNG notices apply; native full SVD remains an extension.

NMF borrowed RandomState initialization, shuffled coordinate descent, transforms
and functional overloads follow sklearn 1.6.1 decomposition/_nmf.py. Shared
initializer stream plumbing is an MIT contribution; integer MiniBatchNMF paths
retain their existing behavior. Existing sklearn BSD, NumPy RNG and randomized
SVD notices continue to apply.

NMF direct CSC methods and functional overloads follow sklearn 1.6.1
decomposition/_nmf.py and sparse validation in utils/validation.py. Native
owned CSC-to-CSR adapters are MIT contributions; existing sklearn, NumPy RNG
and SciPy compressed-format conversion notices continue to apply.

CD custom-initializer and functional fixed-H data validation follows the actual
sklearn 1.6.1 NMF acceptance of negative X on those routes. Estimator transform
raw-buffer validation remains distinct, following utils/validation.py.

CSC non-Frobenius MU storage ordering follows sklearn 1.6.1 _special_sparse_dot
and _multiplicative_update_w/_h: CSC data is zipped with CSR predictions. Native
optional ordered-data vectors reproduce that version-specific Source behavior
without changing CSR or dense solver paths. Existing sklearn BSD notice applies.

MiniBatchNMF CSC fit, partial_fit and transform adapters follow sklearn 1.6.1
decomposition/_nmf.py, including CSC-data/CSR-prediction ordering per batch.
Native owned conversion and ordered-data propagation are MIT contributions;
existing sklearn BSD, SciPy compressed storage and NumPy notices remain.

MiniBatchNMF borrowed random-state overloads follow scikit-learn 1.6.1
`decomposition/_nmf.py`, including NNDSVD randomized initialization and
integer-seed versus shared-stream refill behavior. Native Fortran adapters
are part of this MIT project; the upstream BSD and NumPy notices above apply.

DictionaryLearning, SparsePCA and dict_learning borrowed-stream adapters follow
scikit-learn 1.6.1 decomposition/_dict_learning.py and _sparse_pca.py, including
unused-atom resampling. Native adapters are MIT; retained upstream BSD notices
and NumPy random-generator attribution continue to apply.

MiniBatchDictionaryLearning, MiniBatchSparsePCA and dict_learning_online
shared-stream and callback adapters follow scikit-learn 1.6.1
decomposition/_dict_learning.py and _sparse_pca.py. Native adapters are MIT;
upstream BSD notices and NumPy RNG attribution remain applicable.

LatentDirichletAllocation CSC and borrowed-stream adapters follow scikit-learn
1.6.1 decomposition/_lda.py and _online_lda_fast.pyx. Native adapters are MIT;
retained sklearn BSD and NumPy legacy gamma/RNG notices continue to apply.

MLPClassifier and MLPRegressor CSC method adapters follow sklearn 1.6.1
neural_network/_multilayer_perceptron.py sparse-input validation and dispatch.
Native wrappers are MIT; existing sklearn BSD and optimizer/RNG notices remain.

BernoulliRBM CSC, borrowed constructor/sampling streams and unvalidated Gibbs
input adapters follow sklearn 1.6.1 neural_network/_rbm.py. Native adapters
are MIT; existing sklearn BSD, NumPy and SciPy numerical notices remain.

GaussianProcessRegressor borrowed fit and sampling streams follow sklearn 1.6.1
gaussian_process/_gpr.py. Native typed adapters are MIT; the existing sklearn BSD
and NumPy numerical notices continue to apply.

GaussianProcessClassifier borrowed streams and serial multiclass RNG cloning
follow sklearn 1.6.1 gaussian_process/_gpc.py and multiclass.py. Native typed
adapters are MIT with retained sklearn BSD and NumPy numerical attribution.

GPR/GPC post-initial-optimization restart-bound validation follows sklearn 1.6.1
gaussian_process/_gpr.py and _gpc.py. Native sequencing adapters remain MIT with
the existing sklearn BSD and numerical attribution retained.

MLPClassifier/MLPRegressor borrowed fitting streams follow sklearn 1.6.1
neural_network/_multilayer_perceptron.py, including initialization, split and
shuffle state sharing. Native adapters remain MIT with retained sklearn BSD,
NumPy and optimizer notices.

FastMCD/MinCovDet/EllipticEnvelope borrowed streams follow sklearn 1.6.1
covariance/_robust_covariance.py. Native stream adapters are MIT with existing
sklearn BSD and numerical notices retained.

IsolationForest borrowed streams and warm-fit draw ordering follow sklearn
1.6.1 ensemble/_iforest.py and _bagging.py under the retained sklearn BSD
notice. The per-call Fortran stream adapters are original MIT contributions;
existing NumPy RNG and tree numerical notices remain applicable.

Borrowed streams for make_biclusters/make_checkerboard follow sklearn 1.6.1
datasets/_samples_generator.py and its _shuffle helper. Existing sklearn BSD
and NumPy RNG/binomial notices remain; per-call native stream adapters are MIT.

Borrowed estimate_bandwidth streams follow sklearn 1.6.1 cluster/_mean_shift.py
and NumPy RandomState permutation semantics. Existing sklearn BSD and NumPy RNG
notices remain; the native per-call stream adapter is an MIT contribution.

Public RandomForest/ExtraTrees borrowed fit streams and pre-generated seed
batches follow sklearn 1.6.1 ensemble/_forest.py and _base.py under the retained
sklearn BSD notice. Native dense/CSR/CSC stream forwarding is an MIT contribution;
existing NumPy RNG and tree numerical notices remain applicable.

Classifier forest post-fit OOB target validation and published-cache timing
follow sklearn 1.6.1 ensemble/_forest.py under its retained BSD notice. The
validation-only ERROR STOP snapshot hook is original MIT test infrastructure.

BaggingClassifier/BaggingRegressor borrowed fit streams and batch seed ordering
follow sklearn 1.6.1 ensemble/_bagging.py and _base.py under retained sklearn BSD
terms. Dense/CSR/CSC adapters are MIT contributions; NumPy RNG notices remain.

AdaBoostClassifier/AdaBoostRegressor borrowed fit streams follow sklearn 1.6.1
ensemble/_weight_boosting.py and _base.py under the retained sklearn BSD terms.
Per-call dense/CSR/CSC adapters are MIT contributions; NumPy RNG notices remain.

DecisionTree/ExtraTree borrowed fit streams and cloned pruning streams follow
sklearn 1.6.1 tree/_classes.py, tree/_splitter.pyx and base.py under the retained
sklearn BSD terms. Native typed dense/CSR/CSC adapters are MIT contributions;
NumPy RNG notices remain.
Pruned-leaf missing-direction metadata follows tree/_tree.pyx _add_node and
_build_pruned_tree; the same retained sklearn BSD terms apply.

Unbounded CART/ExtraTree and forest depth defaults and typed None depth adapters
follow sklearn 1.6.1 tree/_classes.py, ensemble/_forest.py and base.py under the
retained sklearn BSD terms. Native integer sentinel/adapters are MIT contributions.
Explicit work-stack tree growth and pruning reconstruction follow the
DepthFirstTreeBuilder/_build_pruned_tree ordering in sklearn tree/_tree.pyx;
splitter mathematics remain from the existing retained BSD translation.

Typed None tree depth/leaf/feature search controls follow sklearn 1.6.1
tree/_classes.py, ensemble/_forest.py, ensemble/_gb.py and
ensemble/_weight_boosting.py under retained sklearn BSD terms. Native typed
parameter mappings and nested-search integration are MIT contributions.

RandomTreesEmbedding borrowed-stream target and tree-seed ordering follows
sklearn 1.6.1 ensemble/_forest.py and ensemble/_base.py under the retained
BSD license. The optional method-stream adapter is an MIT contribution.

RandomTreesEmbedding CSR/CSC input routing follows sklearn 1.6.1
ensemble/_forest.py and tree/_classes.py under retained BSD terms.
Owned-storage adapters and compressed path assembly are MIT contributions.

RandomTreesEmbedding composition, clone and typed search contracts follow
sklearn 1.6.1 ensemble/_forest.py, pipeline.py, compose/_column_transformer.py
and model_selection/_search.py (retained BSD terms). Typed adapters are MIT.

IsolationForest CSR/CSC fitting and CSC queries follow sklearn 1.6.1
ensemble/_iforest.py, ensemble/_bagging.py and tree/_splitter.pyx under
retained BSD terms. Owned sparse adapters are MIT contributions.

IsolationForest pipeline/search, outlier response and constructor clone contracts
follow sklearn 1.6.1 ensemble/_iforest.py, pipeline.py, base.py, metrics/_scorer.py
and model_selection/_search.py under retained BSD terms. Typed adapters are MIT.

SGDOneClassSVM pipeline/search adapters follow the scikit-learn 1.6.1
`linear_model/_stochastic_gradient.py`, `base.py`, `pipeline.py`,
`model_selection/_search.py`, and `metrics/_scorer.py` contracts.
The upstream BSD-3-Clause notice is retained in `LICENSES/scikit-learn-COPYING`;
typed Fortran composition, reset, and parameter adapters are MIT contributions.

OneClassSVM pipeline/search adapters follow scikit-learn 1.6.1
`svm/_classes.py`, `svm/_base.py`, `base.py`, `pipeline.py`,
`model_selection/_search.py` and `metrics/_scorer.py`. Upstream sklearn
BSD-3-Clause and LIBSVM notices remain in LICENSES. Typed Fortran composition
and parameter/reset adapters are MIT contributions.

EllipticEnvelope composition, cloning, parameter and scoring adapters follow
scikit-learn 1.6.1 `covariance/_elliptic_envelope.py`, `base.py`, `pipeline.py`,
`model_selection/_search.py` and `metrics/_classification.py`. The upstream
BSD-3-Clause notice remains in LICENSES/scikit-learn-COPYING. Typed Fortran
adapters are MIT contributions.

LocalOutlierFactor composition and mode-dependent method adapters follow
scikit-learn 1.6.1 `neighbors/_lof.py`, `neighbors/_base.py`, `base.py`,
`pipeline.py`, `model_selection/_search.py`, and `metrics/_scorer.py`.
The sklearn BSD-3-Clause notice is retained in LICENSES/scikit-learn-COPYING.
Typed Fortran composition, clone, storage and parameter adapters are MIT.

Frozen outlier state/response adapters follow scikit-learn 1.6.1
`frozen/_frozen.py`, `pipeline.py`, `base.py`, and the existing outlier
estimator contracts. The sklearn BSD-3-Clause notice is retained in
LICENSES/scikit-learn-COPYING. Typed live-reference, fitted-state and storage
adapters are MIT contributions.

Covariance composition, constructor and clone adapters follow scikit-learn
1.6.1 `covariance/_empirical_covariance.py`, `_shrunk_covariance.py`,
`_graph_lasso.py`, `_robust_covariance.py`, `base.py`, `pipeline.py`,
`frozen/_frozen.py` and `model_selection/_search.py`. The upstream
BSD-3-Clause notice remains in LICENSES/scikit-learn-COPYING. Typed Fortran
storage, fitted-state, reset and parameter adapters are MIT contributions.

Dummy constructor/reset adapters and explicit None parameter guards follow
scikit-learn 1.6.1 `dummy.py`, `base.py`, `pipeline.py` and
`model_selection/_search.py`. The BSD-3-Clause notice remains in
LICENSES/scikit-learn-COPYING. Typed Fortran scalar/array parameter storage
and constructor-only clone integration are MIT contributions.

TheilSen subset selection and shared random-state adapters follow sklearn
1.6.1 `linear_model/_theil_sen.py` and NumPy 2.2.6 RandomState choice/
permutation contracts. Existing sklearn and NumPy BSD notices remain in
LICENSES. The typed Fortran stream interface is an MIT contribution.

TheilSen subset least squares additionally uses namespaced LAPACK 3.12.0
DGELSS/DRSCL, with the retained BSD license in vendor/lapack-svd/LICENSE.
GELSS-PROVENANCE.json records original/converted hashes and the pinned archive;
SciPy 1.15.3 F2PY workspace and rcond defaults are preserved by the MIT adapter.

TheilSen dense prediction reuses the existing attributed OpenBLAS GEMV/DDOT
adapters to preserve NumPy 2.2.6 C-order matrix-vector accumulation.

TheilSen private Householder norms transcribe OpenBLAS 0.3.28 x86-64 nrm2.S
extended accumulation. University of Texas at Austin copyright and full BSD
conditions are retained in vendor/lapack-svd/OPENBLAS-NRM2-LICENSE and the
adapted source header. NRM2-PROVENANCE.json records the source URL and hashes.
Private TheilSen, OLS and BayesianRidge callers use this norm; shared LAPACK
factorization routines and their reference DNRM2 are not rewritten.

TheilSen spatial-median scalar reductions follow NumPy 2.2.6 pairwise
summation and SciPy 1.15.3 BLAS vector-norm conventions in sklearn 1.6.1
linear_model/_theil_sen.py. Existing upstream notices are retained; the
isolated typed median/reduction integration is an MIT contribution.


Unconstrained dense LinearRegression additionally uses the namespaced LAPACK
3.12.0 DGELSD/DLALSD/DLALSA/DLALS0 closure in vendor/lapack-svd. Original source,
conversion hashes and the bounds-only singular-value DLASET leading-dimension
adaptation are recorded in GELSD-PROVENANCE.json; the retained LAPACK BSD license
applies. The typed storage/workspace/IEEE adapter is an MIT contribution.

Bounded multi-target OLS prediction adapts OpenBLAS 0.3.29 SkylakeX small NT
GEMM accumulation and its size permit. Copyright (c) 2021, The OpenBLAS Project
and full BSD conditions are retained in OPENBLAS-SMALL-GEMM-LICENSE.
OLS-BLAS-PROVENANCE.json records the original kernel/permit/dispatch URLs and
hashes and local adaptation hash. Existing vector/GEMV notices still apply.


BayesianRidge additionally uses a private LAPACK 3.12.0 DGESDD entry with the
existing attributed SciPy/OpenBLAS 0.3.28 Householder norm callers. Shared
DGESDD and shared factorization sources are unchanged. SCIPY-SVD-PROVENANCE.json
records original, retained and private-source hashes and identifier renames.
The retained LAPACK BSD license and OPENBLAS-NRM2-LICENSE apply; the typed
storage/workspace/IEEE adapter is an original MIT contribution.


ARDRegression's EV-driver posterior pseudoinverse adds namespaced LAPACK
3.12.0 DSYEV/DORGTR/DORGQL/DORG2L/DSTEQR with their retained BSD license in
vendor/lapack-svd/LICENSE. PINVH-PROVENANCE.json records original, converted
and archive hashes. The integration follows scipy.linalg.pinvh's driver,
cutoff and eigenvector-column scaling conventions; existing upstream BSD
notices remain. The typed workspace/storage/IEEE adapter is original MIT.


ARDRegression posterior/residual operations now reuse the existing attributed
OpenBLAS DDOT/GEMV and bounded small-NT GEMM adapters, with their retained BSD
conditions and provenance in vendor/lapack-svd. Private EV callers reuse the
attributed SciPy/OpenBLAS Householder norm; ARD-EV-PROVENANCE.json records their
retained LAPACK source and private-copy hashes. LAPACK BSD and the existing
OPENBLAS-NRM2-LICENSE/OPENBLAS-SMALL-GEMM-LICENSE apply. Shared routines are
unchanged; the scoped typed integration is an MIT contribution.
