# API conventions and recipes

## CSC row norms

`values=row_norms(x,squared)` accepts owned real64 CSC storage through
`sklearn_numeric_extmath`, `sklearn_extmath` and the facade. The optional logical
`squared` defaults to false. CSC entries are stably converted to CSR, then
squared and accumulated individually in stored row order. Duplicate coordinates
are not coalesced: stored `3` and `-4` at one coordinate contribute 25 to the
squared norm. Implicit zeros contribute nothing and inactive capacity is ignored.

Raw input storage remains unchanged. NaNs propagate and direct squaring may
overflow to infinity, as in Source; caller IEEE state is preserved. Empty rows
return positive zero. No dense matrix is allocated. Run the public example with
`fpm run --example csc_norms`.

## CSC single-source graph paths

`lengths=single_source_shortest_path_length(graph,source,cutoff)` also accepts
owned real64 CSC adjacency through `sklearn_graph` and the facade. The source
is one-based; the integer result has one entry per row and uses -1 for
unreachable vertices. An optional nonnegative cutoff limits the number of hops.
Every active stored coordinate is an edge, including explicit zeros, duplicate
cancellations and NaN/Inf data. Unused trailing capacity is ignored.

The CSC adapter copies active entries into CSR and runs the existing directed
BFS without densifying or modifying input storage. Rectangular inputs retain
the existing reachable-column bounds checks. Caller IEEE state is unchanged.
Run `fpm run --example csc_graph` for full and cutoff facade queries.

## CSC batch and incremental moments

`mean_variance_axis(x,axis,means,variances,weights,sum_weights)` and
`incr_mean_variance_axis(x,axis,last_mean,last_var,last_n,means,variances,n,weights)`
accept owned real64 CSC as well as CSR storage. Import them from
`sklearn_sparse_moments` or the facade. Axis 0 computes column statistics;
axis 1 computes row statistics. Other axes are diagnosed. Stored NaNs are
omitted, implicit zeros participate, and population variances use the corrected
two-pass algorithm. Raw duplicates are processed separately without coalescing.
The input matrix, including unused trailing capacity, remains unchanged.

Batch weights are optional real64 vectors; `sum_weights` is optional output.
As in Source, surplus batch weights contribute to totals; short buffers are
diagnosed natively because the Cython path can read outside them. Incremental
weights accept either a real64 vector of the reduced-axis length or a scalar
uniform weight. The existing scalar/vector numeric and logical `last_n`
adapters also apply to CSC inputs. Incremental updates retain the documented
Source mutation of `last_mean` and `last_var`; `last_n` stays unchanged.
Existing weight validation, zero-count and nonfinite-result conventions apply.
Both helpers preserve caller IEEE state and allocate no dense matrix.
Run `fpm run --example csc_moments` for batch and incremental facade calls.

## CSC row and column extrema

`call min_max_axis(x,axis,mins,maxs,ignore_nan)` accepts owned real64 CSC
as well as CSR matrices. Import it from `sklearn_sparse_operations` or the
`sklearn` facade. Axes 0/-2 reduce rows into column extrema; axes 1/-1 reduce
columns into row extrema. The optional `ignore_nan` defaults to false.
Implicit zeros participate; returned zero extrema have positive sign.
Reducing a zero-length axis is diagnosed; an empty retained axis is allowed.

For CSC column extrema, unsorted indices and duplicate coordinates are
canonicalized in place and unused capacity is pruned. Already canonical CSC
storage retains unused capacity. Row extrema leave the original CSC arrays
unchanged. Source's canonical reduction includes trailing data in the last
nonempty column's extrema, even though those slots are outside logical nnz;
this behavior is retained. These are the sklearn 1.6.1/SciPy 1.15.3 rules for consistent
format metadata; Python cached format flags and external array aliases are
not represented by native owned storage. Caller IEEE state is preserved and
no dense rows-by-columns matrix is allocated. Run the public example with
`fpm run --example csc_extrema`.

## CSC row and column scaling

`inplace_column_scale(x,scale)` and `inplace_row_scale(x,scale)` now accept
owned real64 CSC as well as CSR matrices through `sklearn_sparse_operations`
and the facade. The CSC overloads accept the existing real64/real32,
default-integer/int64/int8/int16 and logical scale arrays. Column scales have
one entry per column; row scales have one per row. Complex/string scales and
incorrect lengths are diagnosed. Duplicates and explicit zeros retain their
storage order, and caller IEEE state is restored after nonfinite arithmetic.

The sklearn 1.6.1 CSC path scales a SciPy transpose. For owned CSC buffers, only
the pointer-defined active prefix shares data; unused trailing slots remain
unchanged. When `active_nnz < allocated_slots/2` using integer division, SciPy
copy-prunes that transpose and the original CSC remains unchanged. The native
overloads retain this behavior. Native ownership models the allocated data
buffer; Python external-base/view metadata is not represented.
Run the facade example with `fpm run --example csc_scaling`.

## CSC column medians

`medians=csc_median_axis_0(x)` accepts an owned real64 `csc_matrix` and returns
one real64 result per column. Import it from `sklearn_sparse_medians`,
`sklearn_sparse_operations` or the `sklearn` facade. It copies one stored
column at a time, includes implicit zeros and leaves all input arrays intact.
It allocates no dense rows-by-columns matrix; zero-row columns return NaN.

The pinned sklearn 1.6.1 helper uses raw stored entries without coalescing
duplicates. Implicit zeros can mask NaNs, and duplicate-heavy columns can have
a negative implicit-zero count; these Source behaviors are retained. Even
medians use the direct sum of their central values divided by two, preserving
Source overflow/invalid results. The caller's IEEE flags and modes are restored.
Signed-zero selection follows the pinned NumPy 2.2.6 AVX512 value-sort behavior,
emulated by scalar Fortran. Internal sorting uses retained BSD/Apache credits;
the Fortran package does not require NumPy, AVX512 hardware or a C++ runtime.
Run the facade example with `fpm run --example csc_median`.

## Sparse row/column permutations and CSC utility storage

`inplace_swap_row(x,m,n)` and `inplace_swap_column(x,m,n)` accept owned CSR or
CSC matrices. Import them from `sklearn_sparse_permutations`,
`sklearn_sparse_operations` or `sklearn`. Specialized `inplace_swap_row_csr`
and `inplace_swap_row_csc` are also public. Positive indices are one-based;
negative indices count from the end (-1 is the last row/column). Zero and
indices outside the selected axis are diagnosed. Storage order, explicit
zeros, duplicates and data values are retained; index-remapping swaps may
leave indices unsorted, as in Source.

`csc_matrix`, `csc_from_arrays`, `csc_from_dense`, `csc_from_csr`,
`csr_from_csc` and `csr_active_prefix` are exported by `sklearn_csc` and the
facade. CSC has `n_rows`, `n_cols`, one-based column `indptr`, row `indices`,
real64 `data`, and `validate`, `nnz` and `to_dense` methods. Dense construction
accepts optional `store_zeros`; conversions retain active stored entries and
duplicate order within a coordinate. CSC is currently utility storage; convert
with `csr_from_csc` for estimators whose fitting interface accepts CSR.

The pinned sklearn 1.6.1 segment-swap code duplicates a segment when swapping
it with itself: CSR row self-swaps and CSC column self-swaps can change the
logical matrix and increase allocated storage while leaving pointers fixed.
This behavior is retained. CSR column and CSC row self-swaps are identities.
`nnz()` reports the active pointer-defined count. CSC methods accept unused
trailing capacity. Existing strict native CSR consumers require
`compact=csr_active_prefix(x)` after a capacity-producing swap; this copies the
current logical prefix without restoring the pre-swap matrix. The original
CSR arrays are left intact by that adapter.
Run the facade example with `fpm run --example sparse_permutations`.

## Single-source unweighted graph paths

Import `single_source_shortest_path_length` from `sklearn_graph` or `sklearn`.
It accepts a real64, default-integer or logical adjacency matrix, or a native
`csr_matrix`, and a one-based source row. Optional integer `cutoff>=0` limits
the number of hops. The integer result has one element per graph row, with
zero at the source and -1 for unreachable or cutoff-excluded nodes. This vector
and one-based indexing adapt sklearn's zero-based dictionary result.

```fortran
lengths=single_source_shortest_path_length(graph,source=1,cutoff=3)
```

Edges are directed. Dense nonzero entries, including NaN/infinity, are edges;
for CSR, all stored entries are edges, including zeros and cancelled duplicates.
CSR inputs retain their original storage. Unlike Source's CSR-to-LIL conversion,
the native routine does not canonicalize/mutate the caller's CSR arrays.
Rectangular inputs are accepted: a reachable column lacking a row is diagnosed
if its level is within the cutoff. A zero cutoff returns only the source.
CSR traversal uses O(rows+stored entries) time and O(rows) auxiliary storage,
without constructing a dense adjacency matrix. Edge values do not act as
distances; this is the unweighted sklearn graph helper.
Run the facade example with `fpm run --example graph_paths`.

## Logistic SAG/SAGA interfaces

`logistic_regression` and `logistic_regression_cv` accept `solver='sag'` or
`solver='saga'` with dense or CSR fitting. SAG supports L2 or no penalty;
SAGA also supports L1 and elastic-net. For elastic-net base fits set
`penalty='elasticnet'` and `l1_ratio` in [0,1]. For CV allocate `l1_ratios(:)`;
`l1_ratio_(:)` publishes selected ratios and `l1_ratios_(:)` the fitted grid.
CV supports L1/L2/elastic-net penalties; unpenalized fitting is base-only.

Elastic-net CV exposes `elastic_coefs_paths_` with axes
(published class, fold, C, ratio, coefficient/intercept), `elastic_score_paths_`
with axes (published class, fold, C, ratio), and `elastic_n_iter_paths_` /
`elastic_converged_paths_` with axes (optimizer head, fold, C, ratio).
`best_l1_indices_by_class_` gives one-based ratio indices per class/fold.
Existing path arrays expose the selected ratio for each class/fold. With
`refit=.false.`, coefficients, C and selected ratios are fold averages.

Integer `random_state` controls row sampling. CV continues gradient memory
across C; separate base warm fits reuse coefficients and restart that memory.
Sparse intercept updates retain the source 0.01 decay. Source coefficient-only
stopping and zero-epoch iteration accounting are preserved. Source reference
checks, checked/scoped-O3 builds and a fresh external fpm consumer
validate these interfaces. See COVERAGE.md for retained differences and
historical artifact limits.

## Package use

`use sklearn` exposes the core scikit-learn algorithm surface. Any future
public extension must be imported explicitly from a `fsklearn_extra_*` module
and identified in [EXTENSIONS.md](EXTENSIONS.md). See [SCOPE.md](SCOPE.md) for
the distinction between extensions and internal implementation improvements.

From another fpm project, add a path dependency (relative to that project's
manifest):

```toml
[dependencies]
fscikit-learn = { path = "../fscikit-learn" }
```

Use `use sklearn` for the complete public surface, or a focused module such as
`use sklearn_linear_model, only: ridge`. The kind constant `dp` is exported by
the facade and `sklearn_common`. It is `iso_fortran_env`'s `real64`.

An estimator's constructor defaults can be changed by assigning public fields
before fitting. Learned attributes have trailing underscores. `fit` is a
subroutine; `predict`, `transform`, `predict_proba` and `score` are functions.
Most outputs are allocatable arrays that are allocated by ordinary assignment.
There is no Python runtime or external library required to use the package.

CART, ExtraTree, random-forest and ExtraTrees classifiers/regressors accept
typed feature budgets through `set_max_features`:

```fortran
call model%set_max_features(.5_dp) ! max(1, int(.5 * n_features))
call model%set_max_features(1)     ! one feature
call model%set_max_features(1._dp) ! all features
call model%set_max_features('sqrt')
call model%set_max_features('log2')
call model%set_max_features('none') ! Python None: all features
call model%set_max_features(0)      ! restore the native default
```

Fractions must be finite and in `(0,1]`; positive integer budgets may exceed
the input width, as in sklearn. The learned `max_features_` retains that budget,
while the splitter visits available features. Integer zero remains the native
default sentinel: square root for ExtraTreeClassifier and classification forests,
all features for the other tree/regression-forest types. The string `none`
explicitly selects all features in every type. Use the setter to switch modes
or reset a fractional/named control; a nonzero public integer `max_features`
takes precedence. Search accepts integer, real and text `max_features` parameters
for all eight types; `param('none')` represents Python's None. Warm fits retain
old component budgets and apply updated controls to new trees. Unfitted clones
and pruning-path copies preserve the selected mode. Gradient boosting retains
its own typed feature-budget interface.

CART, ExtraTree, random-forest, ExtraTrees, AdaBoost and classic gradient-boosting
classifiers/regressors accept typed minimum sample counts:

```fortran
call model%set_min_samples_leaf(.1_dp)  ! ceil(.1 * n_samples)
call model%set_min_samples_split(.4_dp) ! max(2, ceil(.4 * n_samples))
call model%set_min_samples_leaf(1)      ! restore integer leaf count
call model%set_min_samples_split(2)     ! restore integer split count
```

Leaf fractions must be finite and in `(0,1)`; split fractions are in `(0,1]`.
Integer bounds are one and two respectively. Fractions use the full input row
count passed to each tree, including zero-weight rows, regardless of bootstrap
draw counts or boosting subsampling. Splits also need enough rows for both
minimum-size leaves. Fractions resolve again on each fit, including refitting
an extracted component tree on a new dataset. Warm fits retain existing trees
and apply updated parameters to new trees. Search and parameter-only clones
preserve integer versus real parameter types.

Real setters store zero in the corresponding public integer field as a native
mode sentinel. A positive direct integer assignment overrides the fraction;
use the integer setter to clear fractional state explicitly. Integer zero is
not a valid sample-count setting. Use the typed setters when switching modes.

For random-forest and ExtraTrees classifiers/regressors, use the overloaded
`set_max_samples` to select a bootstrap count or fraction:

```fortran
call model%set_bootstrap(.true.) ! required for ExtraTrees, too
call model%set_max_samples(.5_dp) ! nearest-even round(n_samples * .5), at least 1
call model%set_max_samples(1)     ! exactly one draw
call model%set_max_samples(1._dp) ! n_samples draws
call model%set_max_samples(0)     ! default: n_samples draws (sklearn None)
```

Fractions must be finite and in `(0,1]`. Integer counts must be in
`[1,n_samples]`, with zero reserved for the default. The existing public integer
`max_samples` field remains available; use the setter when switching modes,
especially when resetting a fraction to the default. A nonzero public integer
count takes precedence over a previously selected fraction. Explicit counts or
fractions require bootstrap sampling. Search accepts both `param(integer)` and
`param(real(dp))` for `max_samples`, preserving their different meanings.
Unfitted clones preserve the sampling mode. Warm-start sample getters regenerate
draws using the current count, including for retained trees; no-growth fits
preserve cached OOB estimates, as in sklearn.

All feature arrays have shape `(n_samples,n_features)`. A one-feature input is
still rank two, for example `reshape(values,[size(values),1])`. A regressor's
target/prediction is a rank-one real array. Classification labels/predictions are
rank-one integer arrays. Probability columns follow the fitted `classes_` array.
Regressor `score` is R2; classifier `score` is accuracy. Classification labels may
be arbitrary integers; they do not need to start at zero.

There is no estimator polymorphic base class shared across all domains. Code can
compose preprocessing and estimators with ordinary Fortran calls. Model-selection
`cross_val_score` overloads cover `linear_regression` and its subclasses,
`quantile_regressor` and `logistic_regression`. They isolate fold models while
preserving caller state. Regression fitting weights are supported where the
estimator implements weighted fit. These typed overloads do not build
preprocessing pipelines automatically.

## Regression with a held-out set

The full program is in `example/regression.f90`:

```fortran
type(standard_scaler) :: scaler
type(ridge_cv) :: model
real(dp), allocatable :: x(:,:), y(:), train_x(:,:), test_x(:,:), pred(:)
integer, allocatable :: train(:), test(:)

call make_regression(200,6,x,y,noise=2._dp,random_state=42)
call train_test_split(size(y),train,test,test_size=0.2_dp,random_state=7)
call scaler%fit(x(train,:))
train_x=scaler%transform(x(train,:))
test_x=scaler%transform(x(test,:))
model%alphas=[0.01_dp,0.1_dp,1._dp,10._dp]
call model%fit(train_x,y(train))
pred=model%predict(test_x)
print *, 'Selected alpha: ',model%alpha_
print *, 'Test R2: ',r2_score(y(test),pred)
```

The scaler here is fitted before the internal ridge CV. To avoid information
leakage when using CV to estimate the complete preprocessing procedure, fit a
fresh scaler **inside each fold**. The held-out test set above remains separate.

## Nearest neighbors

```fortran
type(nearest_neighbors) :: search
real(dp), allocatable :: distances(:,:)
integer, allocatable :: indices(:,:)
search%n_neighbors=3
search%metric='minkowski'
search%p=2
search%algorithm='auto'
call search%fit(x_train)
call search%kneighbors(x_query,distances,indices)
! Omitted queries search the fitted samples and exclude each own sample.
call search%kneighbors(distances=distances,indices=indices)
```

Both query outputs have shape `(n_query,n_neighbors)` and are sorted by distance.
Indices are one-based training sample indices. Algorithms `auto`, `brute`,
`kd_tree` and `ball_tree` follow Source dispatch, including fit-time neighbor
and feature thresholds. `leaf_size` defaults to 30. Geometry, tree leaf size and
the selected backend are frozen at fit; `fit_method_` reports the fitted backend.
Default neighbor counts and radii are read from public parameters at query time.

`nearest_neighbors%fit` also accepts `csr_matrix`. Sparse training uses owned
CSR storage and brute force, including when a valid tree algorithm was requested.
Supported sparse fitting metrics are Euclidean/l2, Manhattan/cityblock/l1,
cosine and precomputed; Minkowski p=1 or p=2 selects the corresponding metric.
Queries can be dense, CSR or omitted. CSR queries after dense brute fitting
also support the native Minkowski and Chebyshev reduction paths; tree-fitted
models reject CSR queries. Supervised KNN and radius models also accept CSR
fitting; see their sections below.

CSR query overloads have mutable receivers: source's fallback Manhattan path
can canonicalize owned fitted CSR storage after an empty CSR query. Assignment
makes independent copies of this storage. Caller feature arrays stay unchanged.
Raw duplicate entries, column order and stored zeros retain their source
distance/reduction behavior, including mixed dense/CSR differences. Precomputed
CSR matrices use stored entries as edges; absent entries are not zero-distance
edges. Store zero diagonals explicitly when that distinction matters for
self queries. Sparse fitting leaves the dense `x_` array unallocated.

Fitted data are owned. Explicit query arrays are separate data unless they alias
`search%x_`; explicit fitted data include the own sample. Omitted queries use
training-data identity and remove each own sample, with Source's duplicate
fallback rule when the own index was not selected. Brute distance blocks use
8 MiB with at least one row, in addition to fitted data, row buffers and outputs.
Cosine products retain Source's default 1024 MiB numerical chunk semantics
across these smaller storage buffers, including self-product identity.

`radius_neighbors(x,radius)` retains its dense logical adjacency return. Both
arguments are optional; omission uses fitted samples with own indices excluded,
and the public `radius` parameter (default 1). `radius_neighbors_graph` returns
CSR for arbitrary dense or CSR queries with `mode='connectivity'` or `'distance'`.
Optional `sort_results=.true.` sorts distance-mode rows; connectivity mode
ignores this flag, following Source. Numeric brute queries sort reduced keys
before converting them to distances, so distinct keys can retain their order
even when square roots round to equal values.
The original bound `kneighbors_graph` returns dense storage; the typed
`kneighbors_graph_csr` adapter returns CSR. Both accept optional query arrays,
mode and a named `n_neighbors` override. Explicit zero-distance edges are stored
in CSR.

Queries support the dense functional-graph metrics below, including precomputed
fit/query matrices, and the Source tree aliases `p` and `infinity`. Explicit
brute fitting rejects those two aliases; `auto` and tree fitting accept them.
The `p` alias uses Source's default metric power two. Fractional Minkowski uses
brute force; infinite Minkowski uses Chebyshev geometry. CSR fitting, callable
metrics, metric_params and parallel jobs are not included in this dense API.

### BallTree backend primitive

The individual `sklearn_neighbor_ball_tree` module provides the native
`neighbor_ball_tree` search engine. Raw functional graphs select this backend
automatically for its additional metrics, as does dense NearestNeighbors.

```fortran
use sklearn_neighbor_ball_tree, only: neighbor_ball_tree
type(neighbor_ball_tree) :: tree
real(dp), allocatable :: d(:)
integer, allocatable :: ids(:)
call tree%fit(x_train,metric='euclidean',leaf_size=30)
call tree%query(x_query(1,:),3,d,ids)
call tree%query_radius(x_query(1,:),1.5_dp,d,ids)
```

The engine owns dense real64 training data. Queries take one point and return
owned one-dimensional distances and one-based training indices. KNN results
are distance-sorted; radius results retain Source tree traversal order.
Negative and NaN radii follow Source comparisons and return empty results.
`get_arrays(indices,spans,centers,radii)` returns the stored partial permutation,
one-based inclusive node spans with leaf flags, node centroids and radii.

Supported metrics are Euclidean/l2, Manhattan/cityblock/l1, Chebyshev/infinity,
Minkowski with positive `p` (including infinity), haversine (two features),
Bray-Curtis, Canberra, Hamming, Dice, Jaccard, Rogers-Tanimoto, Russell-Rao,
Sokal-Michener and Sokal-Sneath. `fit` defaults to Euclidean and leaf size 30.
This implements unweighted construction and single-tree depth-first traversal;
sample weights, parameterized covariance/feature-weight metrics, dual-tree and
breadth-first queries are not included in this primitive.

### Functional neighbor graphs and CSR value sorting

Import `kneighbors_graph`, `radius_neighbors_graph` and
`sort_graph_by_row_values` from `sklearn` or `sklearn_neighbors`.

```fortran
type(csr_matrix) :: graph, ordered
graph=kneighbors_graph(x,3,mode='distance',include_self=.false.)
graph=radius_neighbors_graph(x,1.5_dp,include_self='auto')
ordered=sort_graph_by_row_values(graph,copy=.true.)
```

The graph functions return owned square CSR matrices. Unlike distance-mode
KNeighborsTransformer, the free KNN function requests exactly `n_neighbors`
edges per row. `include_self` defaults to false; `'auto'` includes self for
connectivity and excludes it for distance mode. Self-excluding fixed-count
queries require fewer neighbors than fitted samples, including the Source
first-candidate removal rule when duplicates prevent selection of the own index.
Radius zero and infinity are supported. Explicit zero distances remain stored.

Dense feature arrays support `minkowski` (positive `p`, including infinity),
`euclidean`, `sqeuclidean`, `l2`, `manhattan`, `cityblock`, `l1`, `chebyshev`,
`cosine`, `haversine` (two features), `braycurtis`, `canberra`, `hamming`,
`dice`, `jaccard`, `rogerstanimoto`, `russellrao`, `sokalmichener` and
`sokalsneath`. Dense/CSR precomputed input uses `metric='precomputed'` and must be
square, finite and nonnegative. Only stored CSR precomputed entries are eligible;
missing diagonals are not synthesized. CSR features support Euclidean/l2,
Manhattan/cityblock/l1, cosine and Minkowski powers 1/2. Raw CSR Euclidean norms
and Manhattan/l2 stored-buffer traversal follow the installed Source behavior,
including noncanonical indices and duplicates. Brute-force distance blocks use
an 8 MiB budget with at least one row; outputs and row buffers are additional
storage. Automatic KD/Ball trees own coordinates, partition indices and node
bounds or centroids/radii.

Fitted overloads accept `nearest_neighbors` for either function,
`kneighbors_classifier`/`kneighbors_regressor` for KNN graphs, and
`radius_neighbors_classifier`/`radius_neighbors_regressor` for radius graphs.
Requested `metric` and `p` must equal the object's public parameter values,
including defaults; geometry uses the fitted metric/p snapshot. NearestNeighbors
now retains `n_features_in_` and `n_samples_fit_`. Refit applies changed geometry
parameters. Fitted transformer objects, CSR-fitted estimator objects, callable
metrics, metric_params and parallel backends are not included in these overloads.
The additional BallTree metric names are supported for raw dense inputs and
fitted `nearest_neighbors` graph overloads. Classifier/regressor fitting keeps
its separately documented metric subset.

Raw dense graphs follow the Source automatic backend rule, including feature
count 15, neighbor-count thresholds and the radius constructor's default five
neighbors. KD-compatible metrics use KDTree; the additional metric families use
BallTree. Both use depth-first traversal with leaf size 30,
Source partial partition/heap ordering and unsorted radius storage order.
Fitted NearestNeighbors overloads use their fitted backend and leaf size.
Classifier/regressor overloads retain their serial brute geometry. CSR inputs use the Source
sparse dispatch restrictions. Brute routes use heap or NumPy selection and
compare squared/reduced radius values before converting returned distances.
Hamming and Boolean brute queries use pairwise/NumPy selection, including
NaN-aware index ordering for undefined Dice/Sokal-Sneath distances. Numeric
Bray-Curtis/Canberra brute queries use Source DistanceMetric reductions. Brute
haversine compares `sin(radius/2)**2`; an infinite radius produces an empty
brute graph, following the pinned Source behavior.
Dense Euclidean/squared-Euclidean reductions reproduce the pinned SciPy BLAS
accumulation, including occasional nonzero self distances from rounding. These
are portable scalar adapters; no BLAS runtime dependency is added. Thread and
backend controls remain fixed to the documented serial baseline. The earlier
bound `search%kneighbors_graph(...)` still returns a dense array; the free
functions return CSR. Bound NearestNeighbors query/graph methods use the same
fitted dense query engine.

The sorter mutates its CSR argument by default; `copy=true` preserves it.
Every returned Fortran value owns its arrays, including Source fast paths that
return the same Python object. The argument must be a variable. Tied values,
duplicate columns, explicit zeros and NaNs retain stable Source ordering.
Optional `was_sorted` reports the initial Source fast-path decision. Its global
boundary/NaN check is retained, including leading-empty-row behavior and some
empty-boundary rejections. Other sparse formats and Python warning objects are
not represented; `warn_when_not_sorted` is accepted without emitting warnings.
IEEE flags/halting modes are preserved. See `example/functional_neighbor_graphs.f90`.

## Dimensionality reduction and clustering

```fortran
type(pca) :: projection
type(kmeans) :: clusters
real(dp), allocatable :: embedding(:,:)
projection%n_components=2
projection%whiten=.true.
embedding=projection%fit_transform(x)
clusters%n_clusters=3
clusters%random_state=42
call clusters%fit(embedding)
print *, clusters%labels_
```

K-means supports `call clusters%fit(x,init_centers)` for explicit initial centers,
with shape `(n_clusters,n_features)`. It then performs one initialization run.
Cluster IDs are zero-based, including agglomerative output; DBSCAN noise is `-1`.

## DBSCAN

`dbscan` is exported by `sklearn`, `sklearn_cluster` and `sklearn_dbscan`.
`fit(x,sample_weight)` and `fit_predict(x,sample_weight)` accept dense real64
or `csr_matrix` inputs. Weights are optional finite signed values: neighborhood
weight sums determine core membership, so negative weights can suppress cores
and a sufficiently heavy isolated sample can form a cluster.

```fortran
type(dbscan) :: model
integer, allocatable :: labels(:)
model%eps=.3_dp
model%min_samples=3
model%algorithm='auto'
labels=model%fit_predict(x,sample_weight=weights)
```

Controls include `eps`, `min_samples`, `metric`, `p`, `algorithm` and
`leaf_size`. Dense searches use the NearestNeighbors engine, including its
automatic, brute, KDTree and BallTree routes and documented named metrics.
CSR inputs use brute search; supported effective metrics are Euclidean,
Manhattan, cosine and precomputed distances, including applicable aliases and
Minkowski powers one/two. Sparse precomputed missing edges remain missing;
explicit diagonal distances are inserted on an owned copy as in sklearn.
Stored off-diagonal duplicates are preserved unless duplicate diagonal entries
trigger SciPy's whole-matrix canonicalization. Nearly diagonal sparse matrices
also retain Source's fast insertion order, including its distinction between
sorted and unsorted columns. This order can affect cancellation in signed
neighborhood-weight sums.

Expansion follows Source's depth-first stack order. `labels_` contains zero-based
cluster IDs or noise `-1`; `core_sample_indices_` contains one-based row indices.
`n_features_in_` records the input width, and `fit_method_` is a native backend
diagnostic. Dense core rows are owned by `components_`. For CSR fits with cores,
`components_csr_` is allocated and `components_` is unallocated. With no cores,
Source returns a dense empty matrix even for sparse input; `components_` then
has shape `(0,n_features)` and `components_csr_` is unallocated. Refitting clears
the previous storage variant.

Dense cosine fits preserve Source's aliased self-distance convention; CSR
cosine fits preserve the distinct training-copy convention. In particular,
zero-row diagonal behavior can differ between those storage forms. Callback
metrics, arbitrary `metric_params` dictionaries and parallel jobs remain outside
this typed interface. See `example/weighted_dbscan.f90`.

## Text features

```fortran
type(tfidf_vectorizer) :: features
type(multinomial_nb) :: classifier
real(dp), allocatable :: x(:,:), query(:,:)
features%tfidf%sublinear_tf=.true.
x=features%fit_transform(documents)
call classifier%fit(x,labels)
query=features%transform(new_documents)
print *, classifier%predict(query)
```

Documents are a rank-one character array. Vocabulary terms are available from
`get_feature_names_out()`. Unknown words are ignored. A document with no known
terms maps to an all-zero row. The default tokenizer uses Unicode 15.1
alphanumeric characters and underscore, discarding one-character tokens and
punctuation. Dense and CSR output methods are available;
see the learned-text CSR/analyzer contract below.

## Gaussian-process uncertainty

```fortran
type(gaussian_process_regressor) :: model
real(dp), allocatable :: mean(:), std(:), covariance(:,:)
model%length_scale=1.5_dp
model%amplitude=2._dp
model%noise_level=0.01_dp
model%alpha=1.e-8_dp
model%normalize_y=.true.
call model%fit(x_train,y_train)
mean=model%predict(x_query)
std=model%predict_std(x_query)
covariance=model%predict_cov(x_query)
```

The fixed kernel is `amplitude * exp(-||x-y||ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â²/(2*length_scaleÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â²))` plus
`noise_level` on the covariance diagonal. `alpha` is added only to the training
covariance. Predictive variance includes white-noise variance, and is rescaled
to original target units when `normalize_y` is set. No hyperparameter optimizer
is run. `log_marginal_likelihood_` is the fitted normalized-target likelihood.

## Iterative solvers and reproducibility

Inspect `converged_` and `n_iter_` after fitting elastic net/lasso, logistic
regression, k-means, NMF, Gaussian mixtures, MLPs, SVC, BayesianRidge, ARD and
FactorAnalysis, HuberRegressor and the GLMs. A completed `fit` does
not guarantee convergence if `max_iter` was exhausted. MLP convergence means
training loss failed to improve by `tol` for `n_iter_no_change` iterations;
there is no held-out validation-set stopping criterion.

Set `random_state` for repeatable stochastic fits. Most stochastic estimators
use the Fortran runtime's global RNG; their matching integer seeds do not
reproduce Python initialization, and results need not match across compilers.
Algorithms explicitly documented with a local NumPy-compatible RandomState
backend, including the new randomized/repeated resampling types, follow that
backend's seeded stream instead. Consult each algorithm's RNG contract.

See [COVERAGE.md](COVERAGE.md) for the complete type list, supported algorithm
variants, resource limits, omitted parameters and remaining translation work.

## Graph learning and outlier detection

All new types are available from `use sklearn`. Kernel PCA is also exported by
`sklearn_decomposition` (implemented in `sklearn_kernel_pca`), and LOF by
`sklearn_neighbors` (implemented in `sklearn_outlier`). Isomap and label diffusion
have focused `sklearn_manifold` and `sklearn_semi_supervised` modules.

For semi-supervised classification, pass integer training labels with **-1 for
unlabeled rows**. Other integer labels, including negatives other than -1, are
class IDs. `transduction_` contains labels assigned during fitting; `predict(x)`
performs inductive inference and need not equal `transduction_` on training data.
`label_distributions_` is the fitted per-sample class distribution.

```fortran
type(label_spreading) :: model
model%kernel='knn'
model%n_neighbors=7
model%max_iter=1000
call model%fit(x,partially_known_labels)
print *, model%transduction_
```

See `example/semi_supervised.f90` for a complete program. Both label propagation
and spreading expose `converged_` and `n_iter_`. Label spreading uses `alpha` in
`(0,1)` for soft clamping; label propagation hard-clamps known labels.
Both types accept dense matrices or `csr_matrix` for fitting and mixed-storage
queries, exposing `n_features_in_` and weighted `score`. Fitted CSR features are
owned and retained as CSR; KNN affinity graphs and their diffusion products
remain sparse. RBF affinity is an n_samples-square dense matrix, as in sklearn.
Dense KNN fits use the shared automatic neighbor dispatcher; a fitted tree
requires dense queries. CSR KNN fits use brute Euclidean neighbors. Sparse
Laplacians retain SciPy's normalization and column ordering. The KNN query
neighbor count belongs to the fitted search, while RBF queries use `gamma`.
Refitting replaces the prior feature storage. `tol=0` runs the full positive
`max_iter` budget. Class labels are integers and -1 denotes unlabeled samples.

A query with no class evidence returns quiet NaN probabilities, matching the
reference; prediction uses the reference's first-NaN argmax behavior. This
replaces the earlier native rejection of disconnected queries. Python warning
objects, kernel callbacks and parallel job controls remain unexposed. Owned
feature storage and `converged_` are identified native adapters in EXTENSIONS.md.
See `example/sparse_label_diffusion.f90`.


For Local Outlier Factor, `fit_predict(x)` with default `novelty=false` returns
1 for inliers and -1 for outliers on training data. Set `novelty=true` before
fitting to enable `score_samples`, `decision_function` and `predict` on new data.
`negative_outlier_factor_` always holds training scores. `contamination=-1`
selects the automatic -1.5 offset; a fraction selects an empirical percentile.
Training and novelty-query neighborhoods differ even for identical input rows.
Both fitting and novelty scoring accept dense matrices or `csr_matrix`, with
mixed query storage and owned CSR training data. Sparse fitting uses brute
Euclidean/L2, Manhattan/L1/cityblock, cosine, Minkowski p=1/2, or precomputed
distances; sparse precomputed rows must store enough edges, including explicit
zero edges where needed. CSR features are not densified. Dense fitting uses
`algorithm='auto'`, `'brute'`, `'kd_tree'` or `'ball_tree'` through the shared
neighbor dispatcher, with `leaf_size=30`; tree-fitted models require dense
queries. The supported metric set is the native neighbor backend's set.
`n_features_in_`, `n_samples_fit_`, `n_neighbors_` and `fit_method_` describe the
fitted model. Fit clamps neighbors to n_samples-1 and requires at least two
samples. Novelty `predict()` without an argument thresholds the stored training
scores, matching Python's omitted-query route. Query methods retain the fitted
metric, power and neighbor count after public constructor controls change.
Refitting replaces the prior dense/CSR storage. Float32, metric callbacks,
Python warning objects and parallel job controls are outside this interface.
See `example/sparse_lof.f90`.


Kernel PCA uses `kernel`, `gamma`, `degree`, `coef0`, `n_components` and
`remove_zero_eig`; its outputs are `eigenvalues_` and `eigenvectors_`.
For `kernel='precomputed'`, fit on a symmetric square training Gram matrix and
transform a `(n_queries,n_training)` cross-Gram matrix. `n_components=0` selects
all nonzero components. For feature inputs, set `fit_inverse_transform=true` before fitting to
learn the kernel-ridge preimage map used by `inverse_transform`.

Isomap provides `fit`, `fit_transform`, `transform`, `embedding_`,
`dist_matrix_`, `get_feature_names_out()` and `reconstruction_error()`. With
fixed-count neighborhoods, set `0 < n_neighbors < n_samples` and leave
`radius=-1` (the native spelling of Python None). For radius neighborhoods,
set `n_neighbors=0` and a finite nonnegative `radius`. `path_method` accepts
`'auto'`, `'FW'` or `'D'`; the latter runs heap-based Dijkstra.

Set `metric='precomputed'` for dense or `csr_matrix` distance inputs. Training
matrices are square; query matrices have `n_samples_fit_` columns. Missing CSR
entries are absent edges, and stored zeros are distance-zero edges. Full
feature/distance inputs allow disconnected-component completion; disconnected
CSR graphs raise an error. `n_connected_components_` records the original
component count. Fitted dimensions are `n_features_in_`, `n_samples_fit_` and
`n_features_out_`; `path_method_` is a native diagnostic for the chosen solver.
Output names are `isomap0`, `isomap1`, etc. Optional character input names are
checked for matching input width. Refit applies changed parameters; transforms
use the fitted neighbor search settings. Run `isomap_distance_graphs` for an
example of radius fitting and CSR queries.

Radius-neighbor classifiers/regressors use `radius`, `metric`, `p` and
`weights='uniform'` or `'distance'`. Classification defaults to an error for a
query without neighbors; opt in to numeric outlier labels using
`allow_outliers=true` and `outlier_label`. Regression returns NaN for such a
query. Nearest centroid supports `metric='euclidean'` or `'manhattan'`, uniform
priors, and nonnegative `shrink_threshold`; the default zero disables shrinkage.

### Joint neighbor regression

`kneighbors_regressor` and `radius_neighbors_regressor` accept vector or matrix
targets in `fit(x,y)`. Use `predict_matrix(x)` for matrix targets; its shape is
`(n_query,n_outputs)`. Vector fits retain `predict(x)` and also support the
matrix helper. Omitting `x` from either prediction method queries training rows
with each row's own index excluded. This differs from explicitly passing the
training matrix. Fixed-count training queries require `n_neighbors<n_samples`.

Both target ranks support `score(x,y,sample_weight=...)`, using uniform-average
R2; `score(y=...)` scores self-excluding training predictions. Fitted metadata
includes `n_features_in_`, `n_samples_fit_`, `n_outputs_`, `matrix_target_` and
owned `y_matrix_`. Vector fits additionally retain `y_`. Frozen KNN wrappers
support matrix prediction, weighted scoring and fitted-state detection.

Supported dense regression metrics are `minkowski` (positive `p`, including
infinity), `euclidean`, `sqeuclidean`, `l2`, `manhattan`, `cityblock`, `l1`,
`chebyshev`, `cosine` and `precomputed`. Precomputed fit matrices must be square
and nonnegative; query columns refer to training rows. Radius zero and infinity
are accepted. An empty radius neighborhood returns NaN for every target.
Feature-distance queries stream blocks with an 8 MiB distance budget (at least
one row); dense precomputed queries use their supplied matrix. Callable weights,
tree backends and `metric_params` are not provided here. CSR input is supported
for fixed-count and radius neighbors as described below. Fixed-count
predictions follow sklearn 1.6.1's serial brute-force selection: max-heaps,
the automatic heap-merge strategy and simultaneous sorting for the named
distance metrics; NumPy argpartition/argsort for cosine and dense precomputed
distances. Selection uses squared Euclidean or reduced Minkowski distances
before converting selected values. Unfilled heap slots retain the Source
finite DBL_MAX sentinel and initial training index, including distance overflow
from finite inputs. The native settings correspond to one effective thread
and Source's default chunk size 256. See `example/neighbor_outputs.f90`.

### CSR fixed-count supervised neighbors

`kneighbors_regressor` and `kneighbors_classifier` accept `csr_matrix` training
and query features, including vector and matrix targets, joint prediction,
classification probabilities, and weighted scoring. Queries may mix dense and
CSR storage. Omitting the query excludes each training row's own index.
Functional `kneighbors_graph` also accepts a CSR-fitted supervised estimator.
CSR prediction receivers are `intent(inout)` because Source's Manhattan path
can canonicalize owned fitted storage; caller CSR arrays remain unchanged.

CSR fitting uses brute-force Euclidean, Manhattan, cosine or precomputed
distances (including the supported aliases and Minkowski p=1/2). A CSR query
after dense fitting additionally supports the existing brute Minkowski and
Chebyshev paths. Sparse precomputed input treats stored entries as candidate
edges and requires enough stored neighbors. Missing entries are absent edges.
Raw duplicate entries and explicitly stored zeros follow the Source dispatch.
Mixed dense/CSR Euclidean reductions use Source's stored-entry middle terms
and row norms; this preserves exact-zero duplicate votes with distance weights.
Multiclass-multioutput accuracy scoring remains unsupported, as in Source.

### CSR radius-neighbor estimators

`radius_neighbors_regressor` and `radius_neighbors_classifier` accept
`csr_matrix` fitting and query features, vector or matrix targets, mixed
dense/CSR queries and self-excluding omitted queries. Use `predict_matrix`
for joint targets and `predict_proba_multioutput` for ragged joint class
probabilities. Both target ranks support weighted scoring within the same
score limits as the dense interface. CSR query receivers are `intent(inout)`;
Source fallback queries can canonicalize owned fitted storage. Caller arrays
remain unchanged. Dense and CSR refits replace the previous feature storage.

CSR fitting supports Euclidean/L2, Manhattan/L1/cityblock, cosine and
precomputed metrics, including Minkowski p=1 or p=2. CSR queries after dense
fitting also support the existing positive-p Minkowski and Chebyshev routes.
The dense `sqeuclidean` route is not currently exposed for CSR queries.
Raw duplicates and explicitly stored zeros preserve Source dispatch behavior;
explicit `l2` uses the generic CSR metric and can differ from `euclidean` on
noncanonical storage. Precomputed queries consider stored edges, including
stored zero distances; missing entries are absent edges.

A nonnegative radius may be infinite. Empty regression neighborhoods return
NaN. Classification uses the fitted `outlier_mode` (`error`, `label` or
`most_frequent`) and scalar/per-output labels. Unknown outlier labels have
zero probability rows. The scalar uniform ClassMode backend preserves
sklearn 1.6.1's literal-most-frequent behavior: empty probability rows can
remain zero while label prediction still returns the fitted numeric outlier.
The other radius paths use the fitted numeric label for their probabilities.

Functional `radius_neighbors_graph` accepts CSR-fitted radius estimators,
including `include_self` and its `auto` form. Supply matching metric/p
arguments for estimators configured with nondefault values. Fitted self graphs
preserve Source matrix identity corrections, including exact-zero cosine
diagonals, independently of whether self-neighbors are included.

### Joint KNN classification

`kneighbors_classifier%fit(x,y)` accepts integer vector or matrix targets and
fits one shared search geometry. `predict_matrix(x)` returns
`(n_query,n_outputs)`. `predict_proba_multioutput(x)` returns an owned array of
`neighbor_probability` objects, each containing sorted `classes(:)` and
`values(n_query,n_classes)`. Class counts may differ between output columns.
The probability helper is also valid after vector fits. A one-column target
matrix is treated as a scalar target, matching sklearn; `predict(x)` and
`predict_proba(x)` remain available for either scalar spelling. Multiple target
columns require the matrix/list helpers.

Omitting `x` queries fitted rows with self exclusion, requiring
`n_neighbors<n_samples`. Both target ranks support
`score(x,y,sample_weight=...)` and `score(y=...)`. Accuracy uses the existing
sklearn-compatible metric: multi-label indicator matrices receive subset
accuracy; general multiclass-multioutput matrices are rejected by `score`,
while fitting, prediction and probabilities remain supported.

Fitted metadata includes `outputs_2d_`, `n_outputs_`, `n_features_in_`,
`n_samples_fit_`, raw integer `y_matrix_` and `classes_multi_(j)%values`.
Scalar fits additionally retain `y_` and `classes_`; joint refits clear these
scalar arrays. Weighted prediction uses class-wise masked sums; probability
prediction uses sequential neighbor votes followed by class normalization.
Dense metrics, precomputed query shape, streaming and serial cutoff selection have
the same limits as joint neighbor regression above. Callable weights, sparse
inputs, tree backends and joint meta-estimator adapters are outside this
increment. Frozen wrappers recognize joint fitted state; their existing
scalar classification methods continue to require scalar targets. See
`example/neighbor_classification_outputs.f90`.

### Joint radius-neighbor classification

`radius_neighbors_classifier` accepts integer vector or matrix targets, with
the same `predict_matrix` and owned `predict_proba_multioutput` helpers as KNN
classification. One-column fits retain the scalar APIs. Optional `x` implements
self-excluding training queries. Both target ranks support weighted accuracy;
general multiclass-multioutput `score` remains rejected by the accuracy metric.
Dense metrics/precomputed distances and streaming have the joint-regression
limits above. Radius zero and infinity are accepted.

Set `outlier_mode='error'` for sklearn's `outlier_label=None`, `'label'` for
explicit labels, or `'most_frequent'` for the most frequent fitted class in each
output (smallest label wins ties). In label mode, `outlier_label` broadcasts a
scalar, while allocated `outlier_labels(:)` supplies one label per output.
`outlier_label_(:)` records fitted labels; it is unallocated in error mode.
Known outlier classes receive probability one. Unknown outlier labels are
returned by prediction with zero probability for every fitted class.

The default `'legacy'` mode preserves `allow_outliers` and live scalar label
changes from the earlier native API; explicit modes use fitted label settings.
Refit applies changed modes, metric and `p`. `radius` and `weights` remain query
controls. Fitted target/class metadata matches the KNN helpers. Radius distance
weights mask exact zeros, preserving Source reciprocal-overflow NaNs; prediction
selects the first NaN class as NumPy argmax does. IEEE flags/modes are preserved.

Labels use Fortran's default integer kind. The reference grid uses sklearn
`int64` targets and Python integer/list outlier labels, comparing label values.
Python dtype-promotion checks (including sklearn's `int32`/Python-int and NumPy
scalar rejection quirks) are not represented by this typed API; their Source
rejection probes are retained separately. Python warnings are not emitted.
Sparse inputs, callable weights, tree backends and joint meta-estimator adapters
are not added here. See `example/radius_classification_outputs.f90`.

## Bayesian and sparse regression

`bayesian_ridge`, `ard_regression`, and `orthogonal_matching_pursuit` are in
`sklearn_linear_model`, inherit `fit_intercept`, `coef_`, `intercept_`, `predict`
and R2 `score`, and can be passed to `cross_val_score`.

```fortran
type(bayesian_ridge) :: model
call model%fit(x_train,y_train)
prediction=model%predict(x_query)
uncertainty=model%predict_std(x_query)
```

Bayesian models expose `alpha_` (noise precision), `sigma_` (coefficient
covariance), `n_iter_` and `converged_`. BayesianRidge accepts dense vector or
one-column targets with optional vector/scalar `sample_weight`. It uses weighted
centering followed by square-root row rescaling, preserving the design input.
Weights are nonnegative; zero total weight is rejected when centering. The
precision update retains `n_samples`, rather than replacing it with total weight
or dropping zero-weight rows, following Source.

BayesianRidge has nonnegative `alpha_1`, `alpha_2`, `lambda_1`, `lambda_2`, positive
`tol`, and positive `max_iter`. `alpha_init=-1` selects automatic initialization;
`lambda_init=-1` selects Source None (=1), while the existing default remains 1.
Nonnegative numeric initial precisions, including zero, follow the Source
contracts; undefined likelihoods/score-domain errors remain possible. Native
search accepts `param('none')` for automatic initial values and rejects negative
numeric values. `compute_score=.true.` records `scores_`: one log marginal
likelihood per iteration plus one final evaluation. Otherwise the native score
history is empty. `x_offset_`, `x_scale_` and `n_features_in_` are fitted metadata.
Clones discard fitted state while preserving constructor controls. Weighted
native base/Pipeline dispatch and weighted R2 scoring are supported.

ARD retains positive hyperpriors and per-feature `lambda_`; features at or above
`threshold_lambda` are pruned. Its `sigma_` contains retained features only in
original order, and can have shape `(0,0)`. ARD weighting and likelihood history
remain gaps. BayesianRidge remains dense-only for fitting. Wide/rank-deficient
SVD covariance bases can differ from Source, and some single-sample likelihood
histories retain strict numerical differences.

`predict_std` includes observation noise and uses raw query features, matching
sklearn; it does not add intercept uncertainty. Undefined variances propagate
IEEE NaNs instead of being clipped. See `example/bayesian_regression.f90`.

OMP uses `n_nonzero_coefs=0` for `max(1,n_features/10)` or an explicit positive
count. Set `tol>=0` to stop by residual sum of squares instead; `tol=-1` disables
this rule. Inputs are centered when fitting an intercept but columns are not
normalized. `n_iter_` reports selected features, including early termination on
dependent columns or vanishing correlations.

## Factor analysis and random projections

`factor_analysis` is exported by `sklearn_decomposition` and implemented in
`sklearn_factor_analysis`. It provides `fit`, `fit_transform`, `transform`,
`get_covariance`, `get_precision`, `score_samples`, and mean log-likelihood
`score`. `n_components=-1` selects all features; zero selects a diagonal noise
model with no latent dimensions. Optional `noise_variance_init(:)` must be
positive. Inspect `components_`, `mean_`, `noise_variance_`, `loglike_`, `n_iter_`
and `converged_`. Components have shape `(n_components,n_features)`.

`sklearn_random_projection` exports `gaussian_random_projection`,
`sparse_random_projection` and `johnson_lindenstrauss_min_dim(n_samples,eps)`.
Both types support `fit`, `fit_transform`, `transform` and `inverse_transform`.
`n_components=0` chooses the JL bound from `eps`; specify a positive dimension
to override it. `components_` has shape `(n_components_,n_features)`.
Sparse projections use `density=-1` for `1/sqrt(n_features)`; otherwise choose
a value in `(0,1]`. `density_` stores the fitted value. Storage and outputs are
dense even when entries are zero.

Set `compute_inverse_components=true` to cache `inverse_components_` with shape
`(n_features,n_components_)`. Otherwise `inverse_transform` computes it on
demand. This is a minimum-norm reconstruction; reduced projections generally
lose information. Fitting again clears the previous inverse cache.

## Robust regression and generalized linear models

`huber_regressor`, `ransac_regressor`, `poisson_regressor`, `gamma_regressor`
and `tweedie_regressor` are in `sklearn_linear_model` and the `sklearn` facade.
All support `fit`, `predict`, `score`, `fit_intercept` and `cross_val_score`.
Huber and RANSAC use R2 scoring; GLMs use explained deviance (D2).

Huber jointly estimates `coef_`, `intercept_` and positive `scale_` using
bounded limited-memory L-BFGS-B. Set finite `epsilon>=1` (default 1.35),
`alpha>=0`, `max_iter>=0` and `tol>=0`. Dense and CSR features accept vector
or one-column targets. `fit(x,y,sample_weight)` accepts scalar or vector
weights, including zero and signed weights under the Source objective.
Sparse fitting traverses CSR entries without constructing a dense design;
unsorted entries, explicit zeros and duplicates are retained.

`warm_start=true` initializes from the previous fitted coefficients, intercept
and scale. As in sklearn 1.6.1, the warm initial point includes the old intercept
even when `fit_intercept=false`; the public fitted intercept is still zero in
that case. Compatible shape changes follow Source's parameter-vector shape
inference; incompatible shapes are diagnosed. Native clone sites clear learned
Huber state and retain constructor controls. Search accepts `epsilon`, `alpha`,
`tol`, `max_iter`, `fit_intercept` and `warm_start`, including nested pipeline
parameters. Weighted dense fitting participates in common native compositions.

`outliers_` marks training residuals exceeding `epsilon*scale_`; `loss_` is the
optimizer's final total objective including its L2 penalty. In the warm
no-intercept convention this objective includes the optimizer's internal
intercept, following Source. Inspect `converged_`, `n_iter_` and
`optimization_message_`; capped fits remain usable, and abnormal line searches
produce a diagnostic. The zero-iteration control performs Source's initial
step while reporting `n_iter_=0`. Dense/CSR predictions and weighted R2 scores
are supported through the common scoring contracts.

Floating-point paths depend on the BLAS/optimizer implementation. Six retained
wide, near-interpolating fits capped at 100 iterations currently differ from
Source at the strict comparison bounds; neither implementation converges on
those fixtures. They remain failures in the reference report. Direct objectives
and gradients agree exactly at all 1,092 recorded Source evaluation points,
and the norm helper matches 3,355 observed Source vectors. This does not imply
full fitted-path parity on degenerate designs. Four retained composition fixtures
also exceed the strict bounds in weighted CV, bagging/OOB or stacking results,
including fits where Source reports function-value convergence. Their largest
remaining score/prediction discrepancy is about 4.9e-5 in the retained grid.
These are numerical limits, not passing comparisons or altered oracles.
Bagging uses an internal column-selection adapter to reproduce NumPy's
Fortran-contiguous matrix reduction order; it is not a constructor parameter
and is excluded from the `sklearn` facade.

RANSAC fits ordinary least squares to NumPy-compatible random subsets and
refits the best consensus. Vector and joint matrix targets support dense and
CSR features. `estimator_` is the fitted OLS model; inherited coefficients,
intercepts and shape attributes mirror it. Use `predict_matrix` for matrix
targets. Scalar/vector sample weights reach each selected subset and the
final inlier refit; consensus scores remain unweighted, matching Source with
metadata routing disabled. Explicit weighted `score` delegates to the fitted
base, corresponding to Source's metadata-routed scoring request.

`min_samples=0` retains the default `n_features+1`. `set_min_samples(integer)`
and `set_min_samples(real)` preserve parameter type across refits;
`clear_min_samples()` restores the default. Real values strictly between zero
and one resolve with `ceil(fraction*n_samples)`. **Real 1.0 means one sample**,
matching RANSAC's Source convention; it does not mean all samples. Real zero
produces a controlled diagnostic for Source's invalid/unbound subset count.

`residual_threshold=-1` selects MAD over all target entries. Choose
`loss='absolute_error'` or `'squared_error'`; multioutput residuals sum over
response columns. A `loss_callback(y_true,y_pred)` procedure can replace this
with one residual per row; NaN residuals are excluded from the inlier mask.
Callbacks receive two-dimensional targets, including a column for vector
inputs. `is_data_valid(x_subset,y_subset)` and
`is_model_valid(ols_model,x_subset,y_subset)` are optional read-only logical
procedures. CSR callback features are a dense copy of the selected subset;
normal sparse fitting does not densify the full feature matrix.

`max_trials`, `max_skips`, `stop_n_inliers`, `stop_score`, `stop_probability`
and `random_state` control trials. Integer `huge(1)` represents practically
unbounded count limits. `n_trials_`, `n_skips_no_inliers_`,
`n_skips_invalid_data_` and `n_skips_invalid_model_` follow Source counters,
including the trial counted before a skip-limit exit. `skips_exceeded_` records
a valid early result for which Source emits a convergence warning.
`min_samples_` and `residual_threshold_` expose resolved native diagnostics.
The local NumPy RNG does not modify Fortran's global random stream.

Search supports these scalar controls, named built-in loss, typed minimum
samples, None via `param('none')`, and `estimator__fit_intercept`. Arbitrary
base-estimator objects and Python metadata-routing infrastructure remain
unsupported. Native arrays use a per-target intercept vector when Source
broadcasts a scalar zero. Zero-threshold, one-observation dense least-squares
fits can differ at the last bit and therefore change exact-zero consensus or
fit acceptance. Seventeen retained reference configurations currently exceed
the strict comparison contract; they remain failures without adjusted
thresholds or expected outputs. In composition validation, all eight fixtures
match predictions, scores, sampling metadata and selected best models; two
retain exact rank differences between candidates whose mean scores differ by
about 1e-15. Their ranks remain strict failures. The inherited coefficient
aliases allow native SelectFromModel auto-importance; Source requires the
explicit `importance_getter='estimator_.coef_'` for this meta-estimator.
See `example/robust_regression.f90`.

```fortran
type(poisson_regressor) :: counts
type(tweedie_regressor) :: compound
counts%alpha=0.1_dp
call counts%fit(x_train,nonnegative_target)
prediction=counts%predict(x_query) ! Positive conditional means, not count draws.
compound%power=1.5_dp
call compound%fit(x_train,nonnegative_target,sample_weight)
compound%warm_start=.true.
compound%alpha=0.2_dp
call compound%fit(x_train,nonnegative_target,sample_weight)
```

All three GLMs have `alpha>=0` (default 1), `tol>0`, positive `max_iter`,
`warm_start`, `converged_`, `n_iter_`, and `solver='lbfgs'` by default, following
sklearn. L-BFGS uses a memory size of ten, `gtol=tol`, `ftol=64*epsilon`, and
50 line-search steps. `optimization_message_` records the native termination
status. A failed/capped fit returns its last solver point with `converged_`
false; Fortran status fields replace Python convergence warnings.

Dense and CSR fits accept vector targets or one-column target matrices, with
optional vector or scalar `sample_weight`. Weights are divided by their sum;
a common nonzero scaling leaves the objective unchanged. Signed finite weights
are accepted, although they can make the objective nonconvex or unbounded.
The intercept is unpenalized. The L-BFGS path evaluates CSR data directly,
retaining explicit zeros, duplicate entries and input order. It allocates no
dense design or feature-square Hessian. Prediction and weighted scoring accept
CSR input as well. Native CSR pointers/column indices are one based.

Poisson/Gamma force their power and log link through every fit overload.
Tweedie defaults to `power=0`, `link='auto'`. Finite real powers are accepted;
auto selects identity for powers at most zero and log for positive powers.
Explicit identity/log links are available. The estimator loss also supports
`0<power<1`, although the standalone Tweedie metric follows its narrower Source
contract. Targets may be real for `power<=0`, must be nonnegative for
`0<power<2`, and strictly positive for `power>=2`. Log-link initialization
requires a positive weighted target mean. Extreme numerical domains remain
limited. Nonfinite trial arithmetic preserves the caller's IEEE flags/modes.

Prediction returns the inverse-link mean. Native `link_` and `power_` record
fitted loss settings, so constructor changes alone do not change scoring.
Weighted `score` is D2. The one-column score adapter is an identified native
convenience extension: it flattens the target; sklearn 1.6.1 GLM score rejects
two-dimensional targets. Undefined null deviances return IEEE NaN/infinity.
Scoring near powers one/two retains documented strict numeric differences.
Native nonzero-power D2 requires positive predictions and a positive target
mean; Source loss scoring outside that domain is not fully reproduced.
Warm fits reuse coefficients/intercepts, and parameter-only clones discard fit
state while preserving constructor controls, including the solver.

`solver='native-newton'` is an identified native extension retaining the earlier
dense damped eigen/Newton implementation. It requires positive nonzero-power
identity trials. Earlier Newton-specific reference/unit fixtures select this option explicitly;
their geometry, tolerances and expected values are retained.

`solver='newton-cholesky'` implements Source's Newton iteration contract for
dense and CSR fits. It uses weighted pointwise curvature, the Source 25%
curvature-warning rule, absolute curvature in the Hessian, 21 backtracking
attempts, and joint gradient/Newton-decrement convergence checks. It falls back
to L-BFGS on curvature, singular/ill-conditioned Hessian or failed line search,
with Source's remaining-iteration accounting. `optimization_message_` identifies
the fallback reason. The CSR path builds the feature-square Hessian directly;
it does not densify the design. This solver has quadratic feature memory.

The native PSD Hessian solve uses Cholesky and an exact inverse one-norm
condition check. SciPy uses LAPACK symmetric factorization and a condition
estimate. Those numerical kernels can choose different paths near singularity;
universal fitted/iteration parity is not claimed. Some identity-link fallback
fixtures retain strict coefficient/iteration differences, in addition to the
known boundary-power score differences.
See [COVERAGE.md](COVERAGE.md) for validation and remaining differences.

## Mode seeking, spectral methods and kernel density

`mean_shift`, `affinity_propagation`, `spectral_clustering` and
`estimate_bandwidth` and `get_bin_seeds` are exported by `sklearn_cluster`.

Bandwidth estimation uses the existing automatic nearest-neighbor search in
500-row query batches. It includes each query point itself and averages the
largest returned neighbor distance, with NumPy-compatible batch summation.
It does not allocate a full sample-by-sample distance matrix. The runtime can
still be quadratic; use `n_samples` for a seeded subset when appropriate.
Successful estimates preserve the caller's IEEE flags and halting modes.

```fortran
program bandwidth_batches_example
 use sklearn, only: dp, estimate_bandwidth
 implicit none
 real(dp) :: x(1001,2), bandwidth, sampled
 integer :: i
 do i=1,size(x,1)
  x(i,:)=[real(i-1,dp)/100,real(mod(i,11),dp)/10]
 end do
 bandwidth=estimate_bandwidth(x,quantile=.3_dp)
 sampled=estimate_bandwidth(x,quantile=.3_dp,n_samples=201,random_state=42)
 if(bandwidth<=0.or.sampled<=0)error stop
 print *, 'Batched and seeded-subsample bandwidth estimates: PASS'
end program
```
 `spectral_embedding`
is exported by `sklearn_manifold` and implemented in `sklearn_spectral`.
`kernel_density` is exported by `sklearn_neighbors` and implemented in
`sklearn_density`. All five types are available through `use sklearn`.

MeanShift has `fit`, `fit_predict` and nearest-center `predict`. A positive
`bandwidth` selects the radius; default `-1` calls `estimate_bandwidth(x)` using
all rows and quantile 0.3. The helper accepts an optional quantile in `[0,1]`,
positive `n_samples` and nonnegative integer `random_state` (default 0).
Subsampling follows NumPy legacy RandomState permutation without replacement;
requests at least as large as the dataset still permute all rows. To fit using a
subsampled estimate, assign the helper's returned positive value to `bandwidth`.
The estimator's automatic estimate continues to use all rows.
`bandwidth_` holds the fitted value, including zero if automatically estimated.
Pass alternative seeds as `call model%fit(x,seeds=initial_locations)`.
Set `bin_seeding=.true.` to use grid bins spaced by the fitted bandwidth,
with `min_bin_freq` (default 1) controlling the minimum bin population.
Explicit fit seeds take precedence over bin seeding. The public helper
`get_bin_seeds(x,bin_size,min_bin_freq,binning_failed,float64_width)` exposes the same seeds:
nearest-even bin rounding, first-seen bin order, float32 coordinate/multiplication
rounding returned as real64, and original-point fallback when every point forms
its own selected bin. Its optional logical output, and the estimator's native
`binning_failed_` diagnostic, identify that fallback rather than emitting a Python
warning. The optional `float64_width=.true.` preserves float32 bin coordinates
but multiplies in real64, matching a NumPy float64 scalar rather than a Python
float. Automatic estimator bandwidths use this mode, matching sklearn's promotion.
A zero helper bin size returns the input values, including automatically
estimated zero bandwidth. No qualifying bins return an array of shape `(0,p)`;
fitting with no qualifying seeds fails clearly. Native helper widths must be
finite and nonnegative, frequencies positive, and bin coordinates and products
representable in their selected precision; nonfinite inputs and overflowing coordinates are rejected.
See [the example](../example/mean_shift_bins.f90).
`cluster_all=false` marks training points farther than the bandwidth from any
center as -1; prediction still assigns every query to its nearest center.
Inspect `cluster_centers_`, `labels_`, `n_iter_` and `converged_`. The iteration
counter matches sklearn's completed-update convention: `max_iter=0` still
performs the first update of each seed.


MeanShift uses automatic radius-neighbor search for each mode update and for
near-duplicate center removal. Member rows retain the backend's neighbor order;
one-feature means use NumPy's pairwise reduction. Fitted label assignment uses
automatic nearest-center search; prediction uses the brute argmin path, matching
sklearn's distinct methods. No full sample-by-center distance table is stored.
Successful fit and predict calls preserve IEEE flags and halting modes.
`n_features_in_` reports the fitted width and changes on refit. `fit_predict`
also accepts the optional `seeds` matrix used by `fit`.

```fortran
program mean_shift_neighbors_example
 use sklearn, only: dp, mean_shift
 implicit none
 type(mean_shift) :: model
 real(dp) :: x(120,2), starts(2,2), query(1,2)
 integer, allocatable :: labels(:), prediction(:)
 integer :: i
 do i=1,size(x,1)
  x(i,:)=[real((i-1)/40,dp)*10,real(mod(i,5),dp)*.01_dp]
 end do
 starts(1,:)=x(1,:);starts(2,:)=x(41,:)
 model%bandwidth=.5_dp;model%cluster_all=.false.
 labels=model%fit_predict(x,seeds=starts)
 query(1,:)=x(81,:);prediction=model%predict(query)
 if(any(labels(81:)/=-1).or.prediction(1)<0)error stop
 if(model%n_features_in_/=2)error stop
 print *, 'Seeded neighbor modes, training orphans and query prediction: PASS'
end program
```

AffinityPropagation has `fit`, `fit_predict` and, for feature-input fits,
`predict`. Use `affinity='euclidean'` (default) or `'precomputed'` similarities,
`damping` in `[0.5,1)`, `max_iter`, `convergence_iter` and `random_state`.
`preference=huge(1._dp)` selects median similarity; any other finite scalar is
used directly. `cluster_centers_indices_` are one-based training indices,
whereas `labels_` are zero-based. `affinity_matrix_` stores the working
similarities including preference diagonals and tiny perturbations, as in
sklearn. Inspect `converged_` and `n_iter_`; a fit without exemplars produces
empty centers and -1 labels/predictions. Equal-similarity special cases have
`n_iter_=0`. Precomputed fits have no feature-space prediction.

```fortran
type(spectral_clustering) :: model
model%n_clusters=3
model%affinity='rbf'
model%gamma=0.3_dp
model%assign_labels='cluster_qr'
call model%fit(x)
print *, model%labels_
```

SpectralClustering has `fit`, `fit_predict`, `affinity_matrix_`, `embedding_`
and `labels_`. Choose `affinity='rbf'`, `'nearest_neighbors'` or `'precomputed'`.
Nearest-neighbor affinities use `n_neighbors=10` by default and include self
before symmetrization. `assign_labels='kmeans'` (default) uses `n_init` and
`random_state`; `'cluster_qr'` uses deterministic pivoted QR/SVD assignment.

SpectralEmbedding has `fit`, `fit_transform`, `affinity_matrix_` and
`embedding_`. Its default affinity is nearest neighbors, with `n_neighbors=0`
selecting `max(1,n_samples/10)`; `n_neighbors_` reports that value.
For RBF, `gamma=-1` selects `1/n_features`; `gamma_` reports it. Default
`n_components=2` must be below the sample count. Both spectral types report
`n_connected_components_`. They provide training embeddings only; arbitrary
eigenvector signs/rotations and label permutations are not meaningful.

KernelDensity provides `fit(x,sample_weight=...)`, `score_samples`, total
log-density `score`, and Gaussian/tophat `sample`. Kernels are `'gaussian'`,
`'tophat'`, `'epanechnikov'`, `'exponential'`, `'linear'` and `'cosine'`.
Set `bandwidth_rule='scott'` or `'silverman'` for the sample-count rules;
the default `'fixed'` uses positive finite `bandwidth`. `bandwidth_` is fitted.

`algorithm='auto'` selects a KD-tree; explicit `'kd_tree'` and `'ball_tree'`
are supported. `leaf_size`, `breadth_first`, `atol` and `rtol` control tree
construction and scoring. `metric` accepts Euclidean, Manhattan, Chebyshev and
Minkowski families and aliases; `p` and optional `metric_weights(:)` map to
Minkowski metric parameters. See COVERAGE.md for the source weighted-KD bound
behavior and non-Euclidean normalization. All-zero sample weights are valid
and give NaN scores. Compact kernels return negative infinity outside support.

```fortran
use sklearn, only: dp,kernel_density
use sklearn_legacy_rng, only: legacy_random_state
type(kernel_density) :: model
type(legacy_random_state) :: rng
real(dp), allocatable :: x(:,:),draws(:,:)
! Populate finite training x first.
model%algorithm='ball_tree'
model%kernel='tophat'
call model%fit(x)
draws=model%sample(5,random_state=42)
call rng%seed(42)
draws=model%sample(5,random_state=rng) ! advances the caller's stream
```

`sample(0,seed)` returns an empty matrix. Sampling follows NumPy draw order;
tophat uses the source incomplete-gamma mapping. Run `density_seeded_sampling`
for a complete example. Fitted tree diagnostics and copy-out array layouts are
specified in COVERAGE.md.

## FastICA

```fortran
use sklearn, only: dp, fast_ica
type(fast_ica) :: model
real(dp), allocatable :: x(:,:), sources(:,:), reconstructed(:,:)
! Populate x(samples, features) with finite observations.
model%n_components=2
model%algorithm='parallel'  ! or 'deflation'
model%whiten='unit-variance' ! 'arbitrary-variance' or 'none'
model%fun='logcosh'         ! also 'exp' and 'cube'
model%random_state=42
sources=model%fit_transform(x)
reconstructed=model%inverse_transform(sources)
```

`model%whiten_solver` accepts `svd` (default) or `eigh`. Eigh whitening uses
the centered cross-product, lower-triangle symmetric eigenvectors, descending
eigenvalues and sklearn 1.6.1's 10*machine-epsilon eigenvalue floor. Both
algorithms use private NumPy-compatible seeded normal starts and leave
Fortran's global random stream unchanged. `unmixing_` stores the fitted
rotation, including unit-variance scaling.

`fit=fastica(x,...)` exposes the functional sklearn counterpart through
`sklearn_fast_ica`, `sklearn_decomposition` and `sklearn`. The owned
`fastica_result` contains whitening(components,features),
unmixing(components,components), sources(samples,components), mean(features),
n_iter and a native converged flag. Defaults match the fitted type; the native
seed defaults to 0 and n_components=0 represents Source None. Keywords include
algorithm, whiten, fun, alpha, max_iter, tol, w_init, whiten_solver,
random_state and compute_sources. Use whiten='none' for Source whiten=False.
Whitening and mean are unallocated without whitening. Sources are unallocated
when compute_sources=false and whitening is arbitrary-variance or none.
Sklearn 1.6.1 still returns unit-variance sources with compute_sources=false;
this behavior is retained. See `example/fastica_sources.f90`.

For a callable contrast, associate `model%contrast_proc` or pass
`contrast_proc=callback` to fastica. The `fastica_contrast` interface is
`subroutine callback(x,g,gprime)`: x is a real64 matrix (components,samples),
g has the same shape, and gprime returns the mean derivative per component.
Deflation supplies one row. This adapts Python's rank-dependent callable
interface to fixed Fortran ranks. The callback takes precedence over the
named fun selector. Custom arguments can be captured in its host context;
keep an associated procedure valid for later refits. Fit and functional calls
preserve caller IEEE flags and halting modes.

Numerical backend differences can change longer fixed-point trajectories,
including unmixing/source values and component signs or order. The full
reference grid remains strict by default, with diagnostic mode retaining
failures. The single-step grid separately tests each solver's update without
replacing longer fits. Existing SVD retained-rank and unwhitened input shape
restrictions remain documented in COVERAGE.md.

`components_` has shape (components, features), `mixing_` has shape
(features, components); the latter is the Moore-Penrose inverse. With reduced
dimension, inverse transformation reconstructs the retained subspace.
`whiten='none'` expects already-whitened input and does not center it.
`converged_` reports whether every extracted component met `tol` before the
iteration limit. See the runnable `independent_components` example.

## Isotonic regression and kernel feature maps

```fortran
use sklearn, only: dp, isotonic_regression, rbf_sampler, nystroem
type(isotonic_regression) :: monotone
type(rbf_sampler) :: fourier
type(nystroem) :: landmarks
real(dp), allocatable :: t(:), y(:), x(:,:), fitted(:), z(:,:)
! Populate scalar inputs t and targets y; x is (samples, features).
monotone%auto_increasing=.true.
monotone%out_of_bounds='clip'
fitted=monotone%fit_transform(t,y)
! Optional third argument to fit/fit_transform: sample_weight(:).
fourier%n_components=500
fourier%gamma_scale=.true.
fourier%random_state=42
z=fourier%fit_transform(x)
landmarks%n_components=30
landmarks%kernel='rbf'
landmarks%gamma=0.5_dp
z=landmarks%fit_transform(x)
```

Use `isotonic_fit(y, sample_weight, increasing, y_min, y_max)` for the
standalone ordered-vector fit; all arguments after `y` are optional.
`check_increasing(t,y)` returns the Spearman-sign direction. The type's
`increasing` logical defaults true and `auto_increasing` overrides it when set.
The default outside-domain isotonic prediction is a quiet NaN; use `clip`
for endpoint predictions or `raise` for an error. See `COVERAGE.md` for the
one-threshold special case and supported subsets. Run the
`monotone_kernel_features` example for monotone fitting and kernel errors.

## Paired predictor/response latent components

```fortran
use sklearn, only: dp, pls_regression, pls_canonical, cca, pls_svd
type(pls_regression) :: model
real(dp), allocatable :: x(:,:), y(:,:), xs(:,:), ys(:,:), prediction(:,:), reconstructed(:,:)
! Populate x(samples, features) and y(samples, targets).
model%n_components=2
model%tol=1.e-8_dp
xs=model%fit_transform(x,y)
ys=model%transform_y(y)
prediction=model%predict(x)
reconstructed=model%inverse_transform(xs)
```

All four cross-decomposition types accept rank-two response matrices, including
one-column responses. `fit_transform` returns the X transform; call
`transform_y` to obtain the Y transform. PLSRegression, PLSCanonical and CCA
provide reconstruction for each side via `inverse_transform` and
`inverse_transform_y`, and predictions with shape (samples, targets).
`coef_` has shape (targets, features), following sklearn 1.6.1.

PLSCanonical additionally accepts `algorithm='svd'`; its default is `nipals`.
PLSRegression and CCA support NIPALS only. PLSSVD computes a full SVD of the
centered/scaled cross-covariance and provides transforms without a regression
prediction or inverse API. See `COVERAGE.md` for component/rank restrictions
and early-stop semantics. Run the `paired_latent_components` example.

## MDS and locally linear embedding

```fortran
use sklearn, only: dp, mds, locally_linear_embedding
type(mds) :: scaling
type(locally_linear_embedding) :: lle
real(dp), allocatable :: x(:,:), query(:,:), coordinates(:,:), projected(:,:)
! Populate x(samples, features) and query(new_samples, features).
scaling%random_state=42
coordinates=scaling%fit_transform(x)
! Optional second argument: init(samples, embedding_dimensions).
! For nonmetric MDS: scaling%metric=.false.
! For distances as input: scaling%dissimilarity='precomputed'.
lle%n_neighbors=8
lle%n_components=2
coordinates=lle%fit_transform(x)
projected=lle%transform(query)
```

`mds%normalized_stress` accepts the strings `auto`, `true`, or `false`.
There is no MDS query transform. All four `standard`, `hessian`, `modified` and `ltsa` LLE methods support
query transforms through local barycentric projection. The implementation
uses a dense eigensolver and one-based fitted neighbor indices. See
`COVERAGE.md` for rank/connectivity limits and the sklearn 1.6.1 MDS stress
convention. Run the `manifold_coordinates` example.

## Functional SMACOF

`smacof(dissimilarities,...)` returns an owned `smacof_result` containing
`embedding(samples,components)`, `stress`, `n_iter`, `n_init_effective`,
`normalized_stress` and a native `converged` flag for the stopping criterion.
Defaults are metric=true, n_components=2, n_init=8, max_iter=300, eps=1e-3,
random_state=0 and normalized_stress='auto'. The seed is a nonnegative native
integer; initialization uses private NumPy-compatible RandomState draws in
row order and does not change Fortran's global random stream.

Optional `init(samples,components)` is copied, determines the embedding
dimension and forces one run. Other runs share the seeded stream and the
first lowest-stress run is retained. `normalized_stress` accepts logical
values or the strings auto/true/false. Normalized stress requires nonmetric
fitting. Nonmetric dissimilarities with zero in the upper triangle are
missing; nonzero entries are fitted by isotonic regression in row order.
The sklearn 1.6.1 asymmetric upper-triangle disparity update, full-matrix
normalization, pre-update stress and scaled-stress stopping are retained.

The function accepts finite square matrices with sklearn's symmetry tolerance
(absolute 1e-10 and relative 1e-5), including negative values and nonzero
diagonals as permitted by that Source API. It accepts one sample. Degenerate
numerical outputs and iteration counts follow Source behavior; an all-zero
metric matrix runs to the cap with a zero embedding and stress. Explicit
warnings, verbosity, n_jobs and Python RandomState objects are not exposed.
Successful calls preserve caller IEEE flags and halting modes.

The `mds` estimator now uses this solver and the same seeded stream. Its
established stricter precomputed-input checks and one-step all-zero metric
shortcut remain native adaptations: at least two samples, nonnegative
distances, zero diagonal and tighter symmetry. Its default n_init remains 4.
See `example/smacof_embedding.f90`.

## Kernel regression and one-class SVM

```fortran
use sklearn, only: dp, svr, nu_svr, one_class_svm
type(svr) :: regression
type(nu_svr) :: adaptive
type(one_class_svm) :: novelty
real(dp), allocatable :: x(:,:), y(:), query(:,:), prediction(:), score(:)
integer, allocatable :: labels(:)
! Populate x(samples, features), y(samples) and query(new_samples, features).
regression%c=2
regression%epsilon=0.1_dp
regression%gamma=0.7_dp
call regression%fit(x,y)
prediction=regression%predict(query)
adaptive%nu=0.4_dp
call adaptive%fit(x,y)
! adaptive%epsilon_ records its learned tube width.
novelty%nu=0.2_dp
call novelty%fit(x)
score=novelty%decision_function(query)
labels=novelty%predict(query)
```

The optional last fit argument is `sample_weight(:)` for all three types.
SVR/NuSVR score also accepts optional sample_weight for weighted R2.
For gamma strings, leave `gamma=-1` and set `gamma_rule='scale'` or `'auto'`.
For dense fits, `support_` uses original one-based training indices; `dual_coef_` is a vector
and `intercept_` is a scalar. For dense linear fits, `coef_` is a feature vector; CSR linear fits expose
canonical one-row `coef_csr_` and leave `coef_` unallocated.
With `kernel='precomputed'`, predict from the query-to-training Gram matrix.
SVR, NuSVR and OneClassSVM accept finite square indefinite/asymmetric input
and support sigmoid with signed coef0. Each exposes shrinking, defaulting true.
SVR/OneClassSVM follow Source LIBSVM Solver; NuSVR follows Solver_NU.
converged_/fit_status_ report its cached-gradient stopping/cap status;
kkt_violation_ independently replays the original double-kernel residual. Check `converged_` or `fit_status_` after capped
fits. One-class labels are +1/-1, with zero decisions labeled -1.
See `COVERAGE.md` for supported kernels, weights and nu restrictions. Run the
`kernel_regression_outliers` example.

SVR, NuSVR and OneClassSVM also accept `csr_matrix` for all fit and query
bindings, including regression score and one-class fit_predict/score_samples.
A CSR fit retains `x_fit_csr_` and `support_vectors_csr_` and leaves the dense
`x_fit_` and `support_vectors_` arrays unallocated. Dense query arrays are
converted to CSR after a sparse fit; CSR queries after a dense fit are rejected,
following sklearn. Sparse precomputed kernels are rejected. Refitting can
switch the fitted representation and clears stale storage and linear coefficients.

The adapter sorts owned copies, preserving caller storage. Duplicate entries
and explicit zeros remain stored, following LIBSVM's merge-based sparse dot and
distance calculations. The tested SciPy wheel's equal-column sorting order is
retained; that order can depend on the upstream C++ library for noncanonical
CSR. Scale gamma uses sparse mathematical first/second moments, including
coalescing duplicates for the second moment, as in sklearn. For zero-weight
CSR fits, `support_` follows sparse LIBSVM's indices in the filtered
positive-weight problem, shifted to one base. Support-vector rows contain the
actual original observations. This differs from this package's established
dense-fit index convention and is retained for reference compatibility.

NuSVR additionally exposes native diagnostics dual_variables_(n_samples,2),
the two nonnegative unscaled dual copies in original-row order, and
epsilon_signed_, the signed Solver_NU tube threshold. epsilon_ retains its
nonnegative clipped interpretation: max(0,epsilon_signed_). These diagnostics
are native storage/inspection adapters, not extra algorithms or Python sklearn
attributes. Zero threshold is valid for NuSVR and is not used to rescale duals.

The native n_support_ count is the actual number of support rows. The
installed sklearn 1.6.1 sparse regression/one-class getter can read an
uninitialized count; reference validation records that value diagnostically
and checks the Source support-vector row count instead.

The native optimizer still constructs a dense sample-by-sample Gram matrix;
CSR fitting avoids the sample-by-feature design and dense support-vector
storage. Linear CSR coefficients use `coef_csr_`, a canonical one-row CSR
matrix with the original feature width, without a dense feature accumulator.
Dense linear fits use `coef_`; nonlinear and dense refits clear `coef_csr_`.
All three types use the translated Source solvers and kernel controls above; the nonnegative-weight
policy and native default tolerances/iteration cap remain.

## Power transforms

```fortran
use sklearn_preprocessing, only: power_transformer, power_transform
use sklearn_common, only: dp
implicit none
type(power_transformer) :: power
real(dp) :: x(6,1)
real(dp), allocatable :: z(:,:),restored(:,:)
x(:,1)=[-3._dp,-1._dp,0._dp,1._dp,4._dp,12._dp]
z=power%fit_transform(x)             ! default Yeo-Johnson, standardized
restored=power%inverse_transform(z)
! power%lambdas_ is one fitted power per feature.
! Set power%method='box-cox' before fitting strictly positive data.
! Set power%standardize=.false. to return unstandardized power values.
```

Fit only on training rows, then call `transform` for new rows. NaNs pass through;
all-missing columns fail. Box-Cox also rejects nonpositive and constant training
columns. The free `power_transform(x, method, standardize)` returns an owned
real64 matrix and defaults to Yeo-Johnson with standardization. Both APIs accept
dense matrices; sparse input, Python copy/in-place controls and feature names
are outside this interface.

Queries use the live `method` and `standardize` options. A standardized fit
caches a StandardScaler; a later unstandardized fit retains that cache, matching
sklearn. Enabling standardization without a cached scaler raises a diagnostic.
`mean_` and `scale_` expose copies of the cached scaler moments: initially
unallocated with standardize=false, retained across such refits, and replaced
by standardized fits. Editing these copies does not alter the private scaler.
`n_features_in_` records the latest fit width.

Inverse maps retain source NaN/infinity outcomes outside the real domain or at
overflow boundaries. Forward standardized maps reject infinities through the
scaler. Fitting a constant Yeo-Johnson column skips the power operation in
fit_transform; a subsequent transform still evaluates the power formula, so
very small constants can round differently. Box-Cox likelihood uses a stable
log-variance calculation and Brent optimization; extreme fitted-power bounds
use a native bisection equivalent of SciPy's maximum-transform constraint.
See `example/power_transforms.f90`.

## Discretization

```fortran
use sklearn
implicit none
type(kbins_discretizer) :: bins
real(dp) :: x(8,2),weights(8)
real(dp), allocatable :: codes(:,:),approximate(:,:)
x(:,1)=[0._dp,1._dp,2._dp,3._dp,4._dp,6._dp,8._dp,12._dp]
x(:,2)=x(:,1)**2; weights=1
bins%strategy='quantile'
bins%encode='ordinal'                 ! or 'onehot-dense'
codes=bins%fit_transform(x,n_bins=[3,4],sample_weight=weights)
approximate=bins%inverse_transform(codes)
! bins%n_bins_ are actual counts; bins%bin_edges_(j)%values are edges.
! Use bins%transform(x_new) for new samples.
```

The fragment illustrates weighted fitting; `example/discretization.f90` is a
complete executable for queries and approximate inversion. Without a per-feature argument,
`bins%n_bins` supplies the requested count (default 5). Quantile and k-means
accept weights; uniform binning does not. Ordinal codes start at zero and use
real64 storage. The inverse returns bin midpoints; constant columns return NaN.
Dense one-hot outputs concatenate feature blocks in input-feature order.

`subsample=200000` and integer(int64) `random_state=0` control seeded row
sampling. Set subsample=0 for Python subsample=None. Sampling uses a complete
NumPy-compatible permutation without replacement and leaves caller data and the
global Fortran RNG unchanged. Optional `rng=` in fit/fit_transform accepts a
mutable legacy_random_state; it advances only when sampling actually occurs.
As in sklearn 1.6.1, sample weights are validated against the sampled row count
and are not resampled alongside X. A full-length weight vector is therefore
rejected when rows were subsampled.

`transform_csr` and `fit_transform_csr` return owned CSR one-hot maps with one
stored 1 per input feature per row. Both onehot encodings are accepted. The
native default remains encode='onehot-dense'; transform always returns a dense
real64 representation, including when encode='onehot'. Select the explicit CSR
method when sparse storage is wanted. Ordinal maps remain dense. inverse_transform
accepts dense or CSR one-hot input, including raw duplicates/unsorted indices,
soft/signed entries and implicit zeros. It follows source argmax and rejects
feature blocks whose sum is zero. Ordinal inverse truncates toward zero and
supports Python-style negative indices, then uses source midpoint arithmetic.

Fit accepts optional feature_names= vectors of feature_string and records
feature_names_in_. Unnamed refits clear those input names. get_feature_names_out
checks optional input_features and uses the cached encoder categories when one
exists; otherwise it returns input names. Generated names are x0_0.0, x0_1.0, etc.
Queries use live encode. An ordinal refit retains an earlier one-hot encoder,
including its categories and names; a later onehot query can therefore raise an
unknown-bin or cached-width diagnostic. Enabling onehot without an encoder
raises a diagnostic. Native n_features_out_ describes the latest fitted encoding
request; live output or cached name widths can differ.

Automatically pruned ordinal fits may have zero bins: forward codes remain
zero, while inverse indexing fails. One-hot fitting with zero categories fails.
Numeric dtype/memory-order controls and Python warnings are outside this real64
interface. See [the sparse example](../example/kbins_sparse.f90).

## Sparse inverse covariance

```fortran
use sklearn
implicit none
type(graphical_lasso) :: graph
real(dp) :: covariance(3,3)
covariance=reshape([1._dp,0.6_dp,0.1_dp,0.6_dp,1._dp,0.4_dp,0.1_dp,0.4_dp,1._dp],[3,3])
graph%covariance='precomputed'
graph%alpha=0.2_dp; graph%tol=1.e-8_dp; graph%enet_tol=1.e-10_dp
call graph%fit(covariance)
! graph%precision_ is the sparse inverse covariance estimate.
! Check graph%converged_, graph%n_iter_ and graph%dual_gap_.
! With sample data use covariance='empirical' (default) and fit(x_train).
! Then graph%mahalanobis(x_new) and graph%score(x_new) use the fitted mean.
```

`alpha` penalizes off-diagonal precision entries. `costs_(:,1)` stores the
shifted objective; `costs_(:,2)` stores dual gaps. Alpha zero uses a direct inverse
and records one diagnostic row with `n_iter_=0`. See `example/sparse_precision.f90`.

## Theil-Sen robust regression

```fortran
use sklearn
implicit none
type(theil_sen_regressor) :: robust
real(dp) :: x(8,1),y(8)
real(dp), allocatable :: prediction(:)
x(:,1)=[1._dp,2._dp,3._dp,4._dp,5._dp,6._dp,7._dp,8._dp]
y=2*x(:,1)+0.5_dp; y(1)=30
robust%tol=1.e-8_dp; robust%max_iter=1000
call robust%fit(x,y)
prediction=robust%predict(x)
! Inspect robust%converged_, robust%n_subpopulation_ and robust%breakdown_.
! Set robust%n_subsamples to control rows per subset (zero selects default).
! Set robust%max_subpopulation and robust%random_state for capped sampling.
```

The exhaustive path enumerates combinations; the sampled path retains its
one-based `subsets_` indices for inspection and reproducibility. See
`example/robust_subsets.f90` for comparison with ordinary least squares.

## Perceptron

`perceptron` is re-exported by `sklearn_linear_model` and `sklearn`; its
implementation uses the shared SGD engine with fixed perceptron loss and
constant learning rate, following sklearn 1.6.1. It accepts dense or CSR fit,
partial_fit, decision_function, predict and weighted score. Binary coefficients
and decision scores retain one positive-class row/column; multiclass uses OVR.
The lower sorted label wins zero binary margins and the first class wins ties.

Defaults are penalty='none' (Python None), alpha=1e-4, l1_ratio=.15, eta0=1,
fit_intercept=true, max_iter=1000, tol=1e-3, shuffle=true, random_state=0,
n_iter_no_change=5, warm_start=false, early_stopping=false and
validation_fraction=.1. Penalties include l1, l2 and elasticnet. `tol=-1` maps to
Python None. Seeded shuffling and shared stratified validation splits follow
Source. Validation stopping scores standard coefficients and retains the final
epoch. Sparse intercept updates use Source's 0.01 decay.

```fortran
type(perceptron) :: model
model%penalty='elasticnet';model%alpha=.01_dp
call model%fit(x,labels,sample_weight=weights)
model%warm_start=.true.
call model%fit(csr_batch,labels_next)
! Or start/continue a one-epoch stream:
model%early_stopping=.false.
call model%partial_fit(x,labels,classes=[-5,7,21])
```

Warm fit resets its sample clock and reuses published coefficients. Partial fits
retain training state and increment t_; the first call requires classes, which
may be reordered or duplicated, and batches may omit declared classes. Full fit
supports optional coef_init (rank-two, or a binary vector) and intercept_init
(vector, or a native scalar adapter). `sample_weight(:)` and sorted per-call
`class_weight(:)` are accepted; class_weight_balanced selects balanced full fits.
Balanced class weights and early stopping reject partial_fit, as in Source.

Fresh parameter clones discard learned state and preserve controls. CV/search
and nested pipelines support penalty, alpha, l1_ratio, eta0, tol, max_iter,
n_iter_no_change, random_state, shuffle, fit_intercept, warm_start, early_stopping
and validation_fraction. Direct pipeline fits retain warm state. Multiclass
wrappers accept weighted fits and incremental Perceptron bases.

n_features_in_, n_iter_, t_, classes_, coef_ and intercept_ expose fit state.
Native diagnostics include per-head epoch/convergence/loss arrays and
validation_mask_. Finite signed fitting sample weights and zero/negative explicit class weights
are accepted, following sklearn. Arbitrary NumPy buffer-alias mutation semantics, parallel jobs and verbose
callbacks remain outside this interface. Perceptron does not supply probabilities.

## Passive-aggressive classification and regression

```fortran
use sklearn
implicit none
type(passive_aggressive_classifier) :: classifier
type(passive_aggressive_regressor) :: reg
real(dp) :: x(4,2),y(4)
integer :: labels(4)
x(:,1)=[-2._dp,-1._dp,1._dp,2._dp]; x(:,2)=[0._dp,1._dp,0._dp,1._dp]
labels=[-3,-3,8,8]; y=2*x(:,1)-0.5_dp*x(:,2)+0.3_dp
classifier%shuffle=.false.; classifier%c=0.5_dp
classifier%loss='squared_hinge'       ! PA-II; default hinge selects PA-I
call classifier%fit(x,labels)
reg%shuffle=.false.; reg%epsilon=0.1_dp; reg%average=1
call reg%fit(x,y)
! Inspect coef_, intercept_, n_iter_, t_ and converged_.
! classifier%decision_function(x) is a rank-two array, including binary fits.
! Set tol=-1 for exactly max_iter passes; average=0 disables averaging.
```

`class_weight_balanced` selects balanced class weights. Classifier `fit` also
accepts optional `class_weight(:)`, one finite value per sorted class; this
native per-fit adapter represents sklearn's constructor class-weight dictionary.
Zero and negative weights are accepted, following Source. Choose balanced or
explicit weights. Both models expose `n_features_in_` after fitting.

The default seeded shuffle now follows sklearn's private NumPy seed draws,
forward xorshift permutations and independent multiclass OVR seeds. Each epoch
resets the xorshift seed and permutes the retained row order. Scalar seeds are
nonnegative; fitting preserves the global Fortran RNG, including shuffled fits.
Repeated cold fits reset coefficients and averaging state. Dense PA-I/PA-II fitting,
zero-row handling, delayed averaging and loss-based patience remain supported.
Both types accept `csr_matrix` in fit, predict and score. Classifiers also
accept CSR decision_function. Dense and CSR queries can follow either fit format.
CSR scoring accepts optional `sample_weight(:)`; PA fitting does not accept
sample weights. Regression's inherited weighted-fit adapters reject them.

CSR fitting preserves stored order, duplicate entries, explicit zeros and empty
rows. Norms sum squared stored entries, including duplicate entries separately,
following sklearn's sparse dataset contract. Sparse intercept updates use the
Source 0.01 decay; dense updates use 1.0. Averaging follows Source's lazy
weight-vector accumulation and touches stored entries at each update. Coefficient
and averaging vectors remain dense, without a dense samples-by-features cache.
Caller CSR buffers are preserved. Extreme finite rows retain Source
infinite squared norms and zero PA steps, with norm calculation restoring
caller IEEE halting modes and the overflow flag.
See `example/passive_aggressive.f90` for training accuracy and regression R2.

Set `warm_start=.true.` to continue dense or CSR `fit` calls. Each fit resets
`t_` to one before training and restarts stopping patience. Averaged regression
retains its internal standard/average buffers; averaged classification restarts
averaging from its published coefficients. These distinct sklearn behaviors also
apply when switching fit and partial_fit. Cold fitting discards previous state.
Warm classifiers allow relabeling when the number of planes stays compatible.
Feature/plane counts must match the reused coefficients. Enabling averaging on
a warm classifier is supported; a warm regressor requires existing average buffers.

Set `early_stopping=.true.` to hold out `validation_fraction` of each full fit
(default 0.1). Regression uses seeded ShuffleSplit; classifiers use a seeded
stratified split shared by their OVR heads. Validation rows never update weights,
intercepts, or averages. Each epoch scores its standard coefficients using R2 or
binary accuracy; average publication does not change stopping. Improvement uses
Source's strict score comparison, including zero tolerance and undefined R2 for
one-row validation sets. The last epoch is retained, without restoring a prior
best model. `tol=-1` disables patience while retaining the validation holdout.

Both `partial_fit` interfaces reject early stopping. Validation fractions must
lie in (0,1), including when early stopping is disabled. Splits must leave enough
training/validation rows and classifier class counts, as in sklearn. Full-fit
`t_` still counts all input rows per epoch, even held-out rows. `validation_mask_`
is a native diagnostic exposing the held-out rows; it is regenerated each fit
and cleared by fresh clones. Native `loss_` is zero for validation-stopped fits
because Source does not accumulate training loss in that mode.

Fresh clones discard learned PA state while preserving constructor controls.
This includes CV/search, nested pipelines, ensembles, multiclass wrappers,
multioutput regression, regressor chains and TransformedTargetRegressor.
Direct pipeline fits retain warm state. Search supports `C`, `loss`, `tol`,
`max_iter`, `n_iter_no_change`, `average`, `random_state`, `shuffle`,
`fit_intercept`, `warm_start`, `early_stopping`, `validation_fraction`, and
regression `epsilon`, including nested names.
Explicit per-call class weights remain a native fit adapter.

Both PA types now support `partial_fit` on dense or CSR batches. Each call runs
one epoch, ignores fit stopping, retains standard/averaged buffers, and advances
`t_` by the full batch row count. PA-I zero-norm rows still skip update and
averaging counts inside the epoch. Batch formats can switch while feature width
stays fixed; queries accept either format.

```fortran
reg%average=1
call reg%partial_fit(x_batch,y_batch)
call reg%partial_fit(csr_batch,y_next)
classifier%average=1
call classifier%partial_fit(x_batch,labels_batch,classes=[-4,7,21])
call classifier%partial_fit(csr_batch,labels_next)
```

First classifier partial calls require `classes`; repeated declarations may be
reordered or contain duplicates if their unique sorted values stay unchanged.
A batch can omit declared classes. Optional `class_weight(:)` is a per-call
native adapter in sorted class order. Balanced mode rejects the first partial
call; after a full fit it follows Source's per-batch rule and requires every
known class in that batch. Cold `fit` resets streaming state and class declarations;
`partial_fit` can continue an existing fit. Native validated constructor controls
continue to apply. Averaging can be disabled/re-enabled when existing average
buffers are available; enabling it after initialization without those buffers
rejects, as in Source. Positive averaging thresholds can change between calls.

Source 1.6.1's averaged classification intercept behavior is retained, including
its frozen binary standard bias and multiclass writes through previously
published intercept buffers. Published coefficients and biases therefore need
not be a simple mean across batches. Estimator-managed publication is modeled;
public Fortran arrays remain owned arrays. Warm fits and validation-based PA
stopping remain gaps.


## OPTICS

```fortran
use sklearn, only: dp,optics,cluster_optics_dbscan
implicit none
type(optics) :: model
real(dp) :: x(8,1)
integer, allocatable :: labels(:)
x(:,1)=[0._dp,.1_dp,.2_dp,.3_dp,5._dp,5.1_dp,5.2_dp,5.3_dp]
model%min_samples=2
model%min_cluster_size=3
labels=model%fit_predict(x)
! Reuse the fitted graph with a different extraction radius.
labels=cluster_optics_dbscan(model%reachability_,model%core_distances_,model%ordering_,.25_dp)
```

`fit` exposes `ordering_`, `predecessor_`, `reachability_`, `core_distances_`,
`labels_`, `cluster_hierarchy_`, resolved `min_samples_`, `min_cluster_size_`,
and `max_eps_`. Use `cluster_method='xi'` (default) or `'dbscan'`; configure
`xi`, `predecessor_correction`, `max_eps`, and `eps`. DBSCAN fits return an
empty `(0,2)` hierarchy. `cluster_optics_xi(reachability, predecessor, ordering,
min_samples, labels, clusters, xi, min_cluster_size, predecessor_correction)`
has allocatable output labels and hierarchy; its final three arguments are
optional. Row IDs and hierarchy endpoints are 1-based; cluster labels are
0-based, with noise -1 and root predecessors -1. See COVERAGE.md for distance,
fractional-size, infinity and complexity conventions.

Both estimator methods accept CSR real64 features and expose `n_features_in_`.
Sparse fitting uses brute neighbors. Supported sparse metrics include
Euclidean/l2, Manhattan/cityblock/l1, cosine and precomputed distances.
Set `metric='euclidean'` for ordinary sparse feature fitting: sklearn 1.6.1's
default Minkowski metric rejects a sparse reachability update, though an
all-unreachable graph can succeed without one. This conditional failure is
preserved. The functional CSR overloads accept integer counts or real64 fractions,
including 0.0 (which resolves to two neighbors). Integer zero is invalid.

CSR precomputed estimator fits make the diagonal explicit, following SciPy
setdiag behavior, including duplicate-diagonal canonicalization. The functional
graph overload uses supplied entries directly. Absent entries are absent edges,
and each row must store enough neighbors. CSR precomputed inputs may be
asymmetric and have nonzero diagonals. Caller storage remains unchanged.
CSR core queries are batched with sklearn's 16-bytes-per-neighbor budget rule.
Set native `model%working_memory` (MiB, default 1024), or the optional
`working_memory=` keyword on CSR `compute_optics_graph` calls, to adapt sklearn's
global configuration to a per-call Fortran setting. These are configuration
adapters, not additional clustering algorithms. Temporary distance/index
buffers are released after each batch; features and selected subsets stay sparse.
`core_batch_rows_`, `n_core_batches_` and `core_memory_exceeded_` report estimator
batching. Graph results expose `core_batch_rows`, `core_batches` and
`core_memory_exceeded`. The boolean replaces Source's warning when even one
query row exceeds the budget. Zero and finite negative budgets still process
one row, matching Source; nonfinite or byte-conversion overflow is diagnosed.
The budget targets core-neighbor outputs, not total process memory. Dense fits
retain their existing row-provider path and reset CSR batch diagnostics to zero.
The shared native precomputed_sparse_diagonal helper in sklearn_dbscan is an
internal storage adapter, not an additional public clustering algorithm.
Xi accepts zero. With xi=1, DBSCAN extraction is valid; Xi extraction gives a
controlled diagnostic corresponding to Source's division-by-zero exception.
Successful graph, estimator and extraction calls restore caller IEEE flags and
halting modes; invalid numeric arguments produce controlled diagnostics even
with floating-point traps enabled in optimized builds.


## BIRCH

```fortran
use sklearn, only: dp,birch
implicit none
type(birch) :: model
real(dp) :: x(8,1)
integer, allocatable :: labels(:)
x(:,1)=[0._dp,.1_dp,.2_dp,.3_dp,5._dp,5.1_dp,5.2_dp,5.3_dp]
model%threshold=.2_dp
model%branching_factor=2
model%n_clusters=0 ! Python n_clusters=None: retain leaf subclusters.
call model%partial_fit(x(:4,:))
call model%partial_fit(x(5:,:))
labels=model%predict(x)
model%n_clusters=2
call model%partial_fit() ! Recluster the existing leaf centroids.
labels=model%predict(x)
```

Methods are `fit`, `partial_fit` (optional X), `fit_predict`, `predict`,
`fit_transform`, and `transform`. The last two return Euclidean distances to
all `subcluster_centers_`, independent of the global cluster count.
`subcluster_labels_` maps each centroid to a zero-based global label;
`labels_` stores the last labeled input batch. `compute_labels=false` skips
that assignment. Global-only updates leave prior batch labels intact;
`predict` returns current labels. `insufficient_subclusters_` reports the
fallback when fewer centroids than requested remain. Tree controls must stay
fixed during incremental insertion; call `fit` to change them. See COVERAGE.md
for complexity, cluster-name and supported-input limits.

All six methods accept dense or CSR features. Dense and CSR streaming batches
and query storage may be mixed. CSR insertion densifies one row at a time,
following sklearn 1.6.1 `_iterate_sparse_X`: the last stored duplicate column
wins. Prediction and transform instead use every stored entry and stored-entry
row norms. Full squared Euclidean distances are clipped before choosing the
first nearest subcluster, so raw duplicate query rows can produce zero ties.
The complete feature matrix is never densified; CF summaries and centers
remain dense, and transform necessarily allocates its dense distance output.
With `compute_labels=false`, a refit retains any previously assigned `labels_`,
as in sklearn; a fresh unlabeled fit has no labels array.
`n_samples_seen_` and `insufficient_subclusters_` are native diagnostics.
Global cluster integer names can differ with equivalent Ward partitions.
The native fixed-tree-controls restriction above remains in force.


## QuantileTransformer

```fortran
use sklearn, only: dp,quantile_transformer
implicit none
type(quantile_transformer) :: model
real(dp) :: x(5,1)
real(dp), allocatable :: z(:,:),recovered(:,:)
x(:,1)=[0._dp,1._dp,2._dp,4._dp,8._dp]
model%n_quantiles=5
model%subsample=0 ! Python subsample=None; use every row.
model%output_distribution='normal' ! Or 'uniform' (default).
z=model%fit_transform(x)
recovered=model%inverse_transform(z)
```

Available methods are `fit`, `fit_transform`, `transform`, and
`inverse_transform`. Fitted arrays are `quantiles_` and `references_`, with
`n_quantiles_` and `n_features_in_` metadata. Subsampling uses `random_state`
and a native random stream. NaNs are supported; infinities are rejected.
All-missing columns map to NaNs, including finite queries. Normal scores
are clipped to finite tails, and out-of-range inverse values saturate at
learned endpoints. `output_distribution` may switch between uniform and
normal after fit because the learned percentile tables are distribution
independent. See COVERAGE.md for boundary and subsampling conventions.


## Chi-squared kernel feature maps

```fortran
use sklearn, only: dp,additive_chi2_sampler,skewed_chi2_sampler
implicit none
type(additive_chi2_sampler) :: additive
type(skewed_chi2_sampler) :: skewed
real(dp) :: x(3,2)
real(dp), allocatable :: z(:,:)
x(1,:)=[0._dp,1._dp]
x(2,:)=[1._dp,2._dp]
x(3,:)=[2._dp,0._dp]
additive%sample_steps=3
z=additive%fit_transform(x) ! 3 rows, 10 columns.
skewed%skewedness=.5_dp
skewed%n_components=100
skewed%random_state=42
z=skewed%fit_transform(x) ! 3 rows, 100 columns.
```

Both provide fit, transform and fit_transform and record n_features_in_.
The additive map also permits transform before fit. Its sample_interval=-1
selects defaults for sample_steps in 1..3; other counts need an explicit
nonnegative interval. Inputs must be nonnegative. The skewed map stores
random_weights_ and random_offset_; transform requires X > -skewedness.
Finite zero/negative skewedness is allowed on that shifted domain. See
COVERAGE.md for output column ordering, kernel definitions and RNG conventions.


## Classic gradient boosting regression

`gradient_boosting_regressor` is exported by `sklearn`, `sklearn_ensemble`, and
the focused `sklearn_classic_gradient_boosting` module:

```fortran
type(gradient_boosting_regressor) :: model
model%loss='huber' ! squared_error, absolute_error, quantile, or huber
model%alpha=.9_dp  ! quantile level or Huber threshold quantile, strictly (0,1)
model%n_estimators=100
call model%set_max_features(.5_dp)
call model%fit(x,y,sample_weight=weights)
prediction=model%predict(x_query)
stages=model%staged_predict(x_query) ! (n_queries,n_stages)
leaves=model%apply(x_query)          ! (n_queries,n_stages), 1-based IDs
```

Weights are optional. Absent weights use an unweighted default initializer;
explicit weights use the weighted mean or lower weighted percentile. Leaf
updates follow sklearn's weighted loss-specific line search. `init_zero=true`
represents `init='zero'`. The learned scalar `init_` stores the constant raw
initial prediction, and `estimators_(stage)` stores each component tree.
Learned fields also include `n_features_in_`, `n_estimators_`,
`n_trees_per_iteration_=1`, `max_features_`, `train_score_` and
`feature_importances_`. `huber_delta_` is a native per-stage diagnostic of the
threshold used before fitting each tree; it is zero for other losses.

Controls include `criterion='friedman_mse'` (default) or `squared_error`,
`max_depth`, typed `set_min_samples_leaf`/`set_min_samples_split`, `max_leaf_nodes`
(zero means None), `min_weight_fraction_leaf`, `min_impurity_decrease`,
`ccp_alpha`, and typed `set_max_features`. Learning rate must be finite and
nonnegative; zero fits component trees while leaving all predictions at the
initializer. Prediction uses the current `learning_rate`, including changes
after fitting. Score accepts optional sample weights. Weighted regression
boosters are supported by search, SelectFromModel, pipelines and the shared
regression ensemble dispatcher. Dense finite input only; custom initializers
and sparse input remain outside this interface. Both classic boosters support
the validation stopping controls described below.

## GradientBoostingClassifier

`fit(x,y,sample_weight)` and `score(x,y,sample_weight)` accept optional real64
weights. All observed integer classes remain in `classes_` and probability
columns, including classes with zero total weight; at least two classes must
have nonzero total weight. `n_classes_` records the full class count.
Stage trees support `max_leaf_nodes=0` (unlimited), `ccp_alpha=0`, and
`min_weight_fraction_leaf=0` by default. Search, SelectFromModel, pipelines,
voting, bagging and stacking accept this classifier and forward fit weights.

```fortran
use sklearn, only: dp,gradient_boosting_classifier
implicit none
type(gradient_boosting_classifier) :: model
real(dp) :: x(6,1)
integer :: y(6)
real(dp), allocatable :: probability(:,:),stages(:,:,:)
x(:,1)=[0._dp,1._dp,2._dp,3._dp,4._dp,5._dp]
y=[-4,-4,-4,7,7,7]
model%n_estimators=20
model%max_depth=1
model%loss='log_loss' ! Also exponential for binary labels.
call model%fit(x,y)
probability=model%predict_proba(x)
stages=model%staged_predict_proba(x)
```

Also available: decision_function, predict_log_proba, predict, score,
staged_decision_function, staged_predict and apply. Binary decisions have
shape (n,1); multiclass decisions (n,K). Staged outputs put stages on the last
axis; staged labels are (n,n_stages). Apply returns (n,n_stages,channels)
1-based native leaf IDs. `estimators_` is (stage,channel), where channel count
is one for binary labels and K for multiclass. Fitted fields include classes_,
class_prior_, init_ (raw initial scores), n_estimators_, n_trees_per_iteration_,
n_features_in_, train_score_ and feature_importances_. Set init_zero=true for
zero initial scores. Tree controls include max_depth, min_samples_leaf,
min_samples_split, typed set_max_features (zero restores all), criterion
(`friedman_mse` or `squared_error`), and min_impurity_decrease.
Both classic boosters share sklearn's advancing NumPy-compatible RandomState
across component trees. Binary ties at a zero decision select the positive class.
Learning rate is finite and nonnegative; prediction uses its current value.
see COVERAGE.md for loss, tree-backend and staged-memory conventions.

Both classic boosters support sklearn validation-based early stopping:

```fortran
model%n_iter_no_change=5    ! native 0 (default) represents sklearn None
model%validation_fraction=.1_dp
model%tol=1.e-4_dp
call model%fit(x,y,sample_weight=weights)
```

The validation fraction must be finite and strictly between zero and one;
`tol` must be finite and nonnegative. These bounds apply even when stopping is
disabled. A positive patience enables a seeded shuffle split for regression
or a stratified split for classification. Initializers, tree sample-count
fractions, gradients and training/OOB losses use the training partition.
Class validation uses all input rows and weights before the split; every raw
class must also occur in the training partition.

Stopping compares validation loss plus `tol` with the last patience entries.
The first stage that fails this comparison remains in the model. Learned
tree arrays and training/OOB histories shrink to the fitted stage count;
the requested `n_estimators` remains unchanged. Search and parameter-only
clones preserve these controls. Each warm fit recreates the split from the
current seed and resets the validation history, while retaining the tree RNG
state. As in sklearn 1.6.1, warm validation predictions advance from the first
retained stage on each fit. Changing or disabling stopping during warm growth
uses the current controls for the new fit. A NaN validation loss fails the
improvement comparison and stops fitting without a floating-point trap,
matching sklearn's accepted signed-weight fits. Source-undefined scores remain
identified separately in the validation reports.

Both classic boosters accept `subsample` in `(0,1]` (default one), including
through parameter search. Each stochastic stage samples
`max(1,int(subsample*n_samples))` rows without replacement using the same
advancing RandomState as its component trees. All class channels share the
stage mask. Trees and terminal updates use in-bag weights; predictions update
every row. With `subsample<1`, `train_score_` contains in-bag losses and
`oob_scores_`, `oob_improvement_`, and `oob_score_` expose sklearn's held-out loss
history, successive loss differences, and final OOB loss. Successive OOB losses
can use different held-out rows. A zero-total-weight in-bag or OOB loss is
rejected when normalization is required, as in sklearn. Refitting with
`subsample=1` deallocates the OOB arrays; the native scalar `oob_score_` resets
to zero. Fortran's fixed fields use this scalar convention where Python omits
the OOB attribute.

Both classic boosters support `warm_start` (default false). Increasing
`n_estimators` with warm start retains earlier trees, the fitted initializer,
training/OOB histories and the advancing RandomState. Current controls and data
apply to the new trees. A changed `random_state` does not reseed an existing
warm model; disabling warm start starts a fresh fit. Native clone sites in
search, selection, voting, bagging, stacking and validation preserve constructor
controls while clearing learned boosting state.

Warm histories follow sklearn's `np.resize` behavior: switching from stochastic
to full-data fitting retains and cyclically enlarges OOB arrays, with
`oob_score_` set to NaN; enabling OOB on a previously full-data model creates
zero prefixes. Equal-count calls retain the actual trees but reproduce sklearn
1.6.1's `n_estimators_ = tree_count + 1` metadata; staged methods and prediction
use the actual tree-array length. Reducing the requested tree count is rejected.
Classification warm fits require a stable tree-channel count. Changing channel
count is guarded explicitly instead of permitting an inconsistent fitted model.
Signed-weight cancellation can leave some sklearn scores undefined or propagate
non-finite internal gradients; public tree target validation remains finite-only.


## Ridge classification

```fortran
use sklearn, only: dp,ridge_classifier,ridge_classifier_cv
implicit none
type(ridge_classifier) :: classifier
type(ridge_classifier_cv) :: selected
real(dp) :: x(6,1),weights(6)
integer :: y(6)
real(dp), allocatable :: scores(:,:)
x(:,1)=[0._dp,1._dp,2._dp,3._dp,4._dp,5._dp]
y=[-4,-4,-4,7,7,7]
weights=[1._dp,2._dp,1._dp,1._dp,2._dp,1._dp]
classifier%alpha=1
call classifier%fit(x,y,sample_weight=weights)
scores=classifier%decision_function(x)
selected%alphas=[.1_dp,1._dp,10._dp]
selected%store_cv_results=.true.
call selected%fit(x,y,sample_weight=weights)
```

Both types expose fit, decision_function, predict and score, with coef_,
intercept_, classes_, n_features_in_ and native rank_. Coefficients are
(channels,n_features); decisions (n,channels), with one binary channel or one
per class. Optional class_weight in fit is a vector aligned to sorted labels;
alternatively set class_weight_balanced=true. class_weight and sample_weight
multiply. fit_intercept defaults true. RidgeClassifier supports alpha>=0;
RidgeClassifierCV requires positive alphas and implements default leave-one-out
negative-MSE selection. It adds alpha_, best_score_, cv_scores_, and optional
cv_results_(n,channels,n_alphas). It does not provide explicit-fold CV, arbitrary
scorers or probabilities. See COVERAGE.md for weighting and rank conventions.


## Multi-task sparse regression

```fortran
use sklearn, only: dp,multi_task_elastic_net,multi_task_lasso
implicit none
type(multi_task_elastic_net) :: model
real(dp) :: x(6,2),y(6,2)
real(dp), allocatable :: prediction(:,:)
integer :: i
do i=1,6
  x(i,:)=[real(i,dp),real(mod(i,2),dp)]
end do
y(:,1)=2*x(:,1)+1; y(:,2)=-x(:,1)+3
model%alpha=.05_dp; model%l1_ratio=.7_dp
call model%fit(x,y)
prediction=model%predict(x)
```

Use multi_task_lasso for the pure group L1/L2 penalty. Both types accept a
rank-two target matrix and return rank-two predictions. coef_ is
(n_targets,n_features), intercept_ is (n_targets). Set warm_start=true to reuse
coefficients on subsequent fits of the same shape. score returns the uniform
mean of per-target R2. Inspect n_iter_, dual_gap_, eps_ and converged_ for
stopping status. selection accepts cyclic/random with scalar random_state.
Finite alpha>=0 and l1_ratio in [0,1] include unpenalized/pure-L2 boundaries.
See COVERAGE.md for the objective and supported controls.


## Categorical Naive Bayes

```fortran
use sklearn, only: dp,categorical_nb
implicit none
type(categorical_nb) :: model
real(dp) :: x(4,2)
real(dp), allocatable :: probability(:,:)
x(1,:)=[0._dp,0._dp]; x(2,:)=[1._dp,0._dp]
x(3,:)=[1._dp,1._dp]; x(4,:)=[1._dp,1._dp]
call model%partial_fit(x(:2,:),[-3,-3],classes=[-3,9])
call model%partial_fit(x(3:,:),[9,9])
probability=model%predict_proba(x)
```

fit and partial_fit accept optional finite signed sample_weight. The first partial_fit must
supply all classes; batch fit infers them. Set alpha>=0 for smoothing,
fit_prior=false for uniform priors, or allocate class_prior in sorted class
order. min_categories reserves a scalar width; min_categories_per_feature
reserves feature-specific widths. `force_alpha` defaults to true, retaining zero
and tiny alpha; false floors alpha to 1e-10 for probability calculations without
changing the input field. Fixed `class_prior` values need not sum to one and
override `fit_prior`. Zero total weights and all-zero priors are accepted;
undefined source likelihoods/posteriors remain NaN without floating-point traps.
Finite real(dp) feature values are truncated toward zero before category validation,
matching scikit-learn dtype conversion. Values in (-1,0) therefore encode category zero.
Counts and feature log probabilities are available
as category_count_(j)%values and feature_log_prob_(j)%values, each with shape
(n_classes,retained_width). `n_categories_` reports the latest batch ranges,
matching sklearn, while accumulated tables retain their maximum widths.
Other methods are joint_log_likelihood,
predict_log_proba, predict and score. See COVERAGE.md for incremental metadata
and out-of-range category rules.

CategoricalNB participates in shared dense classifier dispatch for voting, bagging,
stacking, threshold wrappers and self-training. SelectFromModel supports fit,
prefit and partial_fit with an explicit importance callback; CategoricalNB has
no automatic coefficient or feature-importance attribute. Importance callbacks
must return finite values under the existing native selector contract.
MultiOutputClassifier supports categorical batch and incremental fits, with
per-output classes and ragged probabilities. ClassifierChain supports categorical
fit and available predict/probability/log-probability chain methods, optional
cross-validation and explicit/random output order. Categorical bases have no
decision_function. Appended chain responses obey the same category casting and
range checks as other categorical input. Fixed-threshold prediction
preserves NaN probabilities and assigns such rows to the negative class. Tuned
thresholds propagate undefined automatic grids and interpolated scores.


## Neighbor imputation and missingness indicators

```fortran
use sklearn, only: dp,knn_imputer,missing_indicator
use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan
implicit none
type(knn_imputer) :: model
type(missing_indicator) :: indicator
real(dp) :: x(3,2)
real(dp), allocatable :: completed(:,:)
logical, allocatable :: missing(:,:)
x(1,:)=[0._dp,10._dp]; x(2,:)=[2._dp,20._dp]
x(3,:)=[1._dp,ieee_value(0._dp,ieee_quiet_nan)]
model%n_neighbors=2; model%weights='distance'; model%add_indicator=.true.
completed=model%fit_transform(x)
missing=indicator%fit_transform(x)
```

KNNImputer's transform returns real(dp) values, optionally followed by fitted
missingness columns. Set keep_empty_features=true to retain all-missing
training columns as zeros. MissingIndicator returns logical values for dense inputs and exposes
1-based features_. Its features control is 'missing-only' or 'all'; set
error_on_new=false to accept new missingness without changing output width.
Both types provide fit, transform and fit_transform. Their `missing_values`
field defaults to NaN and also accepts numeric sentinels, including zero.
MissingIndicator accepts CSR input as well, except with either signed-zero
sentinel, which is rejected as in sklearn. Its default `transform` and
`fit_transform` return logical arrays for dense inputs and native CSR for CSR
inputs. Use `transform_dense`/`fit_transform_dense` to force logical dense
results, or `transform_csr`/`fit_transform_csr` to force CSR results from either
input storage. These typed methods adapt sklearn's `sparse=False/True` output
option; the default generic implements `sparse='auto'`.

Sparse results are owned, sorted numeric CSR with values 1 for true and no
stored false entries. Duplicate true entries use Boolean OR. This is an
explicit binding adaptation of sklearn's Boolean CSC results. Raw CSR input
entries are compared with the marker before duplicate sums, preserving Source
behavior even when the coalesced numeric value differs. Missing-only CSR
fitting/transformation uses stored-entry, row and selected-feature workspace,
without a feature-width lookup table. All-feature fitting necessarily exposes
a full `features_` vector. Explicit dense results are checked against default-
integer array capacity before allocation.

`get_feature_names_out()` returns `feature_string` values such as
`missingindicator_x0`. Optional `input_features` supplies a full vector of
native feature strings; its length must equal `n_features_in_`. Default naming
only materializes selected names, including for wide CSR input. Existing
composition naming remains supported. Pandas/string/object input, named data
frames and Boolean sparse storage are outside this numeric binding.

```fortran
program sparse_indicator_example
  use sklearn, only: dp,missing_indicator,csr_matrix,csr_from_arrays
  implicit none
  type(missing_indicator) :: indicator
  type(csr_matrix) :: x,mask
  logical,allocatable :: dense(:,:)
  indicator%missing_values=-9
  x=csr_from_arrays(2,3,[1,3,4],[1,3,2],[-9._dp,1._dp,-9._dp])
  mask=indicator%fit_transform(x)
  dense=indicator%transform_dense(x)
  print *,indicator%features_ ! 1, 2
  print *,dense
end program
```

With a non-NaN sentinel, input NaNs and infinities are rejected. Inputs retain
their original values; fitted training arrays are owned copies.

KNNImputer supports the named `metric='nan_euclidean'` and
`weights='uniform'` or `'distance'`. For a custom metric, set `metric='callable'`
and associate `metric_function` with a scalar real(dp) procedure taking
`(x(:),y(:),missing_values)`, all real(dp) inputs. It receives original rows,
including missing entries. For custom weights, set `weights='callable'` and
associate `weights_function` with a procedure taking a rank-two real(dp)
distance matrix and returning an allocated real(dp) matrix of the same shape.
Compatible named interfaces `imputer_distance` and `imputer_weights` are public.

Weight procedures run once per affected feature in each distance chunk, after
removing receivers whose potential donor distances are all NaN. Matrix rows
are receivers and columns are selected donors in NumPy partition order.
Distances may be NaN, infinite, negative or signed zero; returned NaN weights
become zero. Callback results follow NumPy masked-average data semantics,
including retained numerators for zero-sum or nonfinite divisions. Named
distance weights use reciprocal distances and suppress other donors when any
reciprocal overflows to infinity. Donor selection now matches the pinned
NumPy partition convention at tied cutoffs.

Both `transform(x,working_memory=...)` and
`fit_transform(x,working_memory=...)` accept an optional nonnegative finite
memory target in MiB (default 1024), adapting sklearn's global configuration
to a per-call control. It bounds the distance block, with at least one row;
other workspaces and callback allocations are additional. Zero requests
one-row blocks. Callbacks observe the resulting feature-specific batch shapes.
They are borrowed procedures: their code and host/module context must outlive
model use. Model assignment retains associations and copies training arrays.
Named metric/weight modes ignore the corresponding pointers. Missing or cleared
required pointers and incompatible weight-result shapes have diagnostics.
Successful KNN fitting and transformation preserve incoming IEEE flags and
halting modes. Python kwargs, sparse inputs, copy=False aliasing and warning
objects remain outside this binding. See COVERAGE.md for empty-column rules.

```fortran
program custom_knn_example
  use sklearn, only: dp,knn_imputer
  implicit none
  type(knn_imputer) :: model
  real(dp) :: x(3,2),query(1,2)
  real(dp), allocatable :: completed(:,:)
  x(1,:)=[0._dp,10._dp];x(2,:)=[1._dp,20._dp];x(3,:)=[2._dp,30._dp]
  query(1,:)=[.75_dp,-9._dp]
  model%missing_values=-9;model%n_neighbors=2
  model%metric='callable';model%metric_function=>missing_l1
  model%weights='callable';model%weights_function=>smooth_weights
  call model%fit(x)
  completed=model%transform(query,working_memory=0._dp)
  print *,completed
contains
  function missing_l1(a,b,missing_values) result(value)
    real(dp),intent(in) :: a(:),b(:),missing_values
    real(dp) :: value
    integer :: j
    value=0
    do j=1,size(a)
      if(a(j)==missing_values.or.b(j)==missing_values)cycle
      value=value+abs(a(j)-b(j))
    end do
  end function
  function smooth_weights(distances) result(weights)
    real(dp),intent(in) :: distances(:,:)
    real(dp),allocatable :: weights(:,:)
    weights=1._dp/(1+distances)
  end function
end program
```


## Gaussian process classification

```fortran
use sklearn, only: dp,gaussian_process_classifier
implicit none
type(gaussian_process_classifier) :: model
real(dp) :: x(6,1)
real(dp), allocatable :: probability(:,:)
integer :: i
do i=1,6
  x(i,1)=real(i-4,dp)
end do
model%amplitude=2; model%length_scale=1
call model%fit(x,[-3,-3,-3,9,9,9])
probability=model%predict_proba(x)
```

The kernel remains fixed during fit. Multiclass labels use one-vs-rest GPs
and normalized probabilities in sorted class order. Methods are fit, predict,
predict_proba, score and log_marginal_likelihood(). Inspect n_iter_ and
converged_ for each binary channel; max_iter_predict controls the iteration cap.
Posterior arrays pi_, w_sqrt_, posterior_mode_ and alpha_ have shape
(n_train,channels), with one binary channel or one per multiclass label.
See COVERAGE.md for the evidence/probability approximation and supported limits.


## B-spline features

```fortran
use sklearn, only: dp,spline_transformer
implicit none
type(spline_transformer) :: model
real(dp) :: x(5,1)
real(dp), allocatable :: basis(:,:)
x(:,1)=[0._dp,.5_dp,1._dp,1.5_dp,2._dp]
model%n_knots=3; model%degree=3; model%include_bias=.false.
basis=model%fit_transform(x)
```

Set knots='quantile' for empirical knot positions, or pass knots=positions to
fit/fit_transform for an explicit (n_base_knots,n_features) matrix.
extrapolation is 'constant', 'linear', 'continue', 'periodic' or 'error'.
Periodic fits require degree<n_base_knots. include_bias=false removes the
last basis per feature. Inspect base_knots_, extended knots_, n_features_in_
and n_features_out_. Transform returns real(dp) columns grouped by input
feature. Degree zero and repeated automatically generated knots are supported;
explicit knots must be strictly increasing.

`sample_weight=` in fit/fit_transform selects lower weighted quantiles, or
ignores nonpositive-weight samples when locating uniform extrema. Nonnegative
weights are the usual statistical case. Signed-weight ties use the portable native reconstruction of the installed
NumPy 2.2.6 AVX512 index order. The previously reported tie differences are
resolved against that baseline.

`transform_csr(x)` and `fit_transform_csr(x, knots, sample_weight, feature_names)`
return owned `csr_matrix` output from dense input. They retain the reference
active-support slots and explicit zeros, using compact per-row work buffers
without allocating a dense sample-by-output matrix. Dense transform methods
continue to return real64 arrays. Python sparse_output/order/copy flags are
represented by these typed return methods and native owned storage.

Fit accepts optional `feature_names=` as feature_string vectors. Names are
recorded in feature_names_in_; unnamed refits clear it. get_feature_names_out
accepts optional input_features, checks fitted names, and otherwise generates
x0_sp_0, x0_sp_1, etc. ColumnTransformer/FeatureUnion use the same names method.

Queries read the live degree, extrapolation and include_bias controls while
retaining the fitted spline degree, knots and coefficients. This preserves
source quirks when those controls change: output widths can differ from fitted
metadata or name counts, and some changes raise shape/index diagnostics.
Degree-zero dense constant right extrapolation and sparse periodic maps retain
the baseline's rejected configurations. Constant/repeated generated knots can
produce zeros or NaNs as in the baseline. These behaviors are covered by retained
source acceptance/rejection checks. See COVERAGE.md for numerical scope and the
[sparse example](../example/spline_sparse.f90).


## Primal linear support-vector models

```fortran
use sklearn, only: dp,linear_svc,linear_svr
implicit none
type(linear_svc) :: classifier
type(linear_svr) :: regressor
real(dp) :: x(4,1)
real(dp), allocatable :: prediction(:),decision(:,:)
x(:,1)=[-2._dp,-1._dp,1._dp,2._dp]
call classifier%fit(x,[-3,-3,9,9])
decision=classifier%decision_function(x)
regressor%epsilon=.1_dp
call regressor%fit(x,[-4._dp,-2._dp,2._dp,4._dp])
prediction=regressor%predict(x)
```

Both accept optional sample_weight. LinearSVC supports L2-regularized
`loss='hinge'` and `'squared_hinge'` (the default), with `dual='auto'` by default.
LinearSVR now defaults to `loss='epsilon_insensitive'` and `dual='auto'`, matching
sklearn's loss and solver selection. Choose `loss='squared_epsilon_insensitive'`
and `dual='false'` to retain the previous native primal squared-loss behavior.
LinearSVC also accepts class_weight (sorted class order) or a
class_weight_balanced flag. C, tol, max_iter, fit_intercept and intercept_scaling
control fitting. The intercept is penalized through its scaled synthetic
feature. Inspect converged_, n_iter_, objective_ and gradient_norm_;
classification diagnostics are per-channel where applicable. LinearSVR's
epsilon defaults to zero for either loss. See
COVERAGE.md for multiclass weighting, stopping and supported solver limits.

Both types also accept `csr_matrix` for fit, predict and score; LinearSVC's
decision_function accepts CSR as well. Any query representation can follow
either fit representation. Coefficients remain dense, as in sklearn, and no
training design is retained. L2 primal CSR fitting applies the synthetic intercept
virtually and uses sparse Hessian-vector products. Both L2 primal models use
LIBLINEAR's TRON trust-region algorithm and truncated CG for both input forms,
without dense design augmentation or a feature Hessian.
Duplicates, unsorted entries, explicit zeros and empty rows are supported
without changing caller storage. Sample/class weights and diagnostic fields
follow the existing primal squared-loss interfaces. See COVERAGE.md for the
reference checks and remaining API/backend limits.

LinearSVC accepts `dual='true'`, `'false'`, or `'auto'`. Hinge loss requires
the dual solver; squared hinge supports both. Auto chooses dual for hinge or
when the original sample count is less than the feature count. Dual fitting
uses LIBLINEAR's projected-gradient coordinate updates and shrinking. The
nonnegative `random_state` seed defaults to zero; one shuffle stream is shared
across sorted one-vs-rest channels. Zero-weight rows are removed after class
metadata and balanced weights are computed, matching the reference wrapper.
Search parameters accept loss, dual (logical or text), and random_state;
ensemble seeding includes LinearSVC.

Classifier `dual_objective_`, `duality_gap_` and `kkt_violation_` are per-channel
native diagnostics. Set `store_dual_variables=.true.` before fitting to retain
`dual_variables_(original_row,channel)`; this additional storage defaults off.
Zero-weight rows have zero alpha. Dual `gradient_norm_` is the maximum projected
coordinate gradient; primal fitting reports the actual gradient norm. A primal
refit clears dual state. `converged_` follows the LIBLINEAR iteration-cap status.
`multi_class='ovr'` remains the default. Select `'crammer_singer'` for joint
multiclass hinge fitting. That solver ignores the valid penalty, loss and dual choices,
as sklearn does, and uses sample/class costs for the true class. Binary output
is the difference of two jointly fitted class vectors. Search accepts
multi_class as well. Set `penalty='l1'` for sparse coefficients with squared-hinge OVR fitting.
The default remains `'l2'`. L1 supports `dual='false'` or `'auto'`; auto selects
primal even for a wide design. Hinge loss or explicit dual fitting with L1 is
rejected. Parameter search accepts penalty. The L1 solver follows LIBLINEAR
coordinate descent, active-feature shrinking and line search, using owned
signed sparse column nodes. Dense and CSR inputs share this engine; no dense
feature Hessian or augmented dense design is constructed. A single seeded
shuffle stream spans OVR channels, including the scaled synthetic intercept.

For L1 fits, objective_ is sum(abs(coef)) plus weighted squared-hinge loss,
including the L1 penalty on the unscaled synthetic-intercept coefficient.
gradient_norm_ reports the Euclidean norm of the minimum-norm L1 subgradient;
kkt_violation_ reports its largest absolute coordinate. Dual variables remain
unallocated and dual-objective/gap fields are cleared to zero for this primal
solver. Exact zero coefficients are retained. converged_ follows the reference
iteration-cap status; stopping uses the reference relative subgradient-sum
criterion, rather than the diagnostic norm itself.

Crammer-Singer objective/gap/KKT fields and iteration arrays have one entry
for the joint problem. Its opt-in dual_variables_ retains every active class
coordinate, including both binary class coordinates. Alpha rows sum to zero;
the true-class coordinate is bounded above by its weighted C, and other
coordinates by zero. The joint objective uses the uncollapsed class vectors.
Both positive-weight classes are required for an originally binary fit.

The installed sklearn 1.6.1 Crammer-Singer solver uses a fixed internal cap of
100,000, independently of max_iter; the native implementation preserves that
behavior. Native converged_ compares the actual joint count with max_iter.
The reference's multiclass public n_iter_ may include undefined extra counters
because its getter copies several entries from a one-entry allocation. Native
n_iter_ reports the actual defined joint counter; validation compares that
first backend counter and retains public-counter discrepancies as diagnostics.
Zero-norm rows are skipped as in the reference, and a resulting nonzero gap or
KKT residual remains visible even when the iteration stopping rule completes.

LinearSVR accepts `dual='true'`, `'false'`, or `'auto'`. Unsquared
epsilon-insensitive loss requires the dual solver. Squared loss supports both;
auto chooses dual when the original sample count is less than the feature
count, and primal otherwise. Both dense and CSR dual fits use LIBLINEAR's
coordinate updates, shrinking and seeded shuffle. `random_state` defaults to
the native deterministic seed zero and preserves the intrinsic Fortran RNG.
Zero-weight rows are removed before optimization; original-row indexing is
retained in the native `dual_variables_` certificate array.

`dual_variables_`, `dual_objective_`, `duality_gap_` and `kkt_violation_` are
native diagnostics, not sklearn LinearSVR attributes. `objective_` is the
requested primal loss plus the coefficient/synthetic-intercept penalty.
For dual fits, `gradient_norm_` reports maximum coordinate KKT violation;
`converged_` follows LIBLINEAR's iteration-cap warning status for both regression
solvers. Primal `gradient_norm_` reports the final actual gradient norm. TRON
also stops on tiny actual/predicted objective reductions, so completion does
not guarantee the stricter relative-gradient criterion. A primal refit clears
the dual certificate fields. Auto-selected primal fits use the same TRON path.


## Streaming principal components

```fortran
use sklearn, only: dp, incremental_pca
type(incremental_pca) :: model
real(dp), allocatable :: x(:,:), z(:,:), reconstructed(:,:)
! Populate x with finite data; the initial batch needs at least two rows.
model%n_components = 2
call model%partial_fit(x(:10,:))
call model%partial_fit(x(11:,:))
z = model%transform(x)
reconstructed = model%inverse_transform(z)
! Alternatively: model%batch_size=10; call model%fit(x)
```

`fit` resets previous state. `partial_fit` preserves running mean/variance and
updates the retained basis. Set `whiten=.true.` for variance-scaled coordinates.
See COVERAGE.md for initialization, batch boundaries and numerical limits.


## Clustering feature columns

```fortran
use sklearn, only: dp, feature_agglomeration
type(feature_agglomeration) :: model
real(dp), allocatable :: x(:,:), pooled(:,:), reconstructed(:,:)
! Populate x with finite data and at least two feature columns.
model%n_clusters = 2
model%linkage = 'ward'
model%pooling_func = 'mean'
pooled = model%fit_transform(x)
reconstructed = model%inverse_transform(pooled)
```

The labels_ array assigns each input feature to a zero-based cluster. Columns
of pooled follow these cluster IDs. Reconstruction repeats pooled values into
member columns. Median and maximum pooling use 'median' and 'max'. See
COVERAGE.md for tree attributes, ordering and scope.


A custom pooling procedure receives an owned `(samples, group_features)` array,
with member columns in original feature order. It returns an allocated real64
vector with one value per sample. Set `pooling_func='callable'` and associate
`pooling_function`; `feature_pooling` is the public abstract interface.

```fortran
program feature_pooling_example
 use sklearn, only: dp, feature_agglomeration
 implicit none
 type(feature_agglomeration) :: model
 real(dp) :: x(3,4)
 real(dp), allocatable :: pooled(:,:), restored(:)
 x(:,1)=[1._dp,2._dp,3._dp]; x(:,2)=x(:,1)+.1_dp
 x(:,3)=[20._dp,30._dp,40._dp]; x(:,4)=x(:,3)+.2_dp
 model%n_clusters=2
 model%pooling_func='callable'
 model%pooling_function=>group_range
 pooled=model%fit_transform(x)
 restored=model%inverse_transform(pooled(1,:))
 if(any(shape(pooled)/=[3,2]).or.size(restored)/=4)error stop
 print *, 'Feature pooling callback and vector inverse: PASS'
contains
 function group_range(group) result(values)
  real(dp), intent(in) :: group(:,:)
  real(dp), allocatable :: values(:)
  values=maxval(group,dim=2)-minval(group,dim=2)
 end function
end program
```

`fit` never invokes the callback. Each transform invokes it once per cluster,
in ascending native cluster ID order. Native IDs retain first-feature order;
scikit-learn's raw IDs can differ. A callback can retain state, and its computed
NaN or infinity values are allowed. Inputs to fit/transform must remain finite
and nonempty. Successful transforms preserve the caller's IEEE flags and
halting modes.

The procedure pointer is borrowed: its procedure and any host context must
outlive every use of the model or an assigned copy. Assignment copies the
association; refitting retains it. Pooling can be changed after fitting.
The typed result contract does not support arbitrary Python return ranks.

`inverse_transform` accepts a pooled vector or matrix, including nonfinite
values and zero-row matrices. It repeats entries according to `labels_` and
ignores extra pooled columns; too few entries are rejected. No callback is
invoked during reconstruction. Named mean and even-size median pooling retain
scikit-learn's overflow behavior; maximum pooling preserves signed-zero ties.


## Selecting elastic-net regularization

```fortran
use sklearn, only: dp, elastic_net_cv, lasso_cv
type(elastic_net_cv) :: model
type(lasso_cv) :: sparse
real(dp), allocatable :: x(:,:), y(:), predicted(:)
! Populate finite x and y with at least three samples.
model%cv = 3
model%alphas = [1._dp, .1_dp, .01_dp]
model%l1_ratios = [.5_dp, 1._dp]
call model%fit(x,y)
predicted = model%predict(x)
! model%alpha_, model%l1_ratio_ and model%best_mse_ report the selection.
sparse%cv = 3
sparse%n_alphas = 20
call sparse%fit(x,y) ! Automatic grid, L1 ratio fixed to one.
```

The retained mse_path_ has dimensions (alpha,fold,ratio); alphas_ is
(alpha,ratio). Folds are contiguous without shuffling. See COVERAGE.md for
parameter defaults, stopping differences, convergence flags and scope.


## Boosting weighted classification trees

```fortran
use sklearn, only: dp, adaboost_classifier
type(adaboost_classifier) :: model
real(dp), allocatable :: x(:,:), probabilities(:,:), stages(:,:,:)
integer, allocatable :: y(:), predicted(:)
! Populate finite x and integer y.
model%n_estimators = 50
model%max_depth = 2
model%random_state = 42
model%learning_rate = .5_dp
call model%fit(x,y)
predicted = model%predict(x)
probabilities = model%predict_proba(x)
stages = model%staged_predict_proba(x)
```

Optional sample_weight is accepted by fit, score and staged_score. The default
weak learner is a Gini stump; max_depth, min_samples_split, min_samples_leaf,
max_features, min_impurity_decrease, criterion and splitter configure CART.
Both AdaBoost variants also accept `max_leaf_nodes` (zero means None),
`ccp_alpha` and `min_weight_fraction_leaf`. Use `set_min_samples_leaf`,
`set_min_samples_split` and `set_max_features` for typed integer/real controls;
feature budgets also accept `sqrt`, `log2` and `none`. Integer feature budgets
may exceed the input width, matching sklearn. Fractions remain constructor
parameters on every component and resolve again when a component is refitted.
predict_log_proba and staged_score are also available. estimators_ contains
retained fitted trees and estimator_ the unfitted prototype. AdaBoost is a
supported classifier tail in Pipeline and a base for voting, bagging and
stacking. See COVERAGE.md for seeded SAMME conventions and boundary behavior.


## Streaming SGD regression

```fortran
use sklearn, only: dp, sgd_regressor
type(sgd_regressor) :: model
real(dp), allocatable :: x(:,:), y(:), predictions(:)
! Populate finite x and y before fitting.
model%learning_rate = 'constant'
model%eta0 = .01_dp
model%average = 1
call model%partial_fit(x(:10,:),y(:10))
call model%partial_fit(x(11:,:),y(11:))
predictions = model%predict(x)
! Alternatively call model%fit(x,y); warm_start controls reuse between fits.
```

Set tol=-1 to disable fit stopping. Ordered updates are the default; sklearn's
seeded shuffle can be enabled explicitly. See COVERAGE.md for losses, supported
penalties/schedules, averaging, sample weights and differences from sklearn.


## Streaming SGD classification

```fortran
use sklearn, only: dp, sgd_classifier
type(sgd_classifier) :: model
real(dp), allocatable :: x(:,:), probabilities(:,:)
integer, allocatable :: y(:), predictions(:)
! Populate finite x and labels y; declare all possible classes on the first batch.
model%loss = 'log_loss'
model%learning_rate = 'constant'
model%eta0 = .01_dp
model%average = 1
model%fit_intercept = .true. ! Averaged classifier streaming supports intercepts.
call model%partial_fit(x(:10,:),y(:10),classes=[-4,7,21])
call model%partial_fit(x(11:,:),y(11:))
predictions = model%predict(x)
probabilities = model%predict_proba(x)
```

fit infers classes; warm_start controls reuse between fits. First streaming batches may contain only
one of the declared classes. Class weights are optional per-call arguments;
balanced weighting is supported by fit. See COVERAGE.md for defaults, layouts,
probability-supported losses and supported SGD controls.

Both SGD estimators accept `penalty='none'`, `'l1'`, `'l2'` or `'elasticnet'`.
`l1_ratio=.15` controls the elastic-net mix, with endpoints zero and one giving
L2 and L1. L1 uses the source's cumulative truncated-gradient correction; the
intercept is unpenalized. Averaging follows the source's lazy weight-vector
arithmetic, including its ordering relative to L1 truncation.

`learning_rate` accepts `'constant'`, `'invscaling'`, `'optimal'` and `'adaptive'`.
Optimal requires positive `alpha`, ignores `eta0` and accepts `eta0=0`. Adaptive
starts at `eta0`, divides the rate by five after training-loss or validation-score patience is
exhausted, and stops only once a further reduction is no longer allowed
(`eta<=1.e-6`). `partial_fit` runs one epoch and retains the sample clock;
adaptive rate reductions are local to each fitting call. Defaults remain
ordered inverse scaling. With `shuffle=.true.`, scalar nonnegative integer
seeds now reproduce sklearn's NumPy seed draws, forward xorshift permutations,
and per-class OVR streams, without changing the global Fortran RNG.

Both estimators expose `warm_start=.false.`. Each `fit` restarts the sample
clock at one, whereas `partial_fit` advances the existing clock. Optional
`coef_init` and `intercept_init` seed a cold fit. Regression uses a coefficient
vector and scalar intercept; classification accepts a class-by-feature matrix
and intercept vector. Binary classifiers also accept flattened coefficient
vectors, arbitrary two-dimensional coefficient shapes with the correct total
size (flattened in C order), and scalar intercepts. Multiclass initializers
must match `(n_classes,n_features)` and `(n_classes)`.

Warm classifier fits reuse the published coefficients and intercepts unless
explicit initializers override them; averaged classifier fits restart their
averaging buffers. As in sklearn 1.6.1, warm regressor fits ignore newly supplied
initializers once fitted and retain their standard/average buffers. The sample
clock and per-call optimizer state restart. Averaging controls may change while initialized buffers are retained; see
the lifecycle section below. Inputs and initializer arrays are preserved.

Classifier losses now include `squared_error`, `huber`, `epsilon_insensitive`
and `squared_epsilon_insensitive` in addition to hinge, squared hinge,
perceptron, log loss and modified Huber. `epsilon=.1` controls Huber and
epsilon-insensitive losses. `predict_log_proba` is available for log loss and
modified Huber; zero probabilities return IEEE negative infinity without
triggering floating-point traps.

Wrappers that train fresh estimator clones discard fitted SGD state and retain
all constructor controls, including epsilon/l1_ratio/warm_start. This includes
CV/search clones of nested pipeline steps. Direct pipeline fits retain warm
SGD tails, while existing prefit wrapper modes retain fitted bases. Search
accepts epsilon, l1_ratio, warm_start, average, random_state and n_iter_no_change
for SGD, including nested pipeline parameter names.


## Averaged SGD classifier intercepts

`sgd_classifier.partial_fit` supports `average>0` with fit_intercept=true on
dense or CSR batches. Batch formats may switch; full fits and partial fits may
alternate, including warm full fits with explicit intercept initializers.
The integer average setting may change between calls; resuming averaging needs
initialized compatible buffers, as described below.

The implementation retains sklearn 1.6.1's intercept-buffer behavior. Binary
averaged publication leaves the prior standard scalar intercept in place for
later epochs/calls, while standard coefficients continue training. Multiclass
fits write returned standard intercepts through the previously published
intercept array, overwriting its averaged buffer after averaged publication.
Public intercepts therefore need not be the arithmetic average of independently
continued biases. Full fits reset publication state; warm fits restart averaging
from published parameters. These are Source-version behaviors, rather than a
new averaging convention. Arbitrary NumPy buffer/view mutation semantics remain
outside the owned native array interface. Fresh clones discard this fit state.

## SGD validation-based early stopping

For either SGD estimator, set `early_stopping=.true.` and choose
`validation_fraction` (default `.1`, strictly between zero and one).
`fit` holds out a deterministic seeded ShuffleSplit for regression or
StratifiedShuffleSplit for classification. Multiclass OVR heads share one split
made from the original multiclass labels. Held-out rows never enter updates. Training-loss evaluation is skipped while
validation stopping is enabled, including when tol=-1. Dense and CSR fitting
use the same split contract.

Patience uses weighted validation R2 for regression and weighted binary-head
accuracy for classification. Validation uses original sample weights, excluding
class-weight multipliers. `n_iter_no_change` and `tol` control improvement;
`learning_rate='adaptive'` divides the rate by five before stopping at its
existing rate floor. `tol=-1` disables stopping while retaining the held-out
split. `partial_fit` rejects early stopping. A validation set with no positive
sample weight, empty training split or invalid stratification raises a diagnostic.

The final coefficients come from the last epoch, with the existing averaging
rules. As in sklearn 1.6.1, validation observes the backing standard coefficient
buffer without its lazy L2 scale, and log-loss callbacks compare 0/1 targets
with -1/1 predictions. These source quirks can affect stopping. A single-row
regression validation set has NaN R2 and does not consume patience. Public `t_`
uses epochs times the original sample count; update/averaging clocks skip
validation rows. Native diagnostic `validation_mask_(:)` records held-out rows. Native `loss_`
is zero in this mode because training-loss evaluation is omitted.
Refits rebuild the split, and parameter clones discard it. Both controls are
accepted in parameter searches, including nested pipeline parameter names.

## SGD averaging controls and retained buffers

Both SGD types accept changes to the positive `average` threshold and off/on
transitions (`average=0` disables it) between partial fits. Warm regressor fits
also accept these changes. Standard and averaged buffers follow sklearn 1.6.1:
disabling averaging trains the currently published coefficient buffer, which
may be standard, averaged, or a detached owned replacement. Re-enabling uses the
stored standard/average buffers. Intercepts retain the separate regression,
binary and multiclass publication rules above; off/on transitions do not imply
a reset or an ordinary mean over all intervening updates.

Once initialized, private averaging buffers survive an unaveraged full refit,
including a cold fit. Such a fit can train newly allocated public parameters
while older private buffers remain available for later averaging. Compatible
feature and classifier-head layouts are required when those buffers are resumed.
Averaged cold regressor fits and averaged classifier full fits initialize fresh
buffers; warm classifier fits initialize from published parameters when no
explicit initializer overrides them. A classifier full fit can therefore enable
averaging after an initially unaveraged fit. Regressor warm fits and either
partial_fit reject enabling averaging if it was never initialized. First calls
made with averaging enabled initialize normally. Parameter-only clones discard
all fitted buffer history, as in sklearn.base.clone.

Native owned public-array replacements are tracked separately from retained
buffers. Arbitrary NumPy in-place/view alias mutations remain outside this API.

## Signed SGD and Perceptron fitting weights

Direct `sgd_regressor`, `sgd_classifier` and `perceptron` dense/CSR fit and
partial_fit interfaces accept finite signed sample_weight. Classifiers also
accept finite zero or negative per-call class_weight values in sorted class
order. Their product multiplies the gradient update, so negative products reverse
updates and zero products suppress them. Penalty decay and training-loss patience
still run on those rows, matching Source. Zero-total or all-zero training weights
are allowed when no validation score is requested.

Validation splitting uses original sample weights before class-weight products.
The held-out set must contain at least one positive sample weight, as in Source.
Its total weight may be negative; accuracy/R2 retain signed weighting. A
zero-total validation set raises a diagnostic when its score requires division,
matching Source. One-row R2 still returns NaN before weight reduction. Classifier
validation uses the translated accuracy metric's weighted reduction, including
Source's log-loss callback label convention. All weights must remain finite.
Outer wrappers retain their own input/weight contracts. SGDOneClassSVM signed
sample weights are supported separately, as documented below.

## CSR SGD input and queries

`sgd_regressor` and `sgd_classifier` accept `csr_matrix` in `fit`, `partial_fit`,
`predict` and `score`. Classifiers also accept CSR in `decision_function`,
`predict_proba` and `predict_log_proba`. The dense and CSR overloads share fitted
state, initializers and warm-start controls; batches and queries can change
format while preserving feature width. Averaging controls follow the buffer
lifecycle below.

Training visits stored entries in their original order. Unsorted columns,
duplicate entries, explicit zeros and empty rows are retained. Sparse L1
truncation visits only stored features, so dropping explicit zero entries can
change an L1/elastic-net trajectory. Sparse intercept updates use sklearn's
0.01 multiplier, while dense updates use 1.0. Consequently a CSR fit need not
equal a dense fit of the same numerical matrix. Both follow their respective
source paths. All nine classifier losses, four penalties and four schedules
work with CSR, including averaging, sample weights and class weights.

The estimators never form a dense samples-by-features matrix. Storage is
proportional to the CSR entries and dense coefficient/averaging work vectors;
queries use sparse matrix multiplication. Coefficients and public outputs remain
dense. CSR arrays and initializer arrays are preserved. Validation checks the
CSR structure, nonempty shape and finite stored data. Sparse outer pipelines,
CV and composition interfaces remain limited by their existing dense input
contracts; direct sparse SGD can consume CSR text-vectorizer output.

## Group-aware and predefined validation

```fortran
use sklearn, only: group_kfold,leave_one_out,leave_one_group_out,predefined_split,index_split
type(group_kfold) :: grouped
type(leave_one_out) :: loo
type(leave_one_group_out) :: logo
type(predefined_split) :: explicit
type(index_split), allocatable :: folds(:)
grouped%n_splits=3
folds=grouped%split([10,10,20,20,30,30])
folds=loo%split(6)
folds=logo%split([10,10,20,20,30,30])
folds=explicit%split([-1,0,0,4,4,-1])
```

Indices start at 1. Pass fold train/test rows to the estimator manually.
Predefined -1 rows always stay in training. The splitters store all folds in
memory; group-count ties use descending group labels (see COVERAGE.md).


## Sequential feature selection for regression

```fortran
use sklearn, only: dp,ridge,sequential_feature_selector
type(ridge) :: estimator
type(sequential_feature_selector) :: selector
real(dp), allocatable :: selected(:,:)
estimator%alpha=1._dp
selector%n_features_to_select=2
selector%direction='backward'
selector%cv=4
selected=selector%fit_transform(x,y,estimator)
call estimator%fit(selected,y)
```

`y` is a real regression target. The selector scores independent estimator
copies with unshuffled K-fold R2; fit the final estimator separately.
Use `n_features_to_select=0` for auto and `use_tol=.true.` to enable an auto
stopping tolerance. `get_support()` returns a logical mask in original column
order; `inverse_transform` restores omitted columns as zeros. See COVERAGE.md
for the supported estimator family, odd-feature auto behavior and R2 fold sizes.


## Recursive elimination and cross-validated feature counts

```fortran
use sklearn, only: dp,rfe,rfecv,ridge,logistic_regression
type(rfe) :: selector
type(rfecv) :: search
type(ridge) :: regressor
type(logistic_regression) :: classifier
real(dp), allocatable :: reduced(:,:),predictions(:),probabilities(:,:)
integer, allocatable :: labels(:)
selector%n_features_to_select=2
selector%step=.25_dp
call selector%fit(x,y,regressor) ! real y
predictions=selector%predict(query)
search%cv=4
search%min_features_to_select=1
reduced=search%fit_transform(x,integer_targets,classifier)
labels=search%predict_classes(query)
probabilities=search%predict_proba(query)
! search%cv_results_%split_test_score(feature_count_index,fold_index)
```

Both selectors retain a fitted estimator on selected columns. Use real targets
with linear-regression-family estimators and integer targets with logistic
regression. Callers' estimators remain unchanged. Query arrays contain the
original columns; prediction methods select the fitted mask internally.
See COVERAGE.md for counts, step fractions, ranking, CV folds and supported scope.


## Least-angle regression and Lasso coefficient paths

```fortran
use sklearn, only: dp,lars,lasso_lars,lars_path,lars_path_result
type(lars) :: least_angle
type(lasso_lars) :: sparse
type(lars_path_result) :: path
real(dp), allocatable :: predictions(:)
least_angle%n_nonzero_coefs=3
call least_angle%fit(x,y)
sparse%alpha=.05_dp
sparse%positive=.true.
call sparse%fit(x,y)
predictions=sparse%predict(query)
path=lars_path(x,y,method='lasso',alpha_min=.01_dp)
! path%coefficients(feature,knot); path%active uses 1-based feature indices.
```

Estimator fits center inputs for intercepts by default; lars_path uses its
inputs directly. Paths include the initial zero coefficients and all generated
knots through the final endpoint. Set fit_path=false to retain only endpoint
model attributes. See COVERAGE.md for limits and degenerate-column behavior.


## Selecting a least-angle model by CV or information criterion

```fortran
use sklearn, only: dp,lasso_lars_cv,lasso_lars_ic
type(lasso_lars_cv) :: cv_model
type(lasso_lars_ic) :: bic_model
cv_model%cv=4
cv_model%max_n_alphas=100
call cv_model%fit(x,y)
! cv_model%mse_path_(alpha_index,fold), cv_model%cv_alphas_, cv_model%alpha_
bic_model%criterion='bic'
call bic_model%fit(x,y)
! bic_model%criterion_, bic_model%noise_variance_, bic_model%alpha_
```

`lars_cv` provides the LAR alternative to LassoLarsCV. Set positive=true on
LassoLarsCV/IC for nonnegative coefficients. IC noise_variance=-1 estimates
variance from full-feature least squares; provide a positive estimate when
n <= p + intercept. Prediction uses the final selected model. See COVERAGE.md
for grid interpolation, path storage and inherited fields that are ignored.


## Sparse components and dictionary codes

```fortran
use sklearn, only: dp,sparse_pca,dictionary_learning,sparse_coder,sparse_encode
type(sparse_pca) :: projection
type(dictionary_learning) :: learner
type(sparse_coder) :: coder
real(dp), allocatable :: latent(:,:),restored(:,:),codes(:,:)
projection%n_components=3
projection%alpha=.2_dp
latent=projection%fit_transform(x)
restored=projection%inverse_transform(latent)
learner%n_components=6
learner%fit_algorithm='cd'
learner%transform_algorithm='lasso_cd'
codes=learner%fit_transform(x)
coder%dictionary=learner%components_
coder%transform_algorithm='threshold'
coder%transform_alpha=.2_dp
codes=coder%transform(query)
codes=sparse_encode(query,learner%components_,algorithm='omp',n_nonzero_coefs=2)
```

SparsePCA returns ridge projection scores and reconstructs with its mean.
DictionaryLearning fit_transform returns learned sparse codes; its transform
performs fresh coding with the chosen transform algorithm. SparseCoder needs
only a supplied dictionary. See COVERAGE.md for complete initialization pairs,
positive constraints, split-sign output, automatic parameter sentinels and scope.


## AdaBoost regression

`adaboost_regressor` is available from `sklearn` and `sklearn_ensemble`.

```fortran
type(adaboost_regressor) :: model
model%n_estimators=50
model%random_state=42
model%loss='square' ! linear (default), square, exponential
model%max_depth=3
call model%fit(x,y,sample_weight=weights)
prediction=model%predict(query)
stages=model%staged_predict(query) ! (n_query,n_estimators_)
scores=model%staged_score(x,y)
```

`score` and `staged_score` accept optional `sample_weight` and return R2.
Optional fit weights must be finite,
nonnegative and have a positive finite sum. Controls include learning_rate,
min_samples_split, min_samples_leaf, max_features (zero means all), and
min_impurity_decrease, plus the typed/pruning controls described for AdaBoost
classification. Regression tree `criterion` accepts `squared_error` (default),
`friedman_mse`, `absolute_error` and `poisson`; `splitter` accepts `best` and
`random`. The Poisson criterion requires suitable nonnegative targets on each
bootstrapped fit. Fitted attributes are n_features_in_, n_estimators_,
estimators_, estimator_weights_, estimator_errors_, and feature_importances_.
The weights/errors retain requested n_estimators slots, with unused slots 0/1;
estimators_ contains only retained trees. Each tree supports predict, apply,
get_depth and get_n_leaves. See COVERAGE.md for the supported base learner.

Both variants support parameter search with the corresponding tree names,
such as `estimator__ccp_alpha`, `estimator__max_features` and
`estimator__min_samples_leaf`. Native flat aliases remain available.
`estimator__random_state` sets `tree_random_state` on the unfitted prototype;
boosting overrides each fitted component seed, as in sklearn. Native registry
integration uses the explicit DecisionTree base convention, including nested
tree/ensemble seed ordering. AdaBoost.R2 also works in pipelines, voting,
bagging, stacking and SelectFromModel. Arbitrary base estimator objects remain
outside this interface; the controls represent explicit native CART bases.


## QuantileRegressor

Available as quantile_regressor from sklearn, sklearn_linear_model and
sklearn_quantile.

```fortran
type(quantile_regressor) :: model
model%quantile=.9_dp
model%alpha=.02_dp
model%fit_intercept=.true.
call model%fit(x,y,sample_weight=weights) ! weights optional
prediction=model%predict(query)
r2=model%score(x,y)
```

Fitted attributes: coef_, intercept_, n_features_in_, n_iter_ and converged_.
Native LP controls are tol and max_iter; native diagnostics are objective_,
dual_coef_, dual_gap_ and optimality_. dual_coef_ has one entry per training
row, with zero entries for zero-weight rows. For normalized weights w, an
optimal dual has (quantile-1)*w <= dual_coef_ <= quantile*w,
abs(matmul(transpose(x),dual_coef_)) <= alpha and, with an intercept,
sum(dual_coef_)=0. Its objective dot_product(y,dual_coef_) agrees with the
primal objective. See COVERAGE.md for numerical tolerance, scaling, nonunique
solutions, solver differences and convergence behavior. Dense and CSR designs
support vector or one-column targets and optional scalar/vector fitting weights.
Prediction accepts dense or CSR queries; score accepts vector/column targets
and optional vector sample weights. CSR rows may be unsorted and contain
explicit zeros or duplicate entries; fitting accumulates them directly into
the required dense tableau. No separate dense design is created. All-zero
weights return a zero model, zero diagnostics and zero pivots, as in Source.
The inherited native solver still uses dense tableau storage, so CSR fitting
has the same O(n*(p+n)) memory limitation as dense fitting.


## SVC

`svc` accepts dense finite real64 arrays or csr_matrix features and integer labels. `fit(x,y, &
sample_weight=...,class_weight=...)` supports nonnegative vector sample weights
and positive class weights in sorted-label order. Alternatively set
`class_weight_balanced=.true.`; this uses original unweighted class frequencies.
Weights multiply each row's C capacity. Every original class must retain
positive capacity. `score` also accepts optional sample_weight.

`decision_function_shape='ovr'` is now the default. OVR returns class votes
plus bounded confidence sums; `'ovo'` returns one margin per class pair,
positive for its first class. Binary output remains (n_samples,1), positive
for the larger label. Ordinary prediction uses pair votes, with zero margins
choosing the second class; `break_ties=.true.` instead uses OVR scores for
multiclass predictions. Combining break_ties with OVO raises on predict.
Search supports decision_function_shape, break_ties and gamma_rule. Native
weighted ensemble and multiclass dispatch forward sample weights to SVC.

Fitted fields include classes_, support_, support_vectors_, n_support_,
dual_coef_, intercept_, class_weight_, n_features_in_ and fit_status_. Linear
fits also expose coef_; nonlinear refits clear it. Native support indices are
1-based. With zero sample weights, support_ indexes the positive-weight
compressed problem, matching the tested LIBSVM classifier convention;
`support_original_` is an explicitly native mapping to original input rows.

C, tol, max_iter, kernel, gamma, coef0 and degree control fitting. Existing
native defaults tol=1e-4 and max_iter=10000 remain. gamma=-1 selects
`gamma_rule='scale'` (default) or `'auto'`; explicit nonnegative gamma overrides
the rule. Linear, RBF, polynomial and sigmoid kernels are supported. The
translated second-order LIBSVM coordinate solver uses float-rounded Q entries
and double diagonal/query kernels, with full working matrices.
`shrinking=.true.` defaults to LIBSVM active-set shrinking with gradient
reconstruction; set it false to retain the full active set. Search parameter
assignment also accepts shrinking.
Native n_iter_per_pair_ counts pair updates; legacy scalar n_iter_ is their
maximum. Floating-point kernel differences can still change iteration counts.
converged_/fit_status_ report iteration-cap completion, while kkt_violation_
replays the final double-kernel margin residual for each pair. Float cache
rounding and capped fits can leave a larger exact-kernel residual.

CSR fit, decision_function, predict and score use owned sorted sparse nodes,
preserving raw duplicates and explicit zeros in fitted support storage.
CSR fits populate x_fit_csr_ and support_vectors_csr_, leaving their dense
counterparts unallocated. Linear CSR fits populate `coef_csr_` (canonical CSR)
and leave coef_ unallocated; dual_coef_ remains a dense typed array. Sparse
linear coefficients are accumulated from stored contributions without a
feature-width workspace or a dense pair-by-feature matrix. These field names
and representation choices are native adapters for sklearn's sparse attributes.

Dense queries after a CSR fit are converted to sparse nodes, as in sklearn.
CSR queries after a dense fit are rejected, matching the reference. Refitting
switches representation and clears stale storage. Inputs remain unchanged;
sorting acts on an owned copy. Training still builds a dense sample Gram and
pair Q matrices, but never a dense feature design. The shared LIBSVM CSR
helpers also serve SVR, NuSVR and OneClassSVM.

Probability calibration, Python warning objects,
nonpositive class weights, classes with no positive capacity and an unbounded
iteration cap remain outside this subset. No full LIBSVM trajectory or
universal optimality claim is made for indefinite sigmoid kernels.

### Precomputed SVC kernels

Set `kernel='precomputed'`. Fit accepts a finite dense square training matrix;
queries need one column per original training row. `n_features_in_` records
that training count, gamma_ is zero, and support_vectors_ has shape (0,0).
Neither x_fit_ nor a feature coefficient field is retained. Refits switch
cleanly between feature and supplied-kernel storage. Sparse precomputed fit
and query matrices are rejected. Ordinary estimator CV/multiclass/bagging
wrappers still lack a pairwise row-and-column slicing protocol for this mode.

The installed reference accepts supplied matrices without symmetry or PSD
validation. This implementation preserves that acceptance and row-oriented
kernel-cache access. Symmetric indefinite kernels and capped fits therefore
remain possible, with no global-optimality guarantee. Capped asymmetric
problems can follow different numerical trajectories; validation retains
those differences separately from the supported symmetric-kernel comparisons.

With zero sample weights, the reference precomputed predictor indexes query
columns through compressed support_ IDs. This can differ from an otherwise
equivalent ordinary-kernel fit. Native prediction preserves that reference
behavior; support_original_ explicitly records the original row IDs. Supply
query columns in the full original training width, as required by the API.
The native KKT field replays original-row training margins, independently of
this compressed query-column convention; it is a diagnostic for asymmetric
or capped supplied matrices rather than an optimality guarantee.

## NuSVC

Import nu_svc from sklearn, sklearn_svm or sklearn_nu_classification.

```fortran
type(nu_svc) :: model
model%nu=.35_dp
model%kernel='rbf'
model%gamma_rule='scale' ! gamma=-1 selects this rule; numeric gamma overrides it
call model%fit(x,labels,sample_weight=weights) ! weights optional
prediction=model%predict(query)
scores=model%decision_function(query)
accuracy=model%score(x,labels,sample_weight=weights) ! weights optional
model%shrinking=.true. ! default; false retains the full working set
model%decision_function_shape='ovo' ! default ovr; break_ties requires ovr
```

Core fitted attributes are classes_, support_, n_support_, support_vectors_,
dual_coef_, intercept_, n_features_in_ and linear-only coef_. Binary scores
are (n_query,1), multiclass OVR scores are (n_query,n_classes), and OVO scores
are (n_query,n_classes*(n_classes-1)/2). Native n_iter_ and kkt_violation_
are vectors over class pairs. The translated LIBSVM float-cache solver uses
second-order selection and optional active-set shrinking. converged_/fit_status_
report its stopping/cap status; kkt_violation_ independently replays the final
unscaled residual with the original double kernel and can exceed tol.
pair_alpha_ and pair_scales_ expose native unscaled dual diagnostics.
fit, decision_function, predict and score accept dense real64 arrays or
csr_matrix. CSR fits own sorted raw nodes in x_fit_csr_ and
support_vectors_csr_; dense support_vectors_ remains unallocated. Linear CSR
fits populate canonical coef_csr_ and leave dense coef_ unallocated. dual_coef_
remains a dense typed array. These separate storage fields are native adapters
for sklearn's representation-dependent attributes. CSR queries require a CSR
fit; dense queries can follow either fit representation. Raw duplicate nodes
and explicit zeros follow LIBSVM sparse kernel evaluation; linear coefficient
storage follows canonical sparse matrix multiplication. CSR fitting does not
allocate a dense feature matrix or feature-width coefficient accumulator.

Nu feasibility uses per-class sample-weight totals. Precomputed training
matrices must be finite and square; symmetric, indefinite and asymmetric
matrices are accepted, following LIBSVM row-cache behavior. The fitted model
does not retain a training-Gram copy. Precomputed queries have
one column per original training row, including zero-weight rows. Support
indices refer to original training rows and start at one. See COVERAGE.md for
fully bound normalizations, solver differences, explicit degenerate errors,
parameter scope and the standard multiclass coefficient layout.


## SGDOneClassSVM

Import sgd_one_class_svm from sklearn, sklearn_linear_model or
sklearn_sgd_one_class.

```fortran
type(sgd_one_class_svm) :: model
model%nu=.1_dp
model%average=1
model%random_state=42
call model%fit(x,sample_weight=weights) ! optional weights
call model%partial_fit(next_batch)     ! one epoch; preserves t_ and averages
scores=model%decision_function(query)
raw_scores=model%score_samples(query)
labels=model%predict(query)            ! +1 inliers, -1 outliers
```

All six methods accept dense real64 arrays or csr_matrix. Query representation
may differ from fit representation, and successive partial_fit calls may mix
dense and CSR batches. CSR fitting uses stored entries directly, preserving
unsorted indices, duplicates and explicit zeros without modifying the input.
The reference sparse intercept update has decay .01 (dense decay is 1), so
the same numerical training matrix can give different fitted parameters for
the two representations. Coefficient vectors and averaging buffers remain
dense; no dense training design is constructed or retained.

All fit/partial_fit/fit_predict paths accept finite signed sample weights,
including all-negative and zero-total vectors. Weights scale the hinge update;
they are not normalized by their sum. Zero-weight rows still apply decay and
the offset term, advance the clock and participate in averaging. NaN/infinite
weights and wrong-length vectors reject.

Optional fit arguments coef_init(:) and scalar offset_init initialize the
parameters. warm_start reuses the public fitted parameters on a subsequent
fit, while resetting its sample clock. Positive-averaging full fits allocate
fresh standard/average buffers; unaveraged full fits retain older private
averaging history. fit_predict
returns integer training labels. Coefficients are a feature vector; offset_
is scalar. n_iter_ counts the most recent call's epochs; t_ counts updates
plus one. Native converged_ and loss_ report stopping and last-epoch hinge
loss. average=0 disables averaging, average=1 enables it immediately, and a
larger integer starts it at that update index. eta0 must be positive for
constant, invscaling and adaptive schedules; optimal permits zero. power_t
may be negative. tol=-1 disables stopping. See COVERAGE.md for exact zero-weight,
shuffle/averaging and warm/partial-fit contracts and unsupported options.

Positive averaging thresholds may change between calls, and averaging may be
disabled and re-enabled. Unaveraged calls train the published coefficient vector
and independent public offset. Previously initialized standard/average biases
remain unchanged while averaging is off; the coefficient buffer last published
receives coefficient updates. A detached owned public replacement leaves the
older private coefficient buffers intact. A subsequent positive-averaging
partial call resumes those private buffers and uses the current sample clock.
Compatible unaveraged cold/warm full refits preserve this history, including
cold fits that replace the published parameters. Resuming requires compatible
feature widths. A positive-averaging full fit initializes fresh buffers, even
when the previous fit had averaging disabled. A positive partial call requires
previously initialized standard buffers, matching Source's missing-buffer error.
These semantics model estimator-managed publication and owned replacements;
arbitrary NumPy views or in-place alias mutation are outside the native API.
Native value fields cannot infer Python object identity for equal-valued
replacements.


## IsolationForest

Import isolation_forest from sklearn, sklearn_ensemble or
sklearn_isolation_forest.

```fortran
type(isolation_forest) :: model
model%random_state=42
model%max_samples=128       ! 0 selects auto; oversized counts are clipped
model%contamination=.1_dp   ! -1 selects auto
call model%fit(x,sample_weight=weights) ! weights optional
scores=model%score_samples(query)
decisions=model%decision_function(query)
labels=model%predict(query) ! +1 inliers, -1 outliers
model%warm_start=.true.
model%n_estimators=150
call model%fit(x)
```

fit_predict returns training labels after fit. To use max_samples_fraction,
leave integer max_samples at zero; to use max_features_fraction, leave integer
max_features at zero. Fraction zero disables that option. Fitted counts and
offset_, estimators_, estimators_features_ and estimators_samples_ are exposed.
Per-tree index metadata uses %values, for example
model%estimators_samples_(1)%values. Indices start at one; row metadata preserves
bootstrap duplicates and all actual warm-start generations. Tree feature
indices are local to estimators_features_(i)%values. See COVERAGE.md for exact
sampling, float32 rounding, weighted counts, empty roots, warm starts and scope.


IsolationForest accepts dense NaN/infinite features and finite values that
become infinity during float32 conversion, following the reference unchecked
bagging/tree path. Conversion and internal tree fitting run with quiet IEEE
handling. Fitting weights may be signed but must be finite; effective bootstrap
weights must also be finite. Empty weighted roots retain the documented native
zero-value/zero-impurity convention.

Its component fits use an internal typed `fit_isolation_tree` adapter to the
shared CART backend, with `check_input=False` semantics and no missing-feature
mask. Missing values therefore retain this reference path's majority-child
routing and unordered threshold behavior, rather than the public tree/forest
mask search. Query scoring applies the same unchecked feature geometry.
The pinned zero feature threshold also applies to tiny feature spreads.

Warm scoring follows the current max_features setting when deciding whether
to select each stored feature subset. Switching from earlier subset trees to
full-width scoring can raise the reference component-width error, including
no-growth warm calls. Other supported subset transitions and retained component
seeds/samples follow the reference. Sparse input and joblib parallel controls
remain outside this native interface. See example/isolation_missing.f90.


## MinCovDet and EllipticEnvelope

Import min_cov_det, elliptic_envelope and fast_mcd from sklearn,
sklearn_covariance or sklearn_robust_covariance.

```fortran
type(min_cov_det) :: robust
type(elliptic_envelope) :: detector
robust%random_state=42
robust%support_fraction=.7_dp ! 0 selects the automatic support size
robust%store_precision=.false.
call robust%fit(x)
precision=robust%get_precision()
distances=robust%mahalanobis(query)
likelihood=robust%score(query)
detector%contamination=.1_dp
call detector%fit(x)
labels=detector%predict(query)
accuracy=detector%score(query,true_labels,sample_weight=weights) ! optional weights
call fast_mcd(x,raw_location,raw_covariance,raw_support,raw_dist,random_state=42)
```

fast_mcd outputs are allocatable arrays, with logical raw_support. Both types
expose raw_location_, raw_covariance_, raw_support_, location_, covariance_,
support_ and dist_, plus optional cached precision_. Native diagnostics include
rank_, n_features_in_, correction_ and reweight_threshold_. With
assume_centered=true both locations are zero. error_norm supports norm
frobenius/spectral and optional scaling/squared flags. EllipticEnvelope adds
scalar offset_, score_samples, decision_function and fit_predict; its score
returns accuracy, while MinCovDet.score returns log likelihood. See COVERAGE.md
for full FastMCD stages, raw tie conventions, singular precision, numerical
guards and supported parameter/method scope.


## BisectingKMeans

Import bisecting_kmeans from sklearn, sklearn_cluster or
sklearn_bisecting_kmeans.

```fortran
type(bisecting_kmeans) :: model
model%n_clusters=6
model%init='k-means++'
model%algorithm='elkan'
model%bisecting_strategy='largest_cluster'
model%n_init=3
model%random_state=42
call model%fit(x,sample_weight=weights) ! weights optional
labels=model%predict(query)
distances=model%transform(query)
negative_inertia=model%score(query,sample_weight=query_weights)
```

fit_predict and fit_transform fit before returning hierarchical training labels
or final-center distances. Fitted cluster_centers_, labels_, inertia_ and
n_features_in_ match the sklearn counterpart. Native tree arrays describe
split centers, children, leaf labels, row counts and selection scores;
children_ links start at one and labels start at zero. Native per-split
iterations/inertias/convergence and aggregate converged_ are available.
All six methods accept dense or CSR features, and query storage can differ
from training storage. CSR training and recursive row subsets remain sparse;
centers are dense. Lloyd and Elkan splits use the shared KMeans kernels with
BisectingKMeans's absolute tolerance. Weights must be finite and nonnegative.
Training inertia uses hierarchical labels; score uses global nearest centers.

The pinned sklearn 1.6.1 dense-to-CSR refit behavior is preserved: a previous
dense training mean remains in hierarchical prediction after a CSR refit.
Consequently predict can differ from labels_. A changed feature width gives a
controlled stale-mean diagnostic when predicting through a split tree. Use a
fresh instance to avoid carrying this reference state across storage changes.
Native split iteration and convergence fields are additional diagnostics.
See COVERAGE.md for seeded weighted initialization, shared Elkan bounds,
empty leaves, one-cluster root behavior, tolerance and the distinction between
hierarchical predict and global nearest-center score.


## MiniBatchKMeans

Import mini_batch_kmeans from sklearn, sklearn_cluster or
sklearn_minibatch_kmeans.

```fortran
type(mini_batch_kmeans) :: model
model%n_clusters=4
model%batch_size=64
model%random_state=42
call model%partial_fit(first_batch,sample_weight=first_weights)
call model%partial_fit(next_batch,sample_weight=next_weights)
labels=model%predict(query)
distances=model%transform(query)
negative_inertia=model%score(query,sample_weight=query_weights)
```

fit runs sampled mini-batch optimization on a complete training matrix;
partial_fit applies one update to the entire supplied batch. The first supplied
batch needs at least n_clusters rows; later batches can be smaller. fit_predict
and fit_transform fit before returning labels or final-center distances.
Labels are zero-based. cluster_centers_, labels_, inertia_, n_features_in_,
n_steps_ and (after fit) n_iter_ have sklearn counterpart semantics. Native
counts_ exposes accumulated weights; n_steps_ is a 64-bit integer. converged_ reports early stopping in fit;
has_inertia_ indicates whether inertia_ is meaningful.

Native sentinels are n_init=0 for 'auto' (one k-means++ or three random starts),
init_size=0 for automatic sizing and max_no_improvement=-1 for None. Allocate
initial_centers(n_clusters,n_features) for explicit initialization; deallocate
it to resume the string init method. Supplied centers force one initialization.
With compute_labels=false, labels are omitted and fit reports smoothed inertia
when at least two optimization steps ran. A single-step fit has has_inertia_
false; a fresh partial_fit with labels disabled has no inertia either. See
COVERAGE.md for restart selection, reassignment, stopping, RNG and scope limits.

Fitting, partial updates, predict, transform, score, fit_predict and fit_transform
also accept `csr_matrix`. Dense and CSR batches may be mixed in a streaming
model, and either query storage is supported after either fitting route. CSR
training matrices and sampled batches remain sparse; only the cluster centers
and selected initialization/reassignment rows are dense. Caller CSR arrays are
unchanged. CSR scoring and explicit-center updates accept finite signed weights
where supported by the reference; automatic initialization still requires valid
sampling probabilities. Native dense weighting retains its documented subset.

Sparse updates accumulate each stored entry separately. Duplicate entries sum
when an initialization center is densified; random sparse reassignment follows
sklearn's assign_rows_csr last-stored-entry behavior. Shared KMeans seeding,
label and distance kernels preserve dense/CSR transition semantics and NumPy
reassignment-cap ordering. See `example/sparse_minibatch_kmeans.f90`.



## Spectral co-clustering and biclustering

Import spectral_coclustering and spectral_biclustering from sklearn,
sklearn_cluster or sklearn_bicluster.

```fortran
type(spectral_coclustering) :: paired
type(spectral_biclustering) :: grid
integer, allocatable :: row_indices(:),column_indices(:)
real(dp), allocatable :: block(:,:)
paired%n_clusters=3
paired%random_state=42
call paired%fit(x)
grid%n_row_clusters=2
grid%n_column_clusters=3
grid%method='log' ! also 'scale' and 'bistochastic' (default)
grid%n_components=6
grid%n_best=3
call grid%fit(x)
call grid%get_indices(0,row_indices,column_indices)
block=grid%get_submatrix(0,x)
```

Both types expose zero-based row_labels_/column_labels_ and logical
rows_/columns_ membership matrices. Paired clustering has K blocks; checkerboard
clustering has K_row*K_column blocks. Leave both grid count overrides zero to
use scalar n_clusters on each side. get_shape(block_id) returns two dimensions;
get_biclusters(rows,columns) copies both indicator matrices. Block IDs start at
zero; extracted row/column indices start at one. Empty blocks are supported.
Submatrix input must have the fitted shape. These estimators provide fit and
membership extraction, with no source predict/transform contract.

The native backend is a full thin dense SVD, with no svd_method/n_svd_vecs tuning.
Both types accept init='k-means++'/'random', positive n_init and scalar
random_state; mini_batch=true uses the native MiniBatchKMeans centroid solver.
See COVERAGE.md for normalization, vector selection, null-space/centroid ties,
cluster-count bounds, diagnostic arrays and supported input/solver scope.


## BayesianGaussianMixture

Import bayesian_gaussian_mixture from sklearn, sklearn_mixture or
sklearn_bayesian_mixture.

```fortran
type(bayesian_gaussian_mixture) :: model
integer, allocatable :: labels(:),sample_labels(:)
real(dp), allocatable :: probabilities(:,:),draws(:,:)
model%n_components=8
model%weight_concentration_prior_type='dirichlet_process'
model%weight_concentration_prior=.1_dp
model%covariance_type='full'
model%max_iter=300
call model%fit(x)
probabilities=model%predict_proba(query)
labels=model%predict(query)
call model%sample(100,draws,sample_labels)
```

fit_predict returns fitted zero-based labels. score_samples returns per-row
variational log scores; score returns their mean. init_params accepts kmeans,
random, random_from_data or k-means++. Both weight prior families and all four
covariance forms are supported. warm_start=true continues a compatible fitted
posterior. max_iter=0 performs initialization only.

Native scalar zero sentinels select default weight concentration 1/K and degrees
of freedom p; mean precision defaults to one. Allocate mean_prior(p) or
covariance_prior(p,p) for explicit priors. Diagonal covariance priors are positive
diagonal matrices, and spherical priors are positive scalar identity matrices.
All fitted covariance/precision arrays have shape (p,p,K), with repeated tied
matrices and expanded diagonal/spherical entries. weight_concentration_ is (K,2)
for Beta parameters or (K,1) for finite-Dirichlet concentrations. Resolved priors
have trailing underscores. lower_bounds_ stores only the selected run's bounds.
See COVERAGE.md for score semantics, warm/refit rules, history, storage cost,
prior validation and native sampling reproducibility versus NumPy.


## HDBSCAN

Import hdbscan from sklearn, sklearn_cluster or sklearn_hdbscan.

```fortran
type(hdbscan) :: model
integer, allocatable :: labels(:),cut_labels(:)
model%min_cluster_size=8
model%min_samples=5
model%cluster_selection_method='eom'
model%store_centers='both'
labels=model%fit_predict(x)
! model%probabilities_ gives membership strengths, not a probability matrix.
! model%centroids_ and model%medoids_ have shape (n_clusters_,n_features_in_).
cut_labels=model%dbscan_clustering(.7_dp,min_cluster_size=5)
```

fit stores labels_ and probabilities_. Labels start at zero; -1 is noise,
-2 marks infinite feature rows and -3 marks missing rows (NaN strength).
min_samples=0 selects min_cluster_size, and max_cluster_size=0 means no cap.
Selection supports eom/leaf, nonnegative cluster_selection_epsilon and
allow_single_cluster. Metrics include euclidean, sqeuclidean, manhattan,
cityblock, chebyshev, minkowski with p>=1, cosine and precomputed. Centers are
optional (none/centroid/medoid/both) and unavailable for precomputed inputs.

`fit` and `fit_predict` accept dense features/distances or a `csr_matrix` with
`metric='precomputed'`. CSR input uses sparse stored-entry core distances and
SciPy-style Kruskal linkage without a dense distance matrix. Dense input uses
the existing brute Prim path. Both scale distances before computing cores;
CSR scaling follows SciPy's reciprocal multiplication. Explicitly stored zeros,
including a supplied diagonal, count toward sparse neighborhoods. Missing
entries are absent edges, and every row needs at least min_samples stored
entries after duplicate coalescing. The graph must be connected and structurally
symmetric, including stored zeros.

`max_distance` is the CSR adapter for source `metric_params['max_distance']`.
A positive value replaces nonfinite mutual-reachability results; otherwise the
original scaled stored values remain, following source. It does not add missing
edges or relax the stored-neighbor requirement. Dense fits ignore this field.
Raw sparse input must be finite. Effective distances after duplicate coalescing
must be nonnegative; incomplete zero-weight MSTs and NaN MSTs are rejected.
CSR inputs are preserved. Sparse feature arrays and stored centers for
precomputed input remain unsupported.

DBSCAN cuts use strict height<cut_distance; their default minimum size is five
independently of fit. Raw children_ uses one-based leaf
IDs and raw_N+i merge IDs, whereas condensed/core/stability diagnostics use the
finite subset mapped by finite_indices_. See COVERAGE.md for storage, tie
behavior, diagnostics, nonfinite handling and source corrections.


## BernoulliRBM

Import bernoulli_rbm from sklearn, sklearn_neural_network or sklearn_rbm.

```fortran
type(bernoulli_rbm) :: model
real(dp), allocatable :: features(:,:),draws(:,:),scores(:)
model%n_components=16
model%batch_size=10
model%n_iter=20
model%learning_rate=.05_dp
model%random_state=42
features=model%fit_transform(x)
call model%partial_fit(next_batch)
features=model%transform(query)
draws=model%gibbs(query)
scores=model%score_samples(query)
```

components_ is (n_components,n_features_in_); intercept_hidden_ and
intercept_visible_ are vectors; h_samples_ is the persistent binary hidden
chain. transform returns probabilities, gibbs returns real64 zeros/ones,
and score_samples returns one pseudo-log-likelihood value per row. fit resets
model arrays, and n_iter=0 initializes only. partial_fit performs one update on
the full supplied batch, preserving its chain; it does not use n_iter to repeat
updates. Use fit after changing n_components. A changed batch_size affects
chain size only on initialization/fresh fit.

Integer-seeded fit uses a local RNG; partial_fit and Gibbs share a separate
persistent stream. fit preserves that stream if it already exists. Scoring
restarts its scalar-seeded RNG each call without consuming the sampling stream.
All six methods accept nonempty finite dense arrays or `csr_matrix` inputs
with the fitted feature count. Sparse fits stream row batches, and partial_fit
updates on the entire supplied CSR array. Hidden means and pseudo-likelihood
scores do not form a dense input. Learned weights, persistent negative samples,
and Gibbs visible outputs remain dense; requesting Gibbs on N rows returns an
N-by-features array. Scoring preserves stored order and SciPy's canonical/general
sparse-addition behavior for corrupted samples, including duplicate entries.
Dense and CSR calls share fitted arrays and sampling state. Quiet numerical
kernels retain Source NaN/Inf outcomes and restore caller IEEE flags and trap
modes. See COVERAGE.md for distribution assumptions, RNG contracts, numeric
stress differences and supported scope.


## LatentDirichletAllocation

Import latent_dirichlet_allocation from sklearn, sklearn_decomposition or
sklearn_lda. All six methods accept dense real64 arrays or csr_matrix
document/word counts. CSR inputs are processed by stored row entries without
allocating a dense document/word matrix; topic-word and document-topic factors
remain dense. Dense and CSR calls can share the same fitted model.

```fortran
type(latent_dirichlet_allocation) :: model
real(dp), allocatable :: topics(:,:),gamma(:,:)
real(dp) :: evidence,perplexity
model%n_components=5
model%learning_method='batch' ! or 'online'
model%max_iter=20
model%random_state=42
topics=model%fit_transform(counts)
gamma=model%transform(query,normalize=.false.)
evidence=model%score(query)
perplexity=model%perplexity(query)
model%total_samples=10000
call model%partial_fit(next_documents)
```

components_ contains topic-word Dirichlet pseudocounts in (K,vocabulary_size)
layout; exp_dirichlet_component_ stores exponentiated expected log probabilities.
Transform rows normally sum to one. doc_topic_prior/topic_word_prior=-1 choose
default 1/K; explicit priors must be positive and <=1. Zero iteration budgets
are allowed. partial_fit always uses online minibatches and preserves its RNG,
resolved priors and existing fitted state. Fresh fit resets parameters and RNG.
Inference is deterministic and does not advance the stream.

bound_ is training perplexity from the last fit; it is NaN for partial-only
models and remains stale after incremental updates. score is the evidence bound;
perplexity optionally accepts sub_sampling=.true. n_iter_ follows source's
early-stop counter convention; n_batch_iter_ counts EM updates plus one.
See COVERAGE.md for scaling, zero-word/overflow behavior, numerical scoring
corrections, parameter limits and validation against scikit-learn.


## MiniBatchDictionaryLearning and MiniBatchSparsePCA

Import mini_batch_dictionary_learning and mini_batch_sparse_pca from sklearn,
sklearn_decomposition or sklearn_dictionary.

```fortran
type(mini_batch_dictionary_learning) :: dictionary
type(mini_batch_sparse_pca) :: projection
real(dp), allocatable :: code(:,:),scores(:,:),reconstruction(:,:)
dictionary%n_components=8
dictionary%fit_algorithm='cd'
dictionary%transform_algorithm='lasso_cd'
dictionary%alpha=.1_dp
call dictionary%partial_fit(first_batch)
call dictionary%partial_fit(next_batch)
code=dictionary%transform(query)
projection%n_components=3
projection%max_iter=30
scores=projection%fit_transform(x)
reconstruction=projection%inverse_transform(scores)
```

Dictionary n_components=0 selects the feature count. Allocate dict_init(rows,p)
for a supplied initializer; it is copied, truncated or zero-padded. fit uses
randomized SVD otherwise and resets RNG/statistics. partial_fit performs one
whole-array update and preserves the initialized solver, RNG and statistics,
regardless of batch_size/max_iter. Use fit after changing component count.
transform supports all five existing sparse coding methods and split_sign.
transform_alpha=-1 defaults to alpha; transform_n_nonzero_coefs=0 means auto.

max_no_improvement=-1 disables patience, and zero stops at the first eligible
check. tol=0 disables dictionary-motion stopping. n_steps_ is the update count;
n_iter_ is refreshed by fit. a_/b_ and ewa_cost_/ewa_cost_min_/no_improvement_
expose native diagnostics corresponding to source private state.

MiniBatchSparsePCA centers data and trains on X.T, with method='lars'/'cd'.
Its components_ rows are sparse unit vectors or zeros, mean_ restores feature
means and ridge_alpha controls projection regularization. It supports fit,
fit_transform, transform and inverse_transform. See COVERAGE.md for randomized
initialization, streaming/convergence rules, state lifetimes and supported scope.


## MiniBatchNMF

Import mini_batch_nmf from sklearn, sklearn_decomposition or
sklearn_minibatch_nmf.

```fortran
type(mini_batch_nmf) :: model
real(dp), allocatable :: factors(:,:),reconstruction(:,:)
model%n_components=4
model%init='nndsvdar'
model%beta_loss=1._dp ! KL; use 2 for Frobenius or 0 for Itakura-Saito.
model%batch_size=32
model%max_iter=50
factors=model%fit_transform(x)
reconstruction=model%inverse_transform(factors)
call model%partial_fit(next_batch)
factors=model%transform(query)
```

n_components=0 selects source auto rank; init='auto' selects source default
initialization. All random/NNDSVD/custom initializers and finite numeric beta
losses are supported. Pass W=initial_w,H=initial_h to fit/fit_transform or the
first partial_fit with init='custom'. Custom auto rank is inferred from H.
Inputs and custom arrays are preserved. beta<=0 requires strictly positive X.

alpha_w/alpha_h and l1_ratio control regularization; alpha_h=-1 means same as
alpha_w. fresh_restarts optionally re-solves training coefficients, using
fresh_restarts_max_iter. transform_max_iter=0 caches max_iter as its limit.
max_no_improvement=-1 disables patience; tol=0 disables motion stopping.
partial_fit uses one whole-array update with fresh coefficients and preserves
cached rank, beta, forgetting weight and transform limit. Use fit to reset state.

components_ is (K,p); online numerator/denominator arrays share that layout.
n_steps_ counts updates and n_iter_/reconstruction_err_ describe the last fit;
streaming does not refresh the latter fields. Partial-only error is NaN.
See COVERAGE.md for loss conventions, clipping, cached controls, zero handling
and the difference between training factors and a fresh transform.


## Multi-task cross-validation

Import multi_task_elastic_net_cv and multi_task_lasso_cv from sklearn,
sklearn_linear_model or sklearn_multitask.

```fortran
type(multi_task_elastic_net_cv) :: model
real(dp), allocatable :: prediction(:,:)
model%cv=5
model%n_alphas=30
model%l1_ratios=[.2_dp,.7_dp,1._dp]
model%selection='random'
model%random_state=42
call model%fit(x,y) ! y is (n_samples,n_targets), even for one target.
prediction=model%predict(query)
! alpha_, l1_ratio_, best_mse_ report selection.
```

Allocate alphas(:) for explicit nonnegative candidates; otherwise eps/n_alphas
control a full-data alpha grid. Zero mixing requires explicit alphas. LassoCV
fixes mixing to one. Allocate test_fold(N) for predefined validation folds,
with -1 for training-only rows and all other integer labels identifying folds.
A predefined map can contain one holdout; integer cv otherwise needs 2..N splits.

alphas_ is (n_alpha,n_ratio); mse_path_, fold_n_iter_ and fold_dual_gaps_ are
(n_alpha,n_fold,n_ratio). Singleton axes remain present. coef_/intercept_ use
the base multi-task layouts, and predict/score share its two-dimensional targets
and uniform R2. Final refits are cold regardless of inherited warm_start.

Source NumPy/uint32 seeded coordinate selection is supported by base and CV
models. At alpha=0 the mixing ratio is inactive and last-bit validation ties can
select a different equivalent ratio; effective penalties and fit results agree.
See COVERAGE.md for grid ordering, stopping, folds, diagnostics and current scope.


## Cross-validated orthogonal matching pursuit

Import `orthogonal_matching_pursuit_cv` from `sklearn` or
`sklearn_linear_model` (also available directly in `sklearn_omp_cv`).

```fortran
type(orthogonal_matching_pursuit_cv) :: model
! X(N,P), y(N); at least two features.
model%cv=5
model%max_iter=0  ! automatic min(max(P/10,5),P)
call model%fit(x,y)
prediction=model%predict(query)
print *, model%n_nonzero_coefs_,model%best_mse_
! mse_path_(active_step,fold), truncated to the shortest fold path.
```

`fit_intercept` defaults to true. `max_iter` caps active features; zero uses
the source default, and a positive value cannot exceed P. Selected sparsity is
`n_nonzero_coefs_`; `n_iter_` describes the full-data refit. Further diagnostics
are `n_features_in_`, `n_splits_`, `fold_n_iter_`, `fold_train_sizes_`, and
`fold_test_sizes_`. `score(X,y)` returns R2. Inputs are preserved.

For a predefined split, allocate `test_fold(N)` with integer test-fold labels;
-1 means training-only. For arbitrary partitions, allocate both
`train_mask(N,F)` and `test_mask(N,F)` instead, using one true/false membership
column per fold. For example, a rolling window can train on rows 1:20 and test
on 23:27 by marking precisely those rows, leaving a two-row gap. Each fold
needs nonempty train and test sets. Clear allocated controls before switching
partition modes. Masks use input row order and cannot encode permutations or
duplicate rows. Multi-output targets, weights,
parallel fitting and Python splitter objects are not supported.

Path-tail iteration counts and nonunique coefficient representations may differ
at machine precision; see [coverage](COVERAGE.md#orthogonalmatchingpursuitcv-2026-11-20).
No zero-feature candidate is scored; zero-step fold paths raise an explicit
diagnostic. See `example/omp_sparsity_selection.f90` for a complete program.


## Statistical univariate feature selection

`select_percentile`, `select_fpr`, `select_fdr`, `select_fwe` and
`generic_univariate_select` are exported by `sklearn`, `sklearn_feature_selection`
and `sklearn_univariate_selection`.

```fortran
type(select_fdr) :: selector
! Integer y selects classification; real y selects regression.
selector%alpha=.05_dp
call selector%fit(x,y)
mask=selector%get_support()
indices=selector%get_support_indices() ! one-based Fortran indices
selected=selector%transform(x)
restored=selector%inverse_transform(selected) ! removed columns become zero
```

The threshold types use `alpha` (default .05) in [0,1]. FPR uses p<alpha;
FWE uses p<alpha/P; FDR is the inclusive Benjamini-Hochberg step-up rule.
SelectPercentile uses `percentile` (default 10) in [0,100], NumPy's linear
percentile threshold and input-order tie filling. GenericUnivariateSelect uses
`mode='percentile'` (default) or `'k_best'`, `'fpr'`, `'fdr'`, `'fwe'` and real
`param` (default 1.e-5). In k_best mode param must be integral, zero selects
none, k>P selects all and `k_all=.true.` represents the source `'all'` option.
Top-k ties favor later columns, matching source stable sorting. Controls are
read again by get_support/transform/inverse_transform, so changing them after
fitting changes the projection without rescoring.

Default `score_func='auto'` uses f_classif for integer labels and f_regression
for real targets, following the existing Fortran select_k_best convention.
Classification accepts `score_func='chi2'` (also an optional third fit argument),
requiring nonnegative X. Regression accepts `center=.false.`; force_finite=True
is fixed. Fitted `scores_`, `pvalues_` and `n_features_in_` are public. The helper
subroutines `univariate_classification_scores(X,y,scores,pvalues,score_func)` and
`univariate_regression_scores(X,y,scores,pvalues,center)` return allocated arrays.
The existing score-only f_classif/f_regression/chi2 functions remain unchanged.

For a custom scoring routine, call `fit_scores(scores,pvalues)` after computing
its arrays. Percentile and k_best also accept `fit_scores(scores)` alone;
probability-threshold modes require p-values. Score NaNs/infinities are supported
with source selection semantics. Inputs to ordinary fit and transform must be
finite dense real64 arrays. Sparse matrices, object labels, feature names and
Python callback objects are outside this interface.

Transforming to zero columns is supported. The native inverse of an N-by-zero
matrix returns an N-by-P zero matrix, consistent with the other native selectors;
sklearn 1.6.1's dense inverse raises a minimum-feature error on that input.
Near-perfect regression F scores are ill-conditioned; retained probabilities
and masks are source checked, and separately reported score checks certify the
underlying squared correlation within 64 machine epsilons. See
[coverage](COVERAGE.md#statistical-univariate-selectors-2026-11-20) and
`example/statistical_feature_selection.f90`.

## PolynomialCountSketch

Import `polynomial_count_sketch` from `sklearn`,
`sklearn_kernel_approximation` or `sklearn_polynomial_count_sketch`.

```fortran
type(polynomial_count_sketch) :: features
features%degree=3
features%gamma=.5_dp
features%coef0=1
features%n_components=1009
features%random_state=42
z=features%fit_transform(x)
query_features=features%transform(query)
! dot_product(z(i,:),z(j,:)) approximates
! (gamma*dot_product(x(i,:),x(j,:))+coef0)**degree.
```

Defaults are `degree=2`, `gamma=1`, `coef0=0`, `n_components=100` and native
`random_state=0`. `fit(X)` builds seeded hash tables; `fit_transform(X)` fits
and returns an allocated N-by-n_components matrix. Degree and component count
must be positive, gamma finite and nonnegative, and coef0 finite. Negative
coef0 is accepted by sklearn 1.6.1 but produces all-NaN transformed features;
the native implementation returns quiet NaNs explicitly, including with
floating-point traps enabled. Use nonnegative coef0 for a real polynomial map.

Learned `index_hash_` and `bit_hash_` have shape `(degree,augmented_features)`;
the augmented count is P+1 when coef0 is nonzero and P otherwise. Hash buckets
are **zero-based**, matching source `indexHash_`, while signs are -1 or +1.
This is an intentional exception to ordinary one-based native support indices.
Scalar seeds in [0,huge(default integer)] reproduce the source NumPy legacy
RandomState draw order. `n_features_in_` records P; `n_features_out_` records
the fitted component count. A full refit replaces the tables and metadata.

Source live transform controls are retained: gamma and coef0 magnitudes can
change; degree can shrink to a prefix of fitted hash rows; component count can
change when every retained bucket still fits. The output uses the current
component count, while `n_features_out_` remains the fitted value, as in source.
Switching coef0 between zero and nonzero changes the augmented width and
requires refitting. Growing degree beyond fitted rows or excluding a stored
bucket raises an explicit native diagnostic. Native transform revalidates
controls, including invalid post-fit changes that source may reject less
directly. Changing random_state affects the next fit, not existing tables.

Dense finite real64 arrays and native CSR inputs, scalar seeds and allocated
dense outputs are supported; see the CSR contract below for duplicate storage
and IEEE behavior. Python RNG objects/global RNG state, feature-name methods
and metadata routing are outside this interface. Fourier work uses radix-2,
small-prime and Bluestein paths with a plan reused within each transform call.
SciFort MIT and pocketfft BSD notices are retained; no FFT runtime dependency
is needed.
See `example/polynomial_kernel_features.f90` for a complete program.

## Label and multilabel binarization

`label_binarizer`, `multi_label_binarizer` and the native ragged container
`label_set` are exported by `sklearn`, `sklearn_preprocessing` and
`sklearn_label_binarization`. The container holds one sample's integer labels;
it is supporting data representation, excluded from core algorithm counts.

```fortran
type(label_binarizer) :: target
integer, allocatable :: indicator(:,:),restored(:)
indicator=target%fit_transform([-3,7,7,-3]) ! shape (4,1), positive class 7
restored=target%inverse_transform(indicator)
```

`fit(y)` and `fit_transform(y)` accept a nonempty rank-one integer target.
Learned `classes_` are sorted; `y_type_` is 'binary' for one/two classes and
'multiclass' otherwise. `neg_label=0` and `pos_label=1` are configurable
integers, with neg_label<pos_label. Encoding returns an allocated integer
matrix. Ordinary binary targets use one positive-class column; multiclass
targets use one column per class. A one-class fit normally encodes all labels
as neg_label. Unknown query labels receive negative entries.

The source determines transform target type from each query: a query with
three or more distinct labels uses all fitted class columns, even after a
binary fit. With a one-class fit, this can encode the known class positively.
Changing pos_label/neg_label affects subsequent transforms; refitting replaces
the classes and target type. Transform rejects empty queries, as in source.

`inverse_transform(scores,threshold)` accepts rank-two integer or real64
scores and returns an allocated integer target. Binary inverse uses strict
score>threshold, defaulting to the midpoint of pos_label and neg_label. With
two score columns it uses column two. Multiclass inverse ignores threshold,
selects the first maximum per row and clips an extra-column winning index to
the last class, following source. Empty inverse row counts are supported.
Native inverse requires finite scores, positive score width and a finite
binary threshold. A one-class two-column inverse selecting the absent positive
class receives an explicit diagnostic where source raises IndexError.
Rank-two integer targets are also accepted by `fit`, `transform` and
`fit_transform`. One-column targets follow the vector rules. Wider targets
with at most two distinct integer values have `y_type_='multilabel-indicator'`
and classes `0,...,n_columns-1`, following the source's target classification.
Nonzero indicator values use the positive code; when `pos_label=1`, source
preserves their original nonzero values. A vector fit rejects indicator
queries; an indicator fit can still transform vector queries using its fitted
classes. Refitting between vector and indicator targets replaces fitted state.

`transform_csr` and `fit_transform_csr` accept either rank and return an owned
`csr_matrix`. These explicit methods replace Python's dynamic `sparse_output`
return type. They require `neg_label=0` and a positive `pos_label`.

For an indicator fit, use `inverse_transform_indicator(scores,threshold)` to
receive an integer matrix, or `inverse_transform_indicator_csr` to receive
CSR. Both accept integer/real64 matrices or CSR scores with exactly the fitted
column count. They use strict score>threshold, with the same default midpoint.
NaNs compare false; infinite scores and thresholds retain IEEE comparisons.
Positive-cut CSR inversion thresholds stored entries directly, preserving
duplicate-column behavior; nonpositive cuts follow source's dense summation
before thresholding. Positive cuts avoid dense score storage. The existing
vector-valued `inverse_transform` diagnoses indicator fits and directs callers
to these matrix-valued methods. This explicit method choice is required by
Fortran's fixed function result ranks.

`fit`, `transform`, `fit_transform`, `transform_csr` and `fit_transform_csr`
also accept `csr_matrix` targets. CSR fitting requires multilabel-indicator
targets: more than one column and either no stored entries, one distinct
integral stored value, or two distinct integral stored values including zero.
Classification examines raw entries, including duplicates and explicit zeros;
implicit zeros do not count toward distinct stored values. One-column sparse
fitting receives a diagnostic, corresponding to the source's failing sparse
label discovery. Nonintegral/nonfinite labels are rejected.

`sparse_input_` records whether the most recent successful fit used CSR and
resets on dense/vector refits. Explicit `_csr` methods still select output
storage. To reproduce source inverse storage after a CSR fit, use
`inverse_transform_indicator_csr`; dense inverse output remains available
through the explicit matrix method. Dense transforms of CSR targets return
`integer(int64)` matrices, retaining large stored label values and summed
duplicates. Both indicator inverse methods accept these int64 results.
The CSR container stores real64 values; its raw output slots follow the
functional `label_binarize` storage adaptation documented separately.
The native inverse methods preserve their score inputs. This owned-output
adaptation avoids source sparse thresholding's in-place pointer changes,
including pointers shared with an earlier CSR target encoding.
String/object target labels remain outside this interface.

```fortran
type(multi_label_binarizer) :: tags
type(label_set) :: samples(3)
type(label_set), allocatable :: sets(:)
samples(1)%values=[10,30,10] ! duplicates become one indicator
samples(2)%values=[20,30]   ! sample 3 is empty (values unallocated)
tags%classes=[30,10,20]     ! optional constructor control, in requested order
indicator=tags%fit_transform(samples)
sets=tags%inverse_transform(indicator)
```

Without allocated `classes`, fit discovers a sorted union. With allocated
`classes`, fit preserves its order and requires unique entries. Empty class
lists and empty datasets are supported. Learned `classes_` is a snapshot;
changing constructor classes affects the next fit. Deallocate `classes` to
resume automatic discovery. Repeated labels are idempotent; unknown transform
labels are ignored, matching source values without emitting Python warnings.

The output is an N-by-C integer 0/1 matrix, including N-by-zero when no classes
are fitted. Both integer and real64 inverse indicators are accepted, but every
entry must be exactly zero or one. Inverse returns allocated label_set rows
in fitted class order, including allocated zero-length values for empty sets.
Unallocated input values and allocated zero-length values both represent an
empty set. Inputs are preserved. Generic Python iterables/object labels
and feature-name integration are outside this interface. CSR methods are
described in the sparse MultiLabelBinarizer section below.
See `example/label_encoding.f90` for a complete program.

## Mutual-information and correlation scores

`mutual_info_classif`, `mutual_info_regression` and `r_regression` are exported
by `sklearn`, `sklearn_feature_selection` and `sklearn_mutual_info`.
`mutual_info_score` is exported by `sklearn`, `sklearn_metrics` and the focused
module. These add scoring algorithms; the core estimator type count is unchanged.

```fortran
! X(N,P): dense real64. y_real(N): real64; y_class(N): integer.
scores=mutual_info_regression(x,y_real,discrete_features=[3],random_state=42)
class_scores=mutual_info_classif(x,y_class,n_neighbors=3,random_state=42)
correlations=r_regression(x,y_real)
partition_information=mutual_info_score(labels_true,labels_pred)
```

The MI scorers return allocated P-element real64 arrays of nonnegative
information estimates in nats. Dense inputs default to all continuous features.
`discrete_features` accepts a scalar logical, a P-element logical mask, or a
nonempty integer list of **one-based** column indices. Repeated indices are
allowed; zero, negative and out-of-range indices are rejected. This follows
native indexing conventions rather than Python's zero-based/negative indexing.
Discrete feature values are finite real64 category codes compared exactly;
fractional numeric category codes are allowed. Classification targets are
integer labels. Regression targets are real64 and treated as continuous.

`n_neighbors=3` is the default. It must be positive. Continuous/continuous
estimation needs n_neighbors<N. Continuous/discrete estimation adapts to each
category's size and removes singleton categories, matching source; at least
one repeated category is required. A requested count above N is valid on paths
that adapt per category. Discrete/discrete estimates use contingency counts.
Negative estimates are clipped to zero. The native search is brute-force with
O(N**2) distance/count work per feature and O(N) scratch storage, including
quickselect for neighbor radii. No KD-tree, SciPy or Python runtime is required.

Native `random_state=0` is deterministic. Nonnegative default-integer scalar
seeds reproduce NumPy legacy RandomState Gaussian draws in source C order.
Continuous columns/targets are variance-scaled without centering and receive
source-sized 1.e-10 Gaussian perturbations. Feature/target near-zero-scale rules
are distinguished. NumPy pairwise sums and source-selected Euclidean distance
arithmetic preserve radius boundaries that can change discrete neighbor counts.
Small tied/near-tied distances remain sensitive to platform floating arithmetic.
Inputs are always preserved; native copy=False, sparse inputs, RNG objects,
joblib parallelism and object/string labels are not exposed.

`r_regression(X,y,center,force_finite)` returns signed Pearson correlations,
with both logical options defaulting to true. center=False computes uncentered
cosines. The source moment formula, division order and unclipped scores are
retained. force_finite replaces NaNs with zero and preserves signed infinities,
including when a nonzero target's squared norm underflows. Explicit IEEE paths
produce these values with floating traps enabled. Exact constant columns can
produce source/native differences among NaN, zero, signed infinity or tiny
roundoff values because BLAS reduction order changes an undefined correlation.
The reference suite reports those checks with an explicit constant-column
certificate; ordinary correlations remain direct source comparisons.

`mutual_info_score` supports typed labels and precomputed dense/CSR counts as
described below. Feature-selection score functions reject empty/nonfinite
feature/real-target data and inconsistent lengths. Sparse feature matrices and
estimator callbacks remain outside those feature-selection interfaces.
To select columns using MI, pass its score vector to
`generic_univariate_select%fit_scores`, using a score-only mode such as k_best
or percentile. See `example/nonlinear_feature_scoring.f90`.

## Mutual information from labels and contingency counts

`mutual_info_score(labels_true,labels_pred,contingency=...)` is exported through
`sklearn`, `sklearn_metrics` and `sklearn_mutual_info`. Without a contingency,
both labels must be equally sized, one-dimensional vectors. Each independently
accepts default/int64 integer, real32/real64, logical, character or
`feature_string` identities. Int64 values remain exact, fractional labels
retain their identities, numeric labels must be finite, and column matrices
are rejected. Empty pairs retain the reference logarithm-domain rejection;
one-sample or single-cluster inputs return zero. Noise labels are ordinary
identities. Python continuous-label warnings are unexposed.

With `contingency`, label array contents/shapes are ignored and labels may be
omitted in this Fortran binding. Supplied numeric scalars are rejected by the
outer parameter validator, as in Source. Dense default/int64 integer,
real32/real64 or logical matrices and
native real64 CSR matrices are supported. Axes must be nonempty. Dense floats
must be finite and are truncated toward zero to int64; finite out-of-range
values convert to INT64_MIN as in NumPy. Raw CSR stored values are cast before
duplicate summation, retaining Source sparse validation order: nonfinite
stored values also convert to INT64_MIN. Zero entries after coalescing are
removed. Inputs, stored order and raw duplicates remain unchanged.

```fortran
program mutual_information_example
  use sklearn,only:dp,mutual_info_score
  use sklearn_sparse,only:csr_from_arrays,csr_matrix
  implicit none
  type(csr_matrix) :: counts
  counts=csr_from_arrays(2,2,[1,3,4],[1,1,2],[1._dp,1._dp,2._dp])
  print *,mutual_info_score(contingency=counts) ! log(2)
  print *,mutual_info_score(['a','a','b','b'],[1,1,2,2]) ! log(2)
end program
```

Marginal sums and outer products retain NumPy's modular int64 semantics,
including overflow-driven infinity/NaN results. Negative counts are accepted
as by Source. Except for a one-row/one-column matrix (which returns zero), a
nonpositive wrapped total is a logarithm-domain error. Individual negative
counts or marginals can yield NaN. Terms below binary64 epsilon are zeroed
before NumPy-order summation and nonnegative clipping. Successful calls
preserve IEEE flags and halting modes. Count dtype selection, object/string
count conversion, CSC/COO containers and array backends are unexposed; native
CSR is a real64 container, so exact counts beyond its precision should use a
dense int64 table. Occupied row/column indexing avoids allocating a dense
label contingency or a vector covering every sparse column.

## Clustering information and pair agreement

`sklearn` and `sklearn_metrics` export `normalized_mutual_info_score`,
`adjusted_mutual_info_score`, `fowlkes_mallows_score`, `contingency_matrix`,
`pair_confusion_matrix`, `entropy`, `expected_mutual_information` and
`homogeneity_completeness_v_measure`. These eight functions/subroutines are
also available directly from `sklearn_cluster_information`. Existing
`homogeneity_score`, `completeness_score` and `v_measure_score` use this backend.

```fortran
use, intrinsic :: iso_fortran_env, only: int64
! truth(:), predicted(:): default integers; labels need not be consecutive.
integer(int64), allocatable :: counts(:,:)
integer(int64) :: pairs(2,2)
real(dp) :: normalized,adjusted,h,c,v
counts=contingency_matrix(truth,predicted)
pairs=pair_confusion_matrix(truth,predicted)
normalized=normalized_mutual_info_score(truth,predicted)
adjusted=adjusted_mutual_info_score(truth,predicted,average_method='arithmetic')
call homogeneity_completeness_v_measure(truth,predicted,h,c,v,beta=2._dp)
```

All paired inputs must have equal lengths. Contingency rows follow sorted true
labels and columns sorted predicted labels. Without eps, contingency_matrix
returns an allocated **int64** count matrix. Supplying real64
`eps=...` selects its real64 overload, adding a finite nonnegative value to
every cell, including zeros. Nonfinite and negative eps are rejected.
Native CSR output is provided by the typed
helper below. Dtype overrides are not exposed.
`pair_confusion_matrix` returns an int64 2-by-2 matrix with rows `[TN,FP]` and
`[FN,TP]`; these are **ordered** distinct-sample pairs, summing to N*(N-1).
Use int64 output variables because ordinary datasets can exceed 32-bit pair
counts. Fowlkes-Mallows is sqrt(TP/(TP+FP))*sqrt(TP/(TP+FN)), or zero when TP=0.

MI averages accept `'min'`, `'geometric'`, `'arithmetic'` (default), or `'max'`.
NMI divides observed MI by the chosen entropy average. AMI subtracts the
hypergeometric expectation and retains the source signed-epsilon denominator
floor; negative adjusted scores are valid. Entropy and expected MI use natural
logarithms (nats). `expected_mutual_information(counts,n_samples)` accepts
default-integer or int64 nonnegative matrices, or a native CSR matrix containing
finite nonnegative integral real64 values, with a nonnegative default-integer
sample count equal to their sum. Zero margins and nonempty all-zero tables are
supported. Empty matrix extents and work sizes outside native indexing limits
raise diagnostics. Smoothed/fractional contingency values are not raw counts;
the existing native integral-count contract is retained rather than exposing
the reference helper's unvalidated behavior on arbitrary numeric tables.

CSR input can be unsorted and contain duplicates or explicit zeros. Neither
storage nor values are changed. Positive occupied-column indices are compacted
and zero margins are skipped without changing summation order or the reference
one-axis shortcut. No dense table or vector covering all sparse columns is
allocated. Storage is O(n_rows + nnz + n_samples), including the existing gamma
caches; hypergeometric work depends on occupied margins. Successful CSR calls
preserve IEEE flags and halting modes. CSC/COO containers and real-valued dense
count matrices remain outside this overload.

```fortran
program expected_csr_example
  use sklearn,only:dp,contingency_matrix_csr,expected_mutual_information
  use sklearn_sparse,only:csr_matrix
  implicit none
  type(csr_matrix) :: counts
  counts=contingency_matrix_csr([0,0,1,1],['a','a','b','b'])
  print *,expected_mutual_information(counts,4) ! log(2)/3
end program
```

Internal marginal/joint histograms use heap sorting and O(N) storage. Entropy,
observed MI, pair scores and H/C/V use O(N*log(N)) sorting work without a dense
K-by-L intermediate. Only the explicit contingency_matrix function materializes
that matrix. Expected MI additionally sums feasible hypergeometric counts over
all pairs of cluster margins, using cached log factorials; many clusters can
make AMI expensive. All routines preserve input labels. NMI, AMI and combined
H/C/V share the typed pair-label contract below, retaining their numerical
formulas and sample/workspace bounds. Sparse label inputs, mixed-element
object arrays and parallel options are outside these interfaces.

`entropy`, `contingency_matrix`, `pair_confusion_matrix`,
`fowlkes_mallows_score`, `normalized_mutual_info_score`,
`adjusted_mutual_info_score` and `homogeneity_completeness_v_measure`
accept default/int64 integer, real32/real64, logical,
character and `feature_string` labels. Each member of a paired input may have
a different type. Int64 identities remain exact; fractional reals retain
their identities. Paired inputs must be vectors. Pair confusion,
Fowlkes-Mallows, NMI, AMI and H/C/V reject nonfinite numeric labels and all complex labels, as
in Source. The optional logical `sparse` keyword on Fowlkes-Mallows has no
effect on its result, matching Source; Python deprecation warnings are omitted.

Entropy and contingency counts also accept complex(real32)/complex(dp) labels and
nonfinite real/complex values. In NumPy category order, real NaNs form one
category, and complex values with any NaN component form one category after
ordinary complex values. Negative/positive zero share a category. Entropy
additionally accepts matrices, counting all elements. Empty vectors and
zero-row matrices return one; a matrix with positive rows and zero columns
raises the reference logarithm-domain diagnostic. Higher-rank entropy inputs
are unexposed. Existing fixed-character padding conventions apply.

`contingency_matrix_csr(labels_true,labels_pred)` adapts Source's
`contingency_matrix(...,sparse=True)` to an owned native CSR result. Its
one-based pointers/columns are sorted, duplicates are counted into one cell,
and zero cells are unstored. The native CSR values are real64, representing
these nonnegative integer counts exactly under the existing default-index
sample bound. Supplying eps, including zero, is rejected for CSR output.
Storage is linear in samples, occupied cells and rows, avoiding a dense
matrix when many labels are unique. Successful calls to these four score/count
routines, NMI/AMI/HCV and the CSR helper preserve IEEE flags and halting modes.

The scalar `homogeneity_score(y,p)`, `completeness_score(y,p)` and
`v_measure_score(y,p,beta=...)` wrappers in `sklearn_metrics`/`sklearn` accept
the same independently typed finite label vectors and preserve IEEE state.
Empty NMI/AMI/HCV partitions retain their Source values. Fractional-label
warnings are unexposed. All four MI averaging methods retain their defaults;
beta remains a finite nonnegative real(dp) value. Successful calls quietly
retain computed nonfinite outputs, including extreme-beta overflow, while
zero-beta/zero-denominator cases retain the Source diagnostic.

```fortran
program typed_information_example
  use sklearn,only:dp,normalized_mutual_info_score,adjusted_mutual_info_score, &
    homogeneity_completeness_v_measure,v_measure_score
  use,intrinsic::iso_fortran_env,only:int64,real32
  implicit none
  integer(int64) :: truth(4)
  real(real32) :: predicted(4)=[0._real32,0._real32,.5_real32,.5_real32]
  real(dp) :: h,c,v
  truth=[huge(1_int64),huge(1_int64),-huge(1_int64),-huge(1_int64)]
  call homogeneity_completeness_v_measure(truth,predicted,h,c,v,beta=2._dp)
  print *,normalized_mutual_info_score(truth,predicted) ! 1
  print *,adjusted_mutual_info_score(truth,predicted) ! 1
  print *,h,c,v,v_measure_score(truth,predicted,beta=2._dp) ! all 1
end program
```

```fortran
program cluster_label_counts_example
  use sklearn,only:dp,entropy,contingency_matrix_csr,pair_confusion_matrix
  use sklearn_sparse,only:csr_matrix
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(csr_matrix) :: counts
  integer(int64) :: y(4),pairs(2,2)
  y=[huge(1_int64),huge(1_int64),huge(1_int64)-1,huge(1_int64)-1]
  counts=contingency_matrix_csr(y,['a','a','b','b'])
  pairs=pair_confusion_matrix(y,[.true.,.true.,.false.,.false.])
  print *,counts%data ! 2, 2
  print *,pairs(2,2)  ! 4 ordered true-positive pairs
  print *,entropy(y) ! log(2)
end program
```

The source edge conventions are retained: empty NMI/AMI and H/C/V return one;
empty entropy returns one; empty contingency is 0-by-0; empty pair confusion is
all zeros; empty/single-sample Fowlkes-Mallows is zero. Individual H/C/V wrappers
now accept empty input, and `v_measure_score(y,p,beta)` supports the same finite
nonnegative beta as the combined subroutine. Beta=0 with zero completeness and
positive homogeneity raises an explicit diagnostic, corresponding to the
source's ZeroDivisionError; independent partitions with H=C=0 still return V=0.

Expected MI preserves Source's two gamma calculations: cached SciPy/Cephes
`gammaln` terms and libc `lgamma` denominator terms. The latter are cached
without changing their values or expression order. Positive-integer factorial
arguments use the corresponding SciPy 1.15.3 recurrence/Stirling branches.
Windows uses UCRT scalar math, matching the pinned reference wheel; other
platforms and the fallback use standard C math. This requires no Python/SciPy
runtime, and exposes no general gamma-function API. Workspace remains O(N).

All-singleton partitions, or min-normalized AMI with one singleton partition,
have a mathematically zero chance-adjustment denominator. Matching the mixed
gamma calculation removes the former numerical certificates from the current
reference suite: all comparisons now use 3e-12 absolute/relative tolerances.
The epsilon-guarded Source formula is retained. Kernel checks span 9,103 integer
arguments: C scalar results agree bit for bit, and the cached SciPy factorial
kernel has one recorded one-ULP difference near two billion. Compiler/runtime
rounding outside tested cases is not claimed identical. See
`example/clustering_agreement.f90`.

```fortran
program expected_information_example
  use sklearn,only:dp,expected_mutual_information,adjusted_mutual_info_score
  implicit none
  integer :: labels(7)=[1,2,3,4,5,6,7]
  print *,expected_mutual_information(reshape([2,0,0,2],[2,2]),4) ! log(2)/3
  print *,adjusted_mutual_info_score(labels,-labels) ! 1
end program
```

## Randomized, repeated and exhaustive resampling

`sklearn_model_selection` and the `sklearn` facade export seven additional
splitter types. The implementations and shared `index_split` type live in
`sklearn_resampling`, which can also be imported directly. Existing code
importing `index_split` from `sklearn_model_selection` remains valid. Each
`split` returns an allocated array of `index_split` values with allocated,
one-based integer `train` and `test` indices; inputs are unchanged.

| Type | Split call | Count call | Defaults |
| --- | --- | --- | --- |
| `shuffle_split` | `split(n_samples)` | `get_n_splits()` | `n_splits=10`, 10% test samples |
| `stratified_shuffle_split` | `split(labels)` | `get_n_splits()` | `n_splits=10`, 10% test samples |
| `group_shuffle_split` | `split(groups)` | `get_n_splits()` | `n_splits=5`, 20% test groups |
| `repeated_kfold` | `split(n_samples)` | `get_n_splits()` | `n_splits=5`, `n_repeats=10` |
| `repeated_stratified_kfold` | `split(labels)` | `get_n_splits()` | `n_splits=5`, `n_repeats=10` |
| `leave_p_out` | `split(n_samples)` | `get_n_splits(n_samples)` | `p=2` |
| `leave_p_groups_out` | `split(groups)` | `get_n_splits(groups)` | `n_groups=2` |

Labels/groups are rank-one default-integer arrays. Sample-count arguments are
scalar default integers. Randomized/repeated types have `random_state=0` by
default; nonnegative default-integer seeds produce the NumPy legacy
RandomState sequence. Each call starts a local stream, repeats retain that
stream internally, and calls neither seed nor consume Fortran's global RNG.
Python's `None`/RandomState-object inputs and seeds beyond the positive
Fortran default-integer range are not supported.

All three shuffle types support real64 `test_size` and `train_size`, with
`-1` meaning unspecified. Explicit fractions must lie strictly between zero
and one. Integer `test_count`/`train_count` fields, zero meaning unspecified,
provide the corresponding sklearn integer-size behavior; an explicitly
selected count must be positive and smaller than the sample/group population.
A count and fraction for the same side cannot both be selected. Test
fractions round upward; train fractions round downward. An unspecified side
uses the complement; two specified sides can leave samples/groups unused.
Two unspecified sides select the type's default test fraction. Training sets
must be nonempty and combined sizes cannot exceed the population.

ShuffleSplit preserves permutation order. StratifiedShuffleSplit uses sorted
class labels, source approximate hypergeometric quotas with random tie
breaking, per-class permutations and final train/test permutations. It
requires at least two samples per class and train/test sizes at least the
number of classes. These constraints do not guarantee every class occurs in
every holdout when counts are very imbalanced, matching sklearn. Group sizes
refer to distinct sorted group labels; selected groups are expanded to sorted
sample indices, with no group shared between training and testing.

Repeated splitters always shuffle. RepeatedKFold balances fold sizes with
larger folds first. RepeatedStratifiedKFold encodes classes by first occurrence,
allocates counts round-robin and shuffles fold assignments within each class.
A class with fewer than `n_splits` members is allowed when another class has
at least that many; sklearn emits a warning there, while Fortran returns the
same indices without a warning channel. Both return sorted training/testing
indices. Every sample is tested exactly once per repeat.

LeavePOut/LeavePGroupsOut require `1 <= p < n_samples` or
`1 <= n_groups < number_of_unique_groups`. They enumerate lexicographic
combinations of sample indices/sorted group labels, then return sorted sample
indices. `get_n_splits` computes the binomial count without materializing
folds. Counts beyond the native default-integer range are rejected before
allocation. All splitters eagerly materialize folds, unlike Python generators;
exhaustive splitting can consume combinatorial time and memory even when the
count fits an integer. Allocation failure is an error stop. No arbitrary
materialization cap is imposed.

See `example/resampling.f90` and `validation/compare_resampling.py` for usage
and exact source comparisons. These are core sklearn algorithms, with no new
public extensions or dependencies.

## Exact and Barnes-Hut t-SNE and trustworthiness

`tsne` and `trustworthiness` are exported by `sklearn_manifold`, the `sklearn`
facade and their implementation module `sklearn_tsne`. `sklearn_tsne_core` is an
internal backend for the source's private affinity/objective/optimizer helpers;
its diagnostic trace interface is not part of the facade API.

```fortran
type(tsne) :: embedding_model
real(dp), allocatable :: embedding(:,:)
embedding_model%perplexity=8
embedding_model%max_iter=400
embedding_model%random_state=42
embedding=embedding_model%fit_transform(x)
! Or: call embedding_model%fit(x, init=initial_embedding)
print *, embedding_model%kl_divergence_, trustworthiness(x,embedding,4)
```

Parameters: `n_components=2`, `perplexity=30`, `early_exaggeration=12`,
`learning_rate=-1` (source `auto`), `max_iter=1000`,
`n_iter_without_progress=300`, `min_grad_norm=1.e-7`, `random_state=0`,
`init='pca'`, `metric='euclidean'`, `p=2`, `angle=.5` and `method='barnes_hut'`.
The default now follows Python. Select `method='exact'` to retain the previous
dense solver. Exact t-SNE uses quadratic memory and quadratic
pair interactions per iteration. It supports dimensions above three, with
source degrees of freedom `max(n_components-1,1)` and source objective/gradient
formulas. At least two samples, positive dimension and
`0 < perplexity < n_samples` are required. Iterations must be at least 250,
patience positive, exaggeration at least one, and gradient threshold
nonnegative. Numeric controls must be finite; explicit learning rates must
be positive. Perplexities rounding to zero in float32, distances outside the
float32 working range, oversized native workspaces, zero Student normalization
and initial coordinates beyond the objective working range have diagnostics.

Both methods accept an optional real64 `init(:,:)` with exactly
`(n_samples,n_components)` entries. Supplying it overrides the initialization
string and follows the float64 optimization path. Otherwise `init='random'`
uses a local scalar-seeded NumPy-compatible Gaussian stream and `init='pca'`
uses the existing randomized SVD, source loading-based sign choice and PC1
population-standard-deviation scaling to 1.e-4. PCA requires a feature matrix,
a supported component count and nonzero PC1 scale. Random/PCA initialization
and embedding/gradient/gain state follow source float32 rounding, while public
arrays remain real64 storage. Automatic learning rates also preserve NumPy's
mixed float32/float64 update behavior. Seed range is the nonnegative Fortran
default-integer range; Python None/object RNG inputs are not implemented.

Metrics use the package's dense pairwise distances, including Euclidean,
Manhattan/cityblock, cosine, Chebyshev, Minkowski and squared Euclidean.
`p` configures the native Minkowski exponent. Every non-Euclidean metric
result is squared before constructing affinities, as in sklearn; selecting
`sqeuclidean` therefore gives fourth-power Euclidean distances. `metric='precomputed'` accepts
a square finite nonnegative distance matrix; it is squared internally,
matching the source's non-Euclidean path. Inputs and explicit initial arrays
are preserved, including precomputed input, which Python 1.6.1 can square in
place. Euclidean feature distances are computed directly as squared
differences; roundoff can differ from Python's Gram calculation.
Barnes-Hut supports one through three components, a float32 spatial tree,
sparse nearest-neighbor affinities and `angle` in [0,1]. Angle zero visits all
leaves; it still uses sparse affinities and therefore need not equal the exact
method. Neighbor count is `min(n_samples-1,int(3*perplexity+1))`. Its tree force
calculation normally takes O(N log N) work. Dense feature input currently uses
brute-force pairwise neighbor search with quadratic work and storage.

With `method='barnes_hut', metric='precomputed'`, `fit` and `fit_transform` also
accept a `csr_matrix` of unsquared distances. Each row must store at least
neighbor-count-plus-one candidates; explicitly stored zero self distances are
recommended. This path avoids constructing a full distance matrix. Random or
explicit initialization is required for precomputed input. Duplicate positions
share tree leaves. Equal neighbor distances use the package's stable ordering;
the source's selected neighbors can differ when a tie crosses the cutoff.
Spatial coordinates and squared distances have finite
float32 working-range checks, and pathological subdivision is limited to 511
levels. Force gradients are float32 even with explicit real64 initialization;
positions and gains retain the initialization's precision. The serial tree
matches the installed sklearn 1.6.1 binary's exact-equality duplicate threshold
(exported `EPSILON=0`, despite its source initializer of 1.e-6).

Callable metrics, general metric-parameter dictionaries, sparse feature input
and parallel backends are unsupported.
There is no out-of-sample transform, inverse transform or prediction method.

Fitted attributes: `embedding_`, `kl_divergence_`, `learning_rate_`,
`n_iter_`, `n_features_in_`. Auto rate is
`max(n_samples/early_exaggeration/4,50)`. Fitting performs 250 early-exaggeration
steps with momentum .5, followed by normal probabilities with momentum .8;
gains and updates restart at the phase boundary. Stopping is checked every
50 steps using gain-scaled gradient norm and progress, retaining source
zero-based `n_iter_`. Early gradient stopping still enters the second phase.
The reported KL is evaluated before the final update, as in sklearn. With
`max_iter=250` and a full first phase, the source's empty second-phase call
reports the largest finite real64 KL value and `n_iter_=250`; this observable
convention is preserved. Select a longer run for a post-exaggeration KL.

Nonconvex trajectories and discrete gain decisions can amplify last-bit
reduction differences. Coordinate-by-coordinate parity is not guaranteed.
The validator compares affinities, objectives, gradients and short steps
directly, then certifies every step of explicit-initialization trajectories
against the source objective and NumPy update formulas. Recorded cancellation
bounds identify near-zero gain-sign ambiguities; replay identity links those
trajectories to the public fitted embedding, stopping and reported KL.

`trustworthiness(x,x_embedded,n_neighbors,metric,p)` returns the source rank
penalty with default five neighbors and Euclidean original-space distances.
It requires equal sample counts and `1 <= n_neighbors < n_samples/2`.
Embedded distances are Euclidean; original input can be features or a square
nonnegative precomputed distance matrix. Original/embedded distance ties use
increasing sample index, consistent with the native neighbor routines.
NumPy sorting and sklearn neighbor backends can resolve ties differently.
The reference suite records both source and native results for tied embedding
neighborhoods, checks the native stable-rank identity and certifies valid rank
bounds where original-space ranks are unique. See `example/nonlinear_embedding.f90`.

## Hessian eigenmapping and modified LLE

`locally_linear_embedding` now supports all four sklearn methods through the
existing `sklearn_manifold` and `sklearn` imports:

```fortran
type(locally_linear_embedding) :: model
model%n_neighbors=11
model%n_components=2
model%method='hessian'             ! Or 'modified'.
embedding=model%fit_transform(x)
query_embedding=model%transform(query)
```

New controls are `hessian_tol=1.e-4` and `modified_tol=1.e-12`, both finite and
nonnegative, including when another method is selected. The existing
`method='standard'`, neighbor/component controls and reg defaults are unchanged.
Hessian eigenmapping requires `n_neighbors > d*(d+3)/2`, where
`d=n_components`; the integer dimension expression is checked in int64 before
workspace allocation. It centers each neighborhood, estimates tangent vectors
using SVD or covariance eigenvectors, forms constant/linear/quadratic features,
uses a full Householder QR basis and applies the source column-sum tolerance
normalization before accumulating the local alignment blocks.

Modified LLE requires `n_neighbors >= n_components`, then computes full local
spectral bases of neighbor-minus-center differences. It uses the source fixed
`1.e-3*local_eigenvalue_sum` regularizer for affine weights, the median
small/large spectral energy ratio, source cumulative-spectrum/searchsorted
selection of each almost-null-space size and the multiple-weight Householder
alignment update. This fit regularizer is independent of the public `reg`
control. The data can still select an empty local nullspace, a zero spectrum
or a zero Householder denominator at tolerance zero; these cases fail with
explicit diagnostics instead of passing invalid arithmetic to the eigensolver.
Zero Hessian normalization sums also have a diagnostic.

All four methods share the existing dense global Jacobi eigensolver, analytic
constant-mode removal with a Helmert basis, canonical signs, fit/fit_transform
and Euclidean barycentric transform. Native neighbor ties use stable increasing
indices and always exclude the training point itself. New-method weights_
remains zero: a single standard-LLE fitting weight matrix does not represent
these objectives. Public `reg` controls their query transforms. Changing it
before a refit does not change their fitted alignment, as in sklearn. Query
transforms use the fitted neighborhood size and training coordinates.

The internal `sklearn_lle_variants` backend provides local spectral and
alignment helpers for implementation/reference validation; these are not
exported by the facade. It uses the existing native Jacobi SVD/eigensolvers,
full orthogonal completion and Householder QR, with no new dependency.
Modified LLE retains the source O(samples*neighbors**2) spectral storage as
well as dense global alignment storage. These are dense small/medium-data
implementations; sparse graphs and ARPACK are not implemented.

Local nullspace frames and repeated/near-zero global alignment eigenvalues
are not unique. The source's median/cumulative spectral cutoff can also change
an integer nullspace size at a rounding-level equality. The validator checks
actual local eigensystems and alignment assembly, compares the source matrix
directly when cutoffs agree, and requires a bounded near-threshold witness and
source-size counterfactual alignment when they differ. Nonunique fitted
subspaces require orthogonality, zero-mean, eigen-residual, lowest restricted
energy and source barycentric-query checks. Ordinary unique embeddings and
transforms are compared directly. Very small Hessian normalization tolerances
or large modified Householder tolerances can make results depend strongly on
local QR/SVD frames; eigenvalue ties and duplicate-distance neighborhoods can
also differ across native and sklearn linear-algebra/neighbor backends.
See `example/lle_variants.f90` and `validation/compare_lle_variants.py`.

## Ranking curves, probability calibration and weighted scores

`sklearn_metrics` and `sklearn` export `roc_curve`, `precision_recall_curve`,
`det_curve`, `auc` and `brier_score_loss`. `calibration_curve` is exported by
`sklearn_calibration` and `sklearn`. Existing `roc_auc_score` and
`average_precision_score` now share the `sklearn_ranking` threshold backend.
Their first three arguments remain compatible; new optional controls are:

```fortran
call roc_curve(y,scores,fpr,tpr,thresholds, &
  pos_label=1,sample_weight=weights,drop_intermediate=.true.)
call precision_recall_curve(y,scores,precision,recall,thresholds, &
  pos_label=1,sample_weight=weights,drop_intermediate=.false.)
call det_curve(y,scores,fpr,fnr,thresholds,pos_label=1,sample_weight=weights)
area=auc(fpr,tpr)
area=roc_auc_score(y,scores,pos_label=1,sample_weight=weights,max_fpr=.5_dp)
ap=average_precision_score(y,scores,pos_label=1,sample_weight=weights)
loss=brier_score_loss(y,prob,pos_label=1,sample_weight=weights)
call calibration_curve(y,prob,prob_true,prob_pred,n_bins=5,strategy='quantile',pos_label=1)
```

Targets are rank-one default integers and scores/probabilities/weights are
rank-one real64 arrays. Inputs must be nonempty, length-matched and finite.
Returned curve arrays are allocatable real64 outputs. Scores can be arbitrary
finite decision values; Brier/calibration probabilities must lie in [0,1].
The shared stable merge sort is ascending-stable then reversed, matching the
source tie order. Zero-weight samples are removed before threshold creation
and positive-label inference. True/false weighted cumulative counts are
sample-by-sample, and all tied scores form one threshold. Sorting is
O(samples*log(samples)) rather than the former quadratic ROC AUC/AP paths.
An explicit nonzero-weight sample is required when weights are used by curves.
Signed weights retain source arithmetic; rates/scores can leave their usual
ranges, and DET can return empty arrays. The sum of absolute weights must
remain within the native working range (at most huge(real64)/8).

ROC thresholds decrease, beginning with positive infinity and the origin.
The default drop_intermediate=true removes source second-difference-collinear
points. Precision-recall thresholds increase; precision/recall have one extra
terminal point (1,0). Their default drop_intermediate=false can optionally
remove interior constant-true-positive points. DET retains the source trimmed
interval from the initial false-positive plateau through the first full
true-positive count, reversed to increasing thresholds.

Without pos_label, ROC/PR/DET/calibration infer 1 only for targets contained in
{0,1} or {-1,1}. Other integer labels require an explicit positive label.
ROC/PR can binarize multiclass targets with an explicit label; DET requires
exactly two original classes. ROC AUC/AP/Brier/calibration accept binary or
single-class targets only. AP defaults to positive label 1; for two classes
that label must occur, while a singleton can omit it. ROC AUC defaults to the
larger label, retaining the existing native pos_label convenience as explicit
binary relabeling. Brier uses source canonical-label inference and falls back
to the largest numeric label for other label sets, including arbitrary
singletons. These defaults intentionally differ among the source functions.

No-positive PR recall is one at each threshold, followed by terminal zero;
AP is zero there. Undefined ROC rates and single-class ROC AUC are quiet IEEE
NaNs, with no Python warning channel. This single-class AUC behavior replaces
the former native error stop. Zero weights can remove a class even when two
original labels occur: full AUC then returns NaN. Partial AUC returns NaN when
positive support is removed, but requires negative-class support, matching
sklearn 1.6.1's otherwise failing one-point partial curve. DET uses IEEE
NaN/infinity for zero weighted denominators. AP is the source step integral,
not trapezoidal PR area.

Optional max_fpr lies in (0,1]. A value below one truncates/interpolates the
ROC curve and applies the source McClish standardized partial-area correction.
Generic auc accepts at least two equal-length finite coordinate vectors;
x must be monotonic in either direction, allowing repeated coordinates.
It preserves signed y-area and corrects direction for descending x. Signed
weights can make ROC x nonmonotonic, which AUC rejects as in sklearn.
Brier returns the weighted mean squared probability error; weight sum zero
(including signed cancellation) is rejected.

Calibration defaults to five uniform bins. Positive n_bins selects bin count;
strategy is uniform or quantile. Quantile edges use source NumPy linear
percentiles; duplicate edges are allowed. Left search assigns values equal
to an interior edge to the lower bin. Empty bins are omitted and outputs are
observed positive fraction and mean predicted probability in increasing bin
order. The calibration_curve function has no sample_weight argument in sklearn
1.6.1. Calibrated estimators are documented below; multilabel/multiclass score
matrices and plot displays remain outside the ranking-functions batch. See example/ranking_curves.f90 and validation/compare_ranking.py.

## Self-training classification

`self_training_classifier` is available from `sklearn_semi_supervised` and
`sklearn`. Iterative labeling accepts logistic regression, Gaussian, Multinomial, Bernoulli and Complement
naive Bayes, probability-capable SGD, MLP, KNN, CART/ExtraTree, DummyClassifier,
AdaBoost, gradient boosting and histogram gradient boosting bases through the
shared native classifier dispatch. Pass a configured concrete estimator to fit:

```fortran
type(self_training_classifier) :: model
type(kneighbors_classifier) :: estimator
estimator%n_neighbors=3
model%criterion='threshold'
model%threshold=.75_dp
model%max_iter=10
call model%fit(x,y,estimator)
prob=model%predict_proba(query)
labels=model%predict(query)
```

Dense real64 feature matrices have samples in rows; integer label -1 marks
unlabeled samples. All other integer labels, including other negative labels,
are ordinary classes. Each wrapper fit begins with a fresh clone of the constructor configuration;
the supplied estimator and input arrays are preserved, including a fitted
warm-start prototype. Internal labeling fits and the mandatory final fit reuse
that same clone. Thus warm-start coefficients and optimizer/history semantics
follow the base estimator across internal fits; a later wrapper fit starts
fresh again. Each base retains its existing capabilities and numerical limits.

A base without probabilities (Perceptron, passive aggressive classification,
RidgeClassifier, LinearSVC, native SVC or hinge SGD) can fit when all samples
are labeled or max_iter=0. A labeling iteration or a requested unavailable
probability method is diagnosed. Native SVC probability calibration remains
outside its existing implementation. Other arbitrary estimator types, sparse
wrapper inputs, general metadata routing, fit sample weights and verbose
output are not implemented.

Feature validation is delegated to the base for rows actually used. This
permits supported histogram-boosting NaNs and leaves unvisited unlabeled NaN
rows unused in a zero-iteration fit. Base-defined quiet NaN probabilities are
preserved: NaN confidence does not pass a finite threshold, and finite
confidence precedes NaN in k_best ordering. Probability/class mismatches are
checked before indexing, including the pinned release's single-class MLP
probability-column quirk.

`criterion='threshold'` selects probabilities strictly greater than threshold
(default .75; finite and in [0,1)). `criterion='k_best'` labels up to k_best
samples per iteration (default 10, positive). Equal confidence selects earlier
input rows first using a stable O(N log N) merge sort. sklearn's argpartition
does not specify this tied-cutoff choice; native/source histories may differ
there, including probabilities saturated near one within rounding error.
The reference suite certifies every such step against source-estimator
probabilities and separately records these cases.

`max_iter` defaults to 10; zero performs only the final supervised fit, and
-1 represents Python None (unlimited). Iteration stops after all samples
are labeled, no new samples are selected, or the iteration limit. As in
sklearn, max_iter takes precedence over no_change and all_labeled takes
precedence over both. Every successful fit performs a final base-estimator
refit using all currently labeled samples. Initially labeled rows have
`labeled_iter_=0`; newly labeled rows record their 1-based iteration and
remaining unlabeled rows retain -1. `transduction_`, `classes_`, `n_iter_`,
`n_features_in_`, `termination_condition_` and polymorphic `estimator_` expose
the fitted result. Refit replaces prior state.

`predict`, `predict_proba` and accuracy `score` delegate to the fitted classifier.
`decision_function` and `predict_log_proba` follow the fitted base's method
availability; KNN and histogram boosting have no source predict_log_proba
counterpart. Unsupported delegated methods produce explicit diagnostics.
A multiclass
logistic decision matrix has the usual unidentifiable common intercept;
reference comparisons center logits per row while comparing probabilities
directly. See `example/self_training.f90` and
`validation/compare_self_training.py`.

## CalibratedClassifierCV

`calibrated_classifier_cv` is exported by `sklearn_calibration` and `sklearn`.
Supply a configured native logistic_regression, gaussian_nb, categorical_nb,
multinomial_nb (including bernoulli_nb/complement_nb), kneighbors_classifier,
or classic/histogram gradient-boosting classifier as the required estimator.
Native frozen_estimator classifier wrappers are also supported. For example:

```fortran
type(calibrated_classifier_cv) :: model
type(gaussian_nb) :: estimator
model%method='sigmoid'
model%cv=5
model%ensemble=.true.
call model%fit(x,y,estimator)
prob=model%predict_proba(query)
labels=model%predict(query)
accuracy=model%score(query,query_labels)
```

Inputs are dense real64 feature matrices with samples in rows and rank-one
integer labels. Feature-value constraints follow the base, including histogram
boosting missing-value support and categorical conversion/category bounds.
Base-specific class-count and response-shape limits apply.
method is sigmoid (default) or isotonic. cv defaults to five integer,
unshuffled stratified folds; every class needs at least cv samples. The fold
allocation reproduces sklearn's first-appearance class encoding. Native
fold_id_ holds 1-based fold numbers. Explicit splitters/indices, a default
LinearSVC base, general estimator cloning, sparse data,
metadata routing, parallel fitting and arbitrary fit parameters are outside
this native interface.

ensemble=true fits one base/map pair per fold and averages calibrated query
probabilities. ensemble=false collects out-of-fold responses, fits one set
of calibration maps and refits the base on all input rows. Set prefit=true
for sklearn 1.6.1's cv='prefit' workflow: the supplied estimator must already
be fitted, its classes define the output columns, and it is copied without
refitting. That path uses one pair, regardless of ensemble/cv. The Python
deprecation warning is not emitted. Missing calibration classes are allowed;
unknown calibration labels are binarized to zero, as in the source.

Optional sample_weight must match the calibration rows, be finite and
nonnegative, and have maximum weight at most huge(real64)/(16*n_samples).
Weighted CV fitting is supported. Non-frozen logistic, supported naive Bayes
and boosting bases receive training-fold weights, and a full-data refit
receives all weights.
KNN does not consume training weights, as in sklearn, so its weights affect
calibration maps only. Weighted prefit calibration supports the listed bases.
Each native base fit also enforces its documented numerical working range.
Zero-weight rows do not affect isotonic maps; every isotonic fit needs positive
weight support. An all-zero-weight sigmoid fit returns probability .5 before
multiclass normalization. Signed weights are outside this convex-fitting API.

Logistic and boosting bases use decision_function responses; all listed naive
Bayes bases and KNN use probabilities. Frozen wrappers follow the fitted
child's available responses. CV base fits discard prior learned counts while
preserving smoothing, prior, category, Bernoulli threshold and complement
normalization controls. Prefit calibration keeps the supplied learned state.
Binary calibration maps the second sorted class only and obtains the first
column by complement. Multiclass fits one-vs-rest maps and normalizes each
row; all-zero map output becomes uniform. Each ensemble member normalizes
before averaging. Sigmoid uses source weighted Bayesian target smoothing
and the source score rescaling at maximum absolute response >=30. A damped
two-variable Newton optimizer replaces source L-BFGS-B while minimizing the
same objective. Independent reference checks certify its gradient and loss.
Isotonic uses the existing weighted PAV implementation with clipped query
extrapolation and binary-target bounds [0,1] to contain arithmetic roundoff.

Multiclass logistic intercepts now have zero mean, removing a numerical
softmax null mode that otherwise introduces arbitrary fold-dependent offsets
into raw calibration scores. Probabilities retain the same softmax model.
The reference suite checks raw calibration/query responses directly against
source and separately records argmax differences at machine-precision ties.

classes_, n_features_in_ and calibrated_classifiers_ expose fitted state.
Each pair contains a polymorphic estimator_ and calibrators_; sigmoid maps
store a_/b_ and isotonic maps store isotonic_model_. Refit replaces all pairs
and clears obsolete fold metadata. Query features must match fit dimensions.
The input estimator and arrays are preserved. There is no decision_function
or predict_log_proba on the source calibrated wrapper. See
example/calibrated_probabilities.f90 and validation/compare_calibrated.py.

## Weighted and streaming classifiers

`gaussian_nb%fit(x,y,sample_weight)` and
`logistic_regression%fit(x,y,sample_weight)` accept an optional real64 weight
vector. Existing unweighted calls retain their signatures. Weights must be
finite, nonnegative and length-matched. Both fits bound each weight by
sqrt(huge(real64))/(16*n_samples); Gaussian NB also bounds cumulative class
mass by sqrt(huge(real64))/16. Additional Gaussian moment/feature-range and
logistic scaled-penalty checks produce explicit diagnostics before unsafe
arithmetic. Logistic requires positive total weight; Gaussian NB preserves
the source's undefined empirical priors at zero total weight. Signed weights,
scalar weight broadcasting and logistic class_weight configuration remain
outside these native interfaces.

Weighted logistic minimizes the weighted binomial/multinomial log loss plus
the source L2 penalty. Its internal mean-loss scaling uses 1/(C*sum(weights));
the weighted Newton system is diagonally equilibrated. Forming the combined
penalty supports tiny C values whose reciprocal alone would overflow when
large weights keep the scaled problem representable. Native solver stopping
and iteration counts differ from sklearn's solvers. All tested fits have an
independently checked normalized gradient of at most 3e-8. With classes of
zero total weight, an unregularized intercept can have only a limiting optimum;
reference validation checks coefficients, probabilities and gradient while
recording the unmatched finite intercept/decision representation separately.

Logistic predict now follows source raw-score classification: the second
binary class is selected for a strictly positive decision value, and multiclass
prediction uses the largest raw logit. This preserves classification when
probabilities round to .5 or a uniform vector. Self-training predict delegates
to its fitted base's predict method, retaining that distinction. Self-training
selection and probability queries require finite base probabilities; undefined
Gaussian responses have a clear diagnostic before confidence comparisons.

Gaussian NB supports incremental fitting:

```fortran
type(gaussian_nb) :: model
model%priors=[.4_dp,.6_dp] ! Optional; order follows sorted classes.
call model%partial_fit(x_first,y_first,classes=[0,1],sample_weight=w_first)
call model%partial_fit(x_next,y_next,sample_weight=w_next)
prob=model%predict_proba(query)
```

The first unfitted partial_fit requires the complete class set; later calls
can omit classes or repeat the same set. Ordering and duplicate declarations
are normalized as in sklearn. New labels or changed feature counts are rejected.
fit always resets accumulated statistics and re-infers classes, retaining
the configured priors. n_features_in_, class_count_, theta_, var_, class_prior_
and epsilon_ expose the fitted state. Counts are real64 sums of weights.

Optional allocated priors is a nonnegative finite vector whose length matches
the sorted classes and whose sum satisfies source np.isclose tolerances
(1e-8 absolute plus 1e-5 relative at one). Accepted priors are retained without
renormalizing. Leave priors unallocated for empirical class frequencies.
Weighted population moments use Chan/Golub/LeVeque updates. As in sklearn
1.6.1, weighted class batches of mass <=1e-8 skip moment updates while still
increasing counts. Smoothing uses unweighted current-batch feature variance,
and streaming subtracts the CURRENT batch epsilon from old variances before
combining and restoring it. Thus nonzero-smoothing streaming results need
not equal one pooled fit; this pinned-source behavior is explicitly tested.

Declared but unseen classes retain zero mass and initial moments. With positive
variances a zero prior has posterior zero and log posterior negative infinity.
Zero empirical total mass or zero variances can yield quiet IEEE NaN
posteriors, as in source; these cases no longer raise the former zero-variance
fit error. Gaussian predict uses joint likelihoods and source first-NaN argmax
behavior, which differs from applying argmax to normalized NaN posteriors.
Infinite tail likelihoods are handled without a log-zero/divide-zero trap.
The package does not emit Python's warning messages for undefined outputs.

CalibratedClassifierCV forwards training weights to non-frozen logistic,
supported naive Bayes and boosting bases in every CV fold and the full-data
refit. KNN retains source calibration-only weighting. Prefit behavior
is unchanged. Calibration requires finite base responses; a zero-total Gaussian
training fit is therefore diagnosed there, while zero-total sigmoid calibration
weights on an already valid base retain their source behavior.

See example/weighted_streaming_classifiers.f90 and
validation/compare_weighted_classifiers.py. A saved synthetic fixture in
validation/fixtures/logistic_tiny_weight_line_search.json preserves a source
Newton-CG line-search stall. Its recovery uses sklearn Newton-Cholesky only
after independent source/native gradients establish the stall, and checks
loss equality with the recovered source solution. Such checks are recorded
separately from ordinary Newton-CG comparisons.


## Independent multioutput estimators

`multi_output_regressor%fit(x,y,estimator,sample_weight)` takes real64
`y(n_samples,n_outputs)`; the classifier takes integer targets of the same
shape. The required estimator is a native concrete base instance. Each column
gets an independently fitted copy; the supplied instance and input arrays are
preserved, including when the template was already fitted. Normal Fortran
assignment makes independent copies of the fitted wrappers. Refit replaces
the output list. `predict(x)` returns a dense matrix with one column per output.
Fitted `estimators_(j)%estimator_` retains its dynamic base type; use SELECT TYPE
to inspect its parameters. Both wrappers expose `n_outputs_` and `n_features_in_`.

Regression accepts the `linear_regression` hierarchy (including ridge, elastic
net and its other native descendants), `sgd_regressor`, `kneighbors_regressor`
and the `decision_tree_regressor` hierarchy (including ExtraTree). Classification accepts `logistic_regression`,
`gaussian_nb`, `categorical_nb`, `sgd_classifier`, `kneighbors_classifier`,
the `decision_tree_classifier` hierarchy (including ExtraTree), and the `multinomial_nb` hierarchy (including
Bernoulli and Complement NB), Perceptron and PassiveAggressiveClassifier.
Regression additionally accepts PassiveAggressiveRegressor. Both wrappers also
accept their MLP and classic/histogram gradient-boosting base types. Other bases
are explicitly rejected. Each base
keeps its existing capabilities, optimization choices and numerical limits.
There is no arbitrary Python-style estimator protocol, parallel backend or
metadata routing. Chain interfaces are described below.

Independent multioutput wrappers also accept `csr_matrix` for fit, partial_fit,
predict, predict_proba and score where the base supplies the corresponding
native sparse operation. Regression supports LinearRegression, Ridge, SGD,
PassiveAggressiveRegressor and MLPRegressor. Classification supports
MultinomialNB, BernoulliNB, ComplementNB, SGDClassifier, Perceptron,
PassiveAggressiveClassifier and MLPClassifier. Existing backend constraints
still apply, including solver choices, weights and availability of partial_fit
or probabilities. Other sparse base combinations are diagnosed. Dense and CSR
calls can be mixed after fitting when the underlying base supports both.
Targets and returned predictions remain dense; the wrappers do not densify
feature matrices. Raw CSR duplicate entries, stored zeros and column order
are passed through to each base, preserving its sparse semantics. This CSR
support applies to the independent wrappers. Chain CSR subsets are described
in their respective interfaces below.

Training weights are supported for LinearRegression, Ridge, SGD, tree and
boosting regression, and logistic, Gaussian/discrete naive Bayes, Perceptron,
SGD, tree and boosting classification, subject to each native base's limits.
PassiveAggressiveClassifier and PassiveAggressiveRegressor support full fit
and streaming but reject training sample weights, as in sklearn 1.6.1.
`partial_fit(x,y,estimator,sample_weight)` supports SGD, MLP and passive
aggressive regression. Classifier `partial_fit(x,y,estimator,classes,sample_weight)`
supports GaussianNB, CategoricalNB, MultinomialNB, BernoulliNB, ComplementNB, SGD, MLP,
Perceptron and PassiveAggressiveClassifier. MLP bases reject sample weights
in sklearn 1.6.1. First updates clone constructor configuration and clear
pretrained state; later calls continue the stored models, so estimator is
optional. Full fit always makes fresh clones, including warm-start bases.
Classifier classes is a `label_set(:)` whose `values` contain each output's
full class set, required by the base on its first streaming call.
The list must cover all outputs; later calls follow the base's class checks.
Averaged SGD classification streaming inherits the base's requirement for
`fit_intercept=.false.`. Feature counts must stay fixed. Matching sklearn 1.6.1,
a later partial_fit can shrink the output list; increasing it is diagnosed.

Classifier `classes_(j)%values` is populated by fit. The pinned source does not
create top-level classes_ in partial_fit; this quirk is preserved. A subsequent
streaming shrink after fit can leave that top-level list stale. Current labels
are available directly in each fitted base or in `predict_proba(x)`, an array
of `multioutput_probability` with per-output `classes(:)` and
`values(n_query,n_classes)`. Different outputs may have different class counts;
there is no padding. Base-defined quiet NaN probabilities remain quiet NaNs.
A base without probabilities (Perceptron, passive aggressive classifiers or
hinge SGD) diagnoses predict_proba.
Classification score is exact subset accuracy: every output in a row must
match; like source, this score has no sample_weight argument.

Regression score is the uniform mean of per-output R2, with optional query
sample weights and force_finite constant-target behavior. A singleton returns
quiet NaN. Effective constant targets are detected explicitly, preventing
weighted-mean reduction roundoff from creating a spurious nonzero variance.
This can differ from the pinned source's floating-point artifact; validation
checks the source R2 translation-invariance identity and records that case.
Underlying CART equal-gain split choices and Complement NB near-tied class
scores can select different equally valid outcomes; the reference suite
certifies these cases explicitly rather than widening ordinary tolerances.

See `example/multioutput.f90` and `validation/compare_multioutput.py`.


## RegressorChain

`regressor_chain%fit(x,y,estimator,sample_weight,splits)` fits one independent
native regressor at each chain position. Real64 targets have shape
`(n_samples,n_outputs)`. The fitted model at position j sees the original
features followed by the first j-1 chain targets. Supported bases are the
same bases as multi_output_regressor, including its linear regression hierarchy,
SGD, passive aggressive, MLP, KNN, tree and boosting regressors. Weights require
a base with native weighted fitting, including LinearRegression, Ridge, SGD,
tree and boosting regressors. Fitted templates and input arrays are preserved.

CSR fit, predict and score support LinearRegression, Ridge, SGDRegressor,
PassiveAggressiveRegressor and MLPRegressor, subject to each base's existing
weight and solver constraints. The wrapper appends chain responses without
densifying original features. An owned canonical copy combines duplicate
coordinates while retaining stored zeros, matching source's LIL augmentation.
Cross-validation selects sparse training/query rows and leaves original CSR
arrays unchanged. Other sparse base combinations are diagnosed.

Default order follows target columns. Set allocatable `order(:)` to a
one-based permutation, or set `random_order=.true.` with nonnegative
`random_state` (default zero) for a permutation matching NumPy RandomState.
These two configuration choices are mutually exclusive. Fitted `order_`
records chain positions; `predict(x)` always restores original target-column
order. Each `estimators_(j)%estimator_` keeps its native dynamic type and
augmented feature count. Refitting replaces models and fitted order; Fortran
assignment deep-copies fitted chains.

Default `cv=0` trains each stage on the observed preceding targets. With
integer `cv>=2`, preceding targets are replaced by out-of-fold predictions
from unshuffled KFold. Alternatively pass `type(index_split) :: splits(:)`
with `cv=0`; one-based test indices must partition every row exactly once.
Training indices are used as supplied, including repeated rows or overlap
with test indices, matching source iterable-split behavior. Bounds, missing
indices and empty used folds are diagnosed. An unused CV specification on a
single-output chain is not evaluated, matching source; integer cv must still
be zero or at least two. There is no partial_fit or general metadata routing.

Full stage fits receive sample_weight. Matching sklearn 1.6.1 with metadata
routing disabled, the separate cross_val_predict fits do not receive those
weights. Each full stage uses all training rows and its already constructed
chain features. Query prediction always chains earlier predictions, even
when fitting used observed targets. `score(x,y,sample_weight)` shares the
multioutput uniform-average R2 implementation, including quiet NaN for a
singleton and force_finite constant-target handling.

The shared SGD core now follows source WeightVector64 lazy L2 scaling,
explicit ordered inner products, the 1e-9 scale-reset threshold and final
materialization. This corrects accumulated decay roundoff exposed by a
weighted cross-validated chain with very large downstream coefficients.
Averaging keeps the existing dense mean update; other base capabilities and
limits remain as documented for those native estimators.

See `example/regressor_chains.f90` and `validation/compare_chains.py`.


For SGD chains the suite independently reconstructs native out-of-fold
feature matrices, checks every generated column against source fold fits
and predictions, and compares full fitted coefficients/counters to source
fits on those identical matrices. Full-chain query predictions and scores
still compare against the ordinary sklearn chain. All comparisons retain
3e-8 tolerance. This separates amplification of tiny feature-rounding
changes from a fitting or routing error: the saved fixture's release
coefficient discrepancy against the unconditioned source chain was about
4.0191e-8, while identical-design source fits reproduced native stages
exactly in the diagnostic probe. Rounding witnesses are recorded separately
from the consistently checked conditioned-stage groups; their presence can
differ by optimization profile. The full checked/release native test runs
were completed before adding these reference-driver witnesses; numerical
production sources were unchanged afterward.


## ClassifierChain

`classifier_chain%fit(x,y,estimator,sample_weight,splits)` accepts dense real64
features and integer `y(n_samples,n_outputs)`. The native base families are
logistic regression, Gaussian/categorical NB, SGD classification, KNN, decision
trees, the multinomial/Bernoulli/Complement NB hierarchy, Perceptron, passive
aggressive classification, MLP, and classic/histogram gradient boosting.
Each stage is fitted
independently on original features plus earlier chain targets/features;
the supplied template and input arrays are preserved. Weights are supported
according to each base's fit capabilities, including categorical NB.
This implements the numerical
behavior of sklearn's metadata-routed weighted full fits; it does not expose
a general metadata-routing framework. Internal CV fits remain unweighted,
as in source. Base parameters, numerical limits and available responses
remain those of the corresponding native estimator.

Set one-based allocatable `order(:)` or `random_order=.true.` and a nonnegative
`random_state` (default zero). Fitted `order_` gives chain positions;
`predict`, `predict_proba` and `decision_function` restore original target
column order. `classes_(j)%values` and `estimators_(j)%estimator_` are in
CHAIN order, matching source. Both feature/output counts are exposed.
Refit replaces all fitted metadata/models. Fortran assignment deep-copies
fitted chains.

`chain_method` selects the feature response: predict (default),
predict_proba, predict_log_proba or decision_function. Alternatively allocate
`character(20) :: chain_methods(:)` with ordered preferences; when allocated
this list takes precedence over chain_method. Fitted `chain_method_` records
the first available method. All supported bases predict labels. Probabilities
are unavailable for Perceptron, passive aggressive classification and unsupported
SGD losses. KNN and histogram boosting lack log probabilities. Decision scores
require logistic/SGD classification, Perceptron, passive aggressive classification
or classic/histogram gradient boosting. Native stable NB log
probabilities are used directly; other available log responses follow source
log(predict_proba), including quiet negative infinity for zero probabilities.

Default `cv=0` fits with observed preceding target values. Integer `cv>=2`
uses unshuffled StratifiedKFold independently at each chain position, with
classes encoded by first appearance, matching source. A minority class may
have fewer rows than the fold count when another class has enough rows;
Python warning messages are not emitted. For probability CV, globally absent
fold classes are padded with zero probability (or the minimum finite real64
log probability), then source's second global class column is selected.
Incomplete decision-function class sets are diagnosed. Full fits always use
all training rows and their already constructed chain features.

Alternatively pass one-based `index_split(:)` with cv=0; test rows must
partition the training set once. Training repeats and overlap are used as
supplied, matching source iterable splits. Used indices must be allocated,
nonempty and within bounds. Unused single-output CV folds are not evaluated.
A chain has no partial_fit interface.

Query features always use the fitted response choice. Positive-class
probabilities/log probabilities select each binary model's highest sorted
class label. `predict_proba(x)` returns that positive-class value per original
target column; `decision_function(x)` returns one binary score per column.
Predict-label chains can handle multiclass and constant-class outputs, but
query probability responses require exactly two classes and query decisions
must be scalar. These checks mirror source's response-shape restrictions.
Probability/log/decision feature methods can therefore fit a multiclass
chain yet fail at query time. Existing base input checks also apply to chain
features. Finite signed log-probability query features are accepted by
MultinomialNB and ComplementNB, for both dense and CSR queries. Cross-validated
training features must still satisfy each base's count constraints; nonfinite
features can also invalidate a later stage. Unsupported responses and these
invalid paths are explicitly diagnosed.

CSR fit, predict, predict_proba, decision_function and score support
MultinomialNB, BernoulliNB, ComplementNB, SGDClassifier, Perceptron,
PassiveAggressiveClassifier and MLPClassifier wherever the selected base
provides the requested response. Sparse augmentation owns canonical storage,
retains stored zeros and selects CV rows without densifying original features.
Ordering, response preferences, class metadata and refit behavior follow the
dense interface. Unsupported sparse heads are diagnosed.

`score(x,y,sample_weight)` uses exact subset accuracy and accepts finite
signed query weights with nonzero total, within the native working range.
For multiple outputs, each of y and predicted labels must have at most two
distinct integer values over the whole matrix, matching source's multilabel
indicator detection (values need not be 0 and 1). Single-output scoring
accepts multiclass labels. Training weights still follow each base's own
validation rules.

See `example/classifier_chains.f90` and
`validation/compare_classifier_chains.py`. The reference suite checks full
chain outputs and also source fits on native CV-feature matrices. It records
equal-gain CART alternatives using exhaustive Gini scans/source stumps, and
Complement NB label alternatives only when source log scores tie within a
scaled 64-machine-epsilon bound. These certified alternatives can propagate
through earlier predicted-label features; ordinary tolerances are unchanged.


## Multiclass reductions

`one_vs_rest_classifier`, `one_vs_one_classifier` and `output_code_classifier`
are exported by `sklearn_multiclass` and the `sklearn` facade. Call
`fit(x,y,estimator,sample_weight)` with dense real64 or CSR features and integer
labels. Each binary head receives a fresh configuration clone of the supplied
native template; fitted template statistics and input arrays are preserved.
Refitting replaces prior heads and metadata; Fortran assignment deep-copies
fitted wrappers.

Supported classifier bases are logistic regression, Gaussian/categorical NB, SGD
classification, KNN, decision trees, multinomial/Bernoulli/Complement NB,
Perceptron, passive-aggressive classification, RidgeClassifier (including
RidgeClassifierCV), LinearSVC and SVC. OVR and OVO also support the native
linear-regression hierarchy (including Ridge), SGD regression, KNN regression
and decision-tree regression. Output-code bases must supply a decision
function or probabilities. Training weights are available with logistic,
Gaussian/categorical/multinomial/Bernoulli/complement NB, SGD classification/
regression, direct LinearRegression/Ridge regression, Perceptron, ridge classification, LinearSVC, SVC, both tree families
(including ExtraTree), and classic/histogram boosting bases. Other bases reject
weights; their existing native limits still apply.
This is explicit native dispatch, without an arbitrary Python estimator,
metadata-routing or general precomputed-kernel protocol.

CSR overloads use the same reduction logic and preserve caller storage without
densifying the feature matrix. Nonconstant sparse heads support multinomial,
Bernoulli and complement NB, SGDClassifier, Perceptron,
PassiveAggressiveClassifier, LinearSVC and SVC. OVR/OVO streaming supports the
first six of these bases. Training weights follow the base API; PA remains
unweighted. Each backend retains its existing sparse restrictions, including
SVC's dense-only precomputed-kernel input. Other dense-only bases are diagnosed
when a nonconstant sparse head would require fitting or querying them.
Constant heads validate CSR structure and shape while accepting nonfinite
stored values, following the source constant predictor.

OVR and OVO also accept CSR regression bases: SGDRegressor and members of the
linear_regression hierarchy whose concrete native implementations supply CSR
fit/predict methods, including LinearRegression and Ridge. Inherited direct-OLS
or direct-Ridge guards continue to reject unsupported descendants instead of
silently fitting the wrong algorithm. SGDRegressor and direct LinearRegression
and Ridge templates support training weights with dense or CSR inputs. Other
members of the linear_regression hierarchy retain these wrappers' existing
unweighted fit restriction. Regression bases do not support wrapper partial_fit or
output-code classification.

Weighted direct OLS/Ridge reductions retain the wrappers' finite-weight checks
and each backend's domain restrictions. Source constant heads may ignore even
invalid weights, and negative-weight sparse Ridge can expose nonfinite child
responses; these anomalies are recorded separately by the source-only probe
rather than treated as ordinary valid weighted fits.

The wrapper forwards duplicate entries and explicit zeros to each native
backend's sparse processing. In particular, raw duplicate Bernoulli entries
can yield undefined probabilities; output-code decoding rejects nonfinite
responses. Dense and CSR arithmetic may choose different labels at numerical
ties, including ComplementNB ties. Dense input methods remain available.

OVR `fit` also accepts an integer matrix of indicator targets. Multiple
columns must collectively contain at most two distinct integers, following
source detection rather than requiring 0/1 values. Use `predict(x)` for label
vectors and `predict_indicator(x)` for multilabel matrices; using the wrong
rank interface is diagnosed. A one-column matrix follows vector semantics.
`classes_` contains sorted labels for vectors or zero-based column numbers
for multilabel targets. `multilabel_`, `n_classes_` and `n_features_in_` expose
fitted metadata. `decision_function(x)` always returns a matrix, including
(n_samples,1) for binary classification. `predict_proba(x)` uses each head's
positive probability, expands one head to [1-p,p], and normalizes rows only
for single-label tasks. The one-class OVR result consequently has two
probability columns despite having one class label, matching sklearn 1.6.1.
Zero or undefined probability mass produces quiet NaNs, including the
source-compatible undefined Gaussian NB posterior path.

OVR prefers decision scores, otherwise positive probabilities or regression
predictions. Binary decision classifiers use threshold zero; other heads use
0.5. A constant head also uses 0.5, reflecting sklearn's constant predictor
estimator tags. Multilabel thresholds follow the first fitted head. Multiclass
OVR ties choose the last class, including source maximum/NaN propagation.

OVO requires at least two classes, fits all sorted class pairs on their own
rows, and maps each pair's labels to 0/1. It combines votes with bounded
confidence corrections: sum/(3*(abs(sum)+1)). Binary decisions return the
second class's column; multiclass decisions return one column per class.
Multiclass ties choose the first class. It provides `predict`,
`decision_function` and `score`, without a probability interface.

OVR and OVO `partial_fit(x,y,estimator,classes,sample_weight)` support Gaussian,
categorical, multinomial, Bernoulli and complement NB, SGD classification,
Perceptron and PassiveAggressiveClassifier. PA streaming accepts unweighted
training, with hinge/squared-hinge losses and its native averaging controls;
fresh PA heads preserve constructor settings and discard prototype fit state.
On the first call supply the global class set;
subsequent sets must match. Empty OVO pairs are skipped, and querying a pair
that has never received rows is diagnosed. Fresh multilabel partial_fit is
unsupported in sklearn 1.6.1; native multilabel streaming requires an initial
fit and nonconstant heads. Initial NB streaming heads copy constructor controls
and discard prototype counts; later batches retain learned state. Multinomial-
family clones preserve scalar/feature-wise smoothing, fixed/empirical priors,
Bernoulli binarization controls and complement normalization.
Constant heads and SGD regression do not support
these streaming calls. Averaged SGD retains its native partial-fit limits.

Output-code classification sets `code_size` (default 1.5) and nonnegative
`random_state` (default zero). It draws the class-by-bit `code_book_` in
row-major order using the legacy NumPy RandomState generator. There are
int(n_classes*code_size) bits, with at least one required. Codes are -1/+1
for decision-function bases and 0/1 for probability bases. Prediction minimizes
squared Euclidean code distance, choosing the first minimum. It offers
`predict` and `score`, without streaming or wrapper probabilities/decisions.
Query responses must be finite and within the checked distance working range.

All wrappers expose `estimators_(:)%estimator_` for trained models. Constant
heads instead set `constant_` and `constant_value_`, leaving estimator_
unallocated. Slots record `n_features_in_`. Scores use accuracy or exact
multilabel subset accuracy and accept finite signed query weights with a
nonzero sum. Training weights retain the underlying base's validation.

The binary Perceptron now stores one positive-class coefficient row and
returns a single decision column, following source; label predictions are
unchanged. Multiclass Perceptron retains one row per class.

See `example/multiclass_reductions.f90` and
`validation/compare_multiclass.py` for usage and source comparisons.


## Voting ensembles

`voting_classifier`, `voting_regressor` and the configuration container
`voting_estimator` are exported by sklearn_ensemble and the sklearn facade.
Fill an array of voting_estimator slots with distinct nonempty names (up to
64 characters) and allocate each active slot's polymorphic `estimator` from
a native base. Set `drop=.true.` to skip a slot, including an unallocated one.
Call `fit(x,y,estimators,sample_weight)`; supplied fitted templates and input
arrays are preserved. Active models are fitted afresh on all rows, even when
their voting weight is zero. Refit replaces all models; Fortran assignment
deep-copies fitted ensembles. Python constructor parameter names and names
containing a double underscore are rejected as estimator names.

Supported classifier families are logistic regression, Gaussian NB, SGD
classification, KNN, decision trees, multinomial/Bernoulli/Complement NB,
Perceptron, passive-aggressive classification, RidgeClassifier (including
RidgeClassifierCV), LinearSVC, SVC and DummyClassifier. Regressor families
are the native linear-regression hierarchy (OLS, Ridge, ElasticNet, Lasso
and its native descendants), SGD regression, KNN regression, decision trees,
passive-aggressive regression, KernelRidge and DummyRegressor. Every base
retains its existing native controls, numerical limitations and responses.
Training weights are accepted by logistic, Gaussian NB, SGD classification,
ridge classification, LinearSVC, SVC, SGD regression and tree bases (including ExtraTree); all active bases
must support them. Dropped bases are not fitted or capability checked.

Classifier `voting='hard'` (default) combines encoded class predictions;
`voting='soft'` averages probabilities. Labels are sorted and encoded as
0..K-1 before base fitting, and restored to original labels for `predict`.
Fitted `classes_`, `n_features_in_`, `active_indices_` (one-based configured
slot numbers), and `estimators_(:)%name/estimator` expose fitted metadata.
Regressor metadata follows the same active-slot layout without classes_.
The native named slots replace Python's named_estimators_ dictionary.

Allocate optional `weights(:)` with one finite value per CONFIGURED slot,
including dropped slots; otherwise all active weights equal one. Signed
voting weights are supported. Soft voting and regression require a nonzero
sum of active weights when predicting. Hard voting allows a zero sum and
all-zero weights. Hard ties choose the first encoded bin; its bincount ends
at the highest label actually predicted in that row, preserving source
behavior even with negative weights. Soft ties choose the first maximum,
including source first-NaN argmax behavior. Undefined Gaussian NB posterior
probabilities remain quiet NaNs in the average.

Classifier `transform(x)` returns real64 encoded labels with hard voting,
or horizontally concatenated per-base probabilities with soft voting.
These are encoded labels, not original integer labels. For soft voting,
`transform_proba(x)` returns (n_active_estimators,n_samples,n_classes),
matching the source unflattened shape. The default flatten_transform is true;
when false, use transform_proba rather than the rank-two transform interface.
Regressor transform returns (n_samples,n_active_estimators) predictions.
Transforms exclude dropped slots and ignore voting weights. Both types offer
rank-two `fit_transform(x,y,estimators,sample_weight)` convenience functions.

`predict_proba` and transform_proba require soft voting and probability
support from every active base. Fitting a soft ensemble with a hard-only
base succeeds; querying its probabilities then fails, as in source. There
is no partial_fit or decision_function interface. The APIs accept dense
single-output targets; sparse inputs, arbitrary Python estimators, general
metadata routing, job scheduling, feature-name generation and persistence
are outside this translation.

`score(x,y,sample_weight)` computes accuracy or source force-finite R2.
Query weights may be finite and signed with nonzero sum. A singleton R2
query returns quiet NaN, as in sklearn; warning messages are not emitted.
See example/voting_ensembles.f90 and validation/compare_voting.py.


## Permutation importance

`sklearn_inspection` and the sklearn facade export
`permutation_importance(x,scorer,n_repeats,random_state,sample_weight,max_samples)`.
It returns permutation_importance_result with source-shaped fields:
`importances(n_features,n_repeats)`, `importances_mean(n_features)` and
`importances_std(n_features)`, using population standard deviation.
The result container is not an additional estimator type.

The native scoring interface replaces Python estimator/scorer dispatch with
an explicit Fortran callback. A scalar callback has this interface:

```fortran
function scorer(features,rows,sample_weight) result(value)
  use sklearn, only: dp
  real(dp), intent(in) :: features(:,:)
  integer, intent(in) :: rows(:)
  real(dp), intent(in), optional :: sample_weight(:)
  real(dp) :: value
end function
```

The callback captures a fitted estimator and targets through host or module
association. Use original targets indexed by the one-based `rows`, e.g.
`model%score(features,y(rows))`; optional scoring weights have already been
subset to the same rows. This works with any native estimator and scalar,
multiple-output, classification, regression or unsupervised scoring contract
that the callback implements. There is no automatic default score or Python
scorer-name registry. The algorithm never fits an estimator. Callback side
effects remain the caller's responsibility.

`permutation_importance_multi` takes a callback with identical arguments
returning an allocated, nonempty real64 vector, of fixed length across calls.
It returns an allocated result array in that vector's metric order. Scoring
is called once per perturbed matrix for all metrics together; the callback
can reuse model predictions. Abstract interfaces permutation_score and
permutation_scores are public for explicit procedure declarations.

Defaults are n_repeats=5 and random_state=0, with at least one repeat and a
nonnegative default-integer seed required. The legacy NumPy-compatible RNG
first draws a shared worker seed, then resets it for every feature. Each
feature consequently uses the same row subset and shuffle sequence.
Subsampling follows sklearn's tracking-selection, permutation or reservoir
algorithm as appropriate. Row-shuffling indices and the permuted column both
persist across repeats, matching source cumulative shuffles.

Omit max_samples for all rows. An integer (default or int64 kind) selects
1..n_samples rows; a real32/real64 fraction in (0,1] is multiplied by the row
count and truncated. Thus integer 1 means one row, while real 1.0 means all
rows. Real32 fractions are promoted to real64 before multiplication, matching
a supported Python float constructed from the same represented value. For
example, at ten rows, .7 (real32) selects six while .7_dp selects seven.
A small valid fraction may round to zero: source allows this, and the
callback then receives empty feature/row/weight arrays. The callback decides
whether such a score is meaningful.

The baseline always uses ALL original rows, even when permutation scoring
uses a subset. Importance is baseline minus permuted score; constant-column
importance can therefore reflect the change of evaluation rows. Features
and supplied weights are preserved, and each feature works on a fresh copy.
Finite signed sample weights are forwarded unchanged; the callback chooses
its normalization and any nonzero-total requirements. Features may contain
NaNs, but not infinities; the scorer decides how to handle missing data.

NaN/infinite scores and overflowing score differences follow quiet IEEE
source reduction behavior. Matching infinities subtract to NaN, and summary
means/deviations propagate nonfinite values. No Python warnings are emitted.
The implementation is dense, sequential and real64. Sparse/pandas paths,
Python metadata routing and joblib execution are outside this interface.
See example/permutation_importance.f90 and validation/compare_inspection.py.


## Partial dependence and individual conditional expectation

`partial_dependence(x,features,predictor,percentiles,grid_resolution,
categorical_features,kind,sample_weight,method,recursion)` retains the callback
interface exported by sklearn_inspection, sklearn_partial_dependence and the
sklearn facade. Its default auto method uses brute prediction averaging when
no recursion callback is supplied. No estimator is fitted by this algorithm.

Histogram boosting overloads use `partial_dependence(estimator,x,features,...)`
with the same grid/kind/weight controls, plus `method` and `response_method`.
Regressors require response_method='auto'. Classifiers accept 'auto',
'predict_proba' and 'decision_function'. For brute evaluation, auto chooses
probabilities; binary output selects the highest sorted class, including the
source one-class convention. Multiclass output retains all class columns.

For histogram average results, method='auto' chooses recursion unless inspection
sample weights are supplied. Individual/both requests choose brute; explicit
recursion rejects those kinds and inspection weights. Recursion classifier
responses require auto or decision_function. Brute method='brute' uses the
estimator's ordinary predictions and supports explicit fitting weights.

Recursive averages sum already-shrunk leaf values and omit the fitted intercept,
as in sklearn 1.6.1. They use raw margins/link contributions for classification
and Poisson/Gamma regression. Non-target splits visit both branches with training
row-count proportions; target splits follow their grid value. Grid NaNs go
right in this recursive numeric comparison, independently of the fitted
prediction-time missing direction. Categorical splits in recursion also
use the stored numeric threshold, following sklearn 1.6.1. Brute evaluation
uses ordinary encoded prediction. Duplicate target indices use their first
grid column for recursion; brute substitution uses the last column.

`estimator%compute_partial_dependence_recursion(grid,target_features)` evaluates
an explicit real64 grid with one-based target indices and returns
(n_trees_per_iteration,n_grid_rows). Empty target sets average every branch.
The tree method `compute_partial_dependence(grid,target_features,out)` adds its
contribution into an existing output vector. Explicit fit sample weights,
including all-ones vectors, prohibit histogram recursion. This source flag
persists after unweighted refits and estimator assignment; constructing a new
estimator resets it. Implicit class balancing alone does not set that flag.

Callback users may supply `recursion=` with interface `dependence_recursion`:
input `grid(:,:)`, integer `target_features(:)`, and an allocated result of
shape (n_outputs,n_grid_rows). Auto invokes it once for the full Cartesian grid
when eligible. The `dependence_recursion` interface is exported with the other
inspection helpers. Without it, explicit recursion is rejected.

The predictor is a Fortran callback with this interface:

```fortran
function predictor(features) result(values)
  use sklearn, only: dp
  real(dp), intent(in) :: features(:,:)
  real(dp), allocatable :: values(:,:)
end function
```

Capture a fitted estimator through host/module association. Return a matrix
(n_samples,n_outputs) with an allocated, nonempty output axis and a constant
output count across calls. A regression predict vector can be reshaped to
(n_samples,1); multiple-output regression and multiclass probabilities or
decisions retain their columns. For sklearn-compatible binary probabilities,
select the highest sorted class's probability column; binary decisions use
one column. Response selection belongs to the callback, so its numeric meaning
is explicit. Callback side effects remain the caller's responsibility.

`features(:)` contains one-based original feature indices, in axis order.
For brute evaluation, each Cartesian grid point replaces those columns for
every original row, then calls the predictor once. Other columns and the original input are
preserved. Repeated feature indices are accepted; the last substitution wins,
as in source. The result container exposes:

- grid_values(j)%values: a ragged numeric vector for each selected feature;
- average(n_outputs,n_grid_points), when kind is average or both;
- individual(n_outputs,n_samples,n_grid_points), when kind is individual or both.

Default kind is average. Unrequested result fields remain unallocated. The
last selected axis varies fastest in the flattened grid-point dimension.
For two axes of lengths a and b, index (i,j) maps to (i-1)*b+j. This fixed-rank
representation replaces Python arrays with a variable number of grid axes.
Result assignment deep-copies all axes and response arrays.

Default grid_resolution is 100 and must exceed one. Numeric features use
sorted unique values when their count is STRICTLY less than grid_resolution;
otherwise an evenly spaced grid spans the two empirical percentiles.
Percentiles default to [.05,.95]; supply two finite, increasing real64 values
in [0,1]. The interpolation follows SciPy mquantiles with alphap=betap=.4,
matching sklearn 1.6.1. Source's default allclose threshold rejects numerical
percentile ranges that are too close to form a grid.

Categorical features always use all sorted unique values. Supply a logical
mask over all original columns or a default-integer or int64 list of one-based
categorical indices. Entries not among the selected features are ignored.
Numeric categories and NaNs are supported; strings, pandas, sparse arrays
and masked-array metadata are outside this dense real64 interface.

Callback feature matrices allow NaNs and reject infinities. Histogram overloads
also accept infinities, following their estimator's feature contract.
Missing values are retained
in unique axes; source percentile calculations can produce all-NaN grid axes.
The predictor decides whether it can evaluate those points. Sample weights
must be finite with a nonzero sum; signed weights are supported. They affect
averaged responses and leave individual curves unchanged. Even individual-
only evaluation validates this averaging requirement, following source.
Quiet IEEE arithmetic handles nonfinite predictions, including zero-weight
infinite responses and mixed infinities. Python warnings are not emitted.

Sklearn 1.6.1 has a binary-response reshape failure when the grid contains
two points, or when the background has two rows. Native callbacks and histogram overloads have an
explicit output dimension and retain the complete mathematical curve in
these cases. Validation records the source failure and checks the native
means/individual curves against the predictions actually produced by source
at every grid point. These are labeled source_binary_shape_identity rather
than ordinary public-API comparisons.

See example/partial_dependence.f90 and
validation/compare_partial_dependence.py. The helper axis/result containers
are not additional estimator types.


## Weighted CART and standalone ExtraTrees

`extra_tree_classifier` and `extra_tree_regressor` are the scikit-learn
ExtraTreeClassifier/ExtraTreeRegressor counterparts. They expose the inherited
single-tree controls and methods: `fit`, `predict`, `apply`, `score`,
`get_depth`, `get_n_leaves`, classifier `predict_proba`, and learned
`nodes_`, `feature_importances_`, `n_features_in_` and `max_features_`.
The classifier supports Gini, entropy and log-loss. Regression accepts
`criterion='squared_error'` (default), `'friedman_mse'`, `'poisson'` or
`'absolute_error'`.
Friedman uses its source-specific improvement scale for min_impurity_decrease.
Poisson requires nonnegative targets with a strictly positive raw target sum,
and rejects candidate children whose weighted target sum is at most ten
machine epsilons. Poisson node impurity is half the mean deviance.
The regression criterion is also available through search parameter grids. With configured `max_features=0`, ExtraTree classification uses
floor(sqrt(n_features)), while ExtraTree regression uses all features. Positive
integer feature counts override these defaults. These single estimators are
separate from the existing `extra_trees_classifier`/`extra_trees_regressor`
ensembles.

Both decision trees and ExtraTrees accept optional `sample_weight` in `fit`
and `score`. Weights must be finite and have one entry per row. Zero fitting
weights remove rows from node cardinalities, including min_samples_leaf tests;
`weighted_n_samples` stores weight mass separately. Signed fitting weights
follow sklearn's child-mass and impurity rules. Degenerate total masses can
produce NaN/Inf responses and importances, as in sklearn; prediction preserves
those values. Regression score rejects nonfinite predictions or targets;
singleton R2 returns quiet NaN. Score weight sums must be nonzero when an
average is required.

Decision trees and standalone ExtraTrees use float32 feature
geometry, the observed zero split tolerance of the installed sklearn 1.6.1
binary, and seeded legacy NumPy /
xorshift feature selection. Dense training features may include NaNs for
classification and squared-error, Friedman-MSE or Poisson regression, with best
or randomized splitting, including standalone ExtraTrees. Other feature values
must be finite and within float32 range. Best splitting searches missing-right
then missing-left and a missing-only separation; randomized splitting draws a
missing direction from the same local RNG. Learned routing also applies to
queries. When the fitted feature has no recognized missing values, queries use
the larger active-row child, with ties going right. Absolute-error regression
rejects missing training/query values. Infinities and float32 overflow reject.

The pinned reference's `_any_isnan_axis0` marks at most one previously unmarked
NaN feature per row. This version-specific mask and partition ordering are
preserved, including possible NaN thresholds in unmarked columns. Finite
queries go right at a NaN threshold. Poisson child deviance retains the
reference's unshifted sample slices before missing-left rows are moved.
`decision_path` continues to send query NaNs right independently of learned
`apply` routing. Forest training restrictions are described in their sections.
Sparse input remains outside the standalone tree interface. Native max_depth=0 retains its existing root-only
meaning; sklearn requires a positive depth.

Allocate integer `monotonic_cst(:)` on a standalone decision tree or ExtraTree
to constrain each input feature: 1 increases, -1 decreases and 0 leaves that
feature unconstrained. Leave the vector unallocated for source None. Its
length must equal the feature count. For example,
`model%monotonic_cst=[1,-1,0]` increases predictions with the first feature and
decreases them with the second. Binary classification constrains the
probability of the last sorted class, internally reversing signs for the
first-class probability. Fitting preserves the supplied control vector.

Constraints support all standalone regression/classification criteria,
best/random splitting, depth-first and best-first growth, weighted/fractional
leaf controls and cost-complexity pruning. Candidate child predictions must
satisfy the feature direction and inherited bounds. Child bounds use source
mean/probability or weighted-median midpoints; fitted node predictions are
clipped to those bounds. An allocated vector, even all zeros, rejects multiple
outputs, multiclass classification, and NaNs in training or query features.
Forest-level controls and their input-validation differences are described below.

Two degenerate reference cases have explicit native safety contracts. A
one-class classifier stores its single probability slot without writing a
second slot; sklearn 1.6.1 can corrupt its heap during constrained one-class
pruning/refits. Empty-active-weight absolute-error leaves retain quiet NaNs
instead of reproducing the reference's uninitialized median-queue reads.
These root contracts are checked independently and excluded from claims of
numerical source parity. Isolated reference probes record the observed failures.

### Standalone classification class weights

`decision_tree_classifier` and `extra_tree_classifier` accept
`class_weight='balanced'` or the default `'none'`. Balanced frequencies use
the original target labels and all training rows, independently of supplied
sample weights. Set allocated `class_weight_values` of type `class_weight_map`
for a single-output dictionary. Its `labels(:)` and `weights(:)` arrays specify
keys and values; omitted labels default to one under the shared class-weight
helper's source rules. For multiple outputs, allocate
`class_weight_values_multi(:)`, one map per target column. Column factors
multiply by row before optional sample weights are applied.

Scalar/per-output maps cannot coexist or accompany balanced mode. Multioutput
fits require per-output maps. Source rejects a nonempty map list for one output;
a zero-length `class_weight_values_multi` represents its accepted empty list.
Maps and presets survive refits, owned copies and pruning-path fits; original
labels remain in class metadata. Regression trees have no class-weight control.

Supplied sample weights must remain finite. Expanded class factors follow
source IEEE behavior, including zero/signed maps, NaN/infinite values and
overflowing products. They can produce nonfinite node statistics, predictions
and importances; direct nonfinite sample weights still reject before expansion.
Forest components use their already-expanded forest weights and do not apply
these standalone controls a second time.

DecisionTree fitting without sample or class weights uses unit weights in the same source-based
kernel. This replaces the former real64/native RNG path and also changes the
underlying trees in existing unweighted ensembles. Zero-gain splits allow a
later split to learn XOR. Regression uses source-style mutable feature ordering
and forward/reverse incremental target sums. Floating-point ties can still
produce platform-dependent optimal splits. Forest regression criterion and weighting controls are documented below.

Voting, independent multioutput estimators, regressor/classifier chains, and
multiclass reductions accept ExtraTree bases through their decision-tree
interfaces and forward training weights to both tree families. Tree streaming
(`partial_fit`) remains unavailable. The new internal `sklearn_ieee_math`
module handles quiet nonfinite arithmetic in weighted trees and composite
reductions; it adds no public estimator or external runtime dependency.

### Joint regression targets

`decision_tree_regressor` and `extra_tree_regressor` accept a real64 target
matrix `(n_samples,n_outputs)` through the same `fit` generic. All four criteria
use one shared tree and combine output statistics when selecting splits.
Sample weights, best-first leaf budgets, minimum impurity decrease, feature
selection and cost-complexity pruning apply to that shared tree.
Poisson checks child target sums separately for every output.

```fortran
type(decision_tree_regressor) :: model
real(dp), allocatable :: prediction(:,:)
call model%fit(x,y_matrix,sample_weight=weights)
prediction=model%predict_multi(x_query)
print *, model%n_outputs_
```

`predict_multi` always returns a matrix; use it for joint fits because Fortran
function result rank is fixed. The retained `predict` returns a vector for
single-output fits and rejects joint fits. `score(x,y_matrix,sample_weight)`
returns uniform-average R2, and `cost_complexity_pruning_path` accepts either
target rank. `apply` and `decision_path` describe the shared partition for all
outputs. Each regression node owns its output vector in `nodes_(i)%values`;
the retained scalar `value` mirrors the first output at fitting time.

`n_outputs_` resets on refitting, including a subsequent vector-target fit.
Matrix prediction on a single-output fit agrees with the vector prediction.
See `example/joint_tree_regression.f90`. Joint regression forests are described below.

### Joint regression forests and out-of-bag estimates

`random_forest_regressor` and `extra_trees_regressor` accept vector or matrix
targets through `fit(x,y,sample_weight)`. Matrix targets use shared component
trees for squared error, Friedman MSE, absolute error and Poisson criteria.
`predict_multi(x)` returns `(n_query,n_outputs_)`; retained vector `predict(x)`
requires one fitted output. Matrix `score(x,y,sample_weight)` uses uniform-average
R2. `apply` and `decision_path` retain their per-tree shared partitions.

```fortran
type(extra_trees_regressor) :: forest
real(dp), allocatable :: predicted(:,:)
integer, allocatable :: samples(:,:)
forest%n_estimators=100
forest%random_state=7
call forest%set_bootstrap(.true.)
forest%oob_score=.true.
call forest%fit(x,y_matrix,sample_weight=weights)
predicted=forest%predict_multi(x_query)
samples=forest%estimators_samples()
print *, forest%oob_score_
```

Random forests default to bootstrap sampling; ExtraTrees default to no
bootstrap. Use `set_bootstrap` to configure ExtraTrees explicitly: assigning
`extra%bootstrap=.true.` alone retains the historical default-reset behavior
on fitting. `max_samples=0` selects the full training count; positive integers
select the bootstrap draw count. Nonzero `max_samples` and OOB scoring require
bootstrap. Fractional draw counts and callable OOB scorers remain
outside this interface.

`estimators_samples()` returns an owned integer matrix `(n_draws,n_trees)` of
one-based training indices, regenerated from component seeds. With bootstrap
disabled, each column contains the ordered training indices.
OOB prediction averages only trees that did not sample a row. A row with no
OOB trees has a zero prediction, matching sklearn's warning-path result;
`oob_counts_` exposes that coverage. `oob_prediction_` stores one-output
predictions (including a one-column target fit), while
`oob_prediction_multi_` stores multiple outputs. OOB R2 uses uniform output
averaging and ignores fitting sample weights, as sklearn does. Output metadata
resets on refitting. OOB attributes retain their most recently computed values
until a later fit recomputes them, as described under warm-start forests below.
See `example/joint_forest_regression.f90`.

### Joint classification targets

`decision_tree_classifier` and `extra_tree_classifier` accept integer target
matrices `(n_samples,n_outputs)` through `fit`. Gini, entropy and log-loss
criteria choose one shared partition using output-averaged impurity. Weights,
feature selection, leaf budgets, impurity thresholds and pruning retain their
single-tree controls.

```fortran
type(decision_tree_classifier) :: model
type(tree_probability), allocatable :: probabilities(:)
integer, allocatable :: predicted(:,:)
call model%fit(x,y_matrix,sample_weight=weights)
predicted=model%predict_multi(x_query)
probabilities=model%predict_proba_multi(x_query)
```

`classes_multi_(k)%values` contains the sorted labels for output k;
`n_classes_(k)` records its width. Each `probabilities(k)%values` owns a matrix
of shape `(n_query,n_classes_(k))`, so constant and differently sized class sets
retain their natural widths. `classes_` retains the first output's labels for
compatibility. `n_outputs_`, class metadata and probability storage reset when
refitting, including a later vector-target fit. Matrix prediction helpers also
accept single-output fitted models.

`predict` and `predict_proba` retain their vector-target result ranks and reject
joint fits; use the explicit matrix/ragged helpers for those fits.
`cost_complexity_pruning_path` accepts either target rank. Matrix `score` follows
Source accuracy semantics: multilabel indicators use exact row matching, while
multiclass-multioutput targets are rejected by the classification metric even
though fitting and prediction support them. Fitted joint-classification nodes
store concatenated per-output probabilities in `nodes_(i)%values`; output class
widths define its segments. Joint classification forests are described below.
See `example/joint_tree_classification.f90`.


### Joint classification forests and OOB estimates

`random_forest_classifier` and `extra_trees_classifier` accept integer target
matrices through `fit(x,y,sample_weight)`. Gini, entropy and log-loss choose
shared component-tree partitions across outputs. Use `predict_multi(x)` for
matrix labels and `predict_proba_multi(x)` / `predict_log_proba_multi(x)` for
owned arrays of `tree_probability`, with each output's matrix in `%values`.
`classes_multi_(k)%values` and `n_classes_multi_(k)` describe the sorted class
labels and probability width. The retained `classes_` and scalar `n_classes_`
describe the first output; `n_outputs_` records the fitted output count.
Vector `predict` and matrix `predict_proba` retain their single-output interfaces
and reject joint fits. The multioutput helpers also work on single-output fits.

```fortran
type(random_forest_classifier) :: forest
type(tree_probability), allocatable :: probabilities(:)
forest%n_estimators=100
forest%random_state=7
forest%class_weight='balanced_subsample'
forest%oob_score=.true.
call forest%fit(x,y_indicator,sample_weight=weights)
probabilities=forest%predict_proba_multi(x_query)
print *, forest%score(x,y_indicator), forest%oob_score_
```

Class-weight presets apply to every output and multiply their factors, then
multiply any fitting sample weights. `class_weight_values_multi(:)` accepts one
`class_weight_map` per output, matching sklearn's list of dictionaries. Retained
scalar `class_weight_values` is for a single output. Maps and presets cannot be
combined. Class sets include labels present only in zero-weight rows.

Bootstrap configuration and `estimators_samples()` follow the regression-forest
conventions above: random forests default to bootstrap, ExtraTrees defaults to
no bootstrap, and explicit ExtraTrees configuration uses `set_bootstrap`.
Enable `oob_score` for OOB class-probability averages and accuracy. Single-output
fits expose `oob_decision_function_(:,:)`; joint fits expose
`oob_decision_function_multi_(k)%values`. These per-output matrices adapt
sklearn's three-dimensional OOB array. `oob_counts_` records coverage; uncovered
rows have zero probabilities, so argmax chooses the first class. OOB accuracy
ignores fitting weights and requires exact row agreement for multiple outputs.

Following sklearn 1.6.1, joint OOB scoring rejects multiclass-multioutput targets
and unequal per-output class widths. Ordinary joint fit/predict can still use
ragged class sets. Matrix `score` delegates the classification metric: indicator
targets use subset accuracy, while unsupported multiclass-multioutput scoring
raises a controlled error. Refits reset class metadata; OOB arrays retain the
last computed estimates until OOB is recomputed.
Sparse input, fractional draw/feature counts,
callable OOB scores and joint meta-estimator adapters remain outside this subset.
See `example/joint_forest_classification.f90`.

### Warm-start random forests and ExtraTrees

All four forest types accept `warm_start=.true.`. Increasing `n_estimators`
retains existing fitted trees and appends new trees. With an integer
`random_state`, the RNG skips one seed draw for every retained tree, matching
sklearn's staged-growth contract. If training data and controls stay fixed,
staged growth agrees with a one-shot fit. Updating tree controls, the seed,
sample weights, class weights or training rows affects newly fitted trees;
existing trees retain their learned values and settings. Setting `warm_start`
to false requests an entirely new ensemble, and permits reducing its size.
Decreasing the requested count while reusing trees is an error.

```fortran
forest%warm_start=.true.
forest%random_state=7
forest%n_estimators=20
call forest%fit(x,y)
forest%n_estimators=100
call forest%fit(x,y)
```

A warm fit with an unchanged tree count validates inputs and updates forest
metadata, but does not train trees. OOB is recomputed over the whole ensemble
when OOB is enabled and trees were added, or when no OOB estimate exists yet.
Otherwise cached OOB predictions, coverage and score persist, even when OOB
is disabled or a later fit resets the trees. They can therefore describe an
earlier dataset or ensemble. This corrects the earlier native behavior that
cleared OOB attributes on non-OOB refits. Bootstrap-index access uses current
training-row and draw counts with each retained tree's stored seed, as sklearn
does. Matrix output and OOB storage keep their explicit native rank adapters.

Feature width and output count must remain unchanged while reusing trees;
the native adapter rejects heterogeneous geometry early. Changes in class
labels and compatible class widths use sklearn's positional probability
aggregation, including broadcasting retained one-class trees. Incompatible
class-probability widths produce a controlled error. Warm fitting grows the
ensemble while preserving existing trees.
GridSearchCV and non-prefit SelectFromModel clear learned forest state when
cloning a template, while preserving warm-start and other parameters. Prefit
selection retains the supplied fitted forest. Search accepts logical
`warm_start`, `bootstrap` and `oob_score` parameters for both forest families.
`reset_forest_fit(model)` exposes the native unfitted-clone reset for adapters.
See `example/warm_start_forests.f90`.

## BaggingClassifier and BaggingRegressor

`bagging_classifier` and `bagging_regressor` are available from `sklearn`,
`sklearn_ensemble`, and `sklearn_bagging`. Call
`fit(x,y,estimator,sample_weight)` with an optional native base template;
omitting it selects the corresponding DecisionTree. Classification targets
are integer label vectors; regression targets are real64 vectors. The fitted
template and supplied arrays are copied/preserved. `predict`, classifier
`predict_proba`, and weighted `score` expose the combined model.

Controls are `n_estimators=10`, nonnegative `random_state=0`, `bootstrap=.true.`,
`bootstrap_features=.false.`, `warm_start=.false.` and `oob_score=.false.`.
Configure integer `max_samples`/`max_features`, or their real64
`max_samples_fraction`/`max_features_fraction` counterparts. Zero means unset;
when neither count nor fraction is set the whole population is used. A count
and fraction cannot both be set for an axis. Positive fractions truncate to an
integer row count; feature counts clamp to at least one, as in source. A tiny
positive row fraction can select zero rows; whether that fit is defined depends
on the base. Counts may not exceed the population even with replacement.
Sampling with/without replacement follows sklearn's RandomState draws,
tracking/permutation/reservoir switching and feature-before-row draw order.
The base seed is derived independently from each member seed.

Supported bases match the native voting families: logistic regression,
Gaussian NB, SGD classification, KNN, decision/Extra trees, multinomial,
Bernoulli and Complement NB, perceptron, passive-aggressive classification,
ridge classification, LinearSVC, SVC and DummyClassifier; and the linear
regression hierarchy, SGD regression, KNN, decision/Extra trees, KernelRidge,
and DummyRegressor. Each base retains its native numerical conventions and
supported options. If the native base supports weighted fit, bagging trains on
all rows with bootstrap multiplicities (or a subsampling mask) multiplied by
optional finite fitting weights. Bagging also provides a weighted least-squares adapter for exact
`linear_regression` and `ridge` bases, using the full original row count for
centering and numerical rank decisions. This adapter accepts nonnegative
weights; the public standalone base fit signatures are unchanged. Other bases
train on sampled rows; explicit fit weights are rejected for those bases. This is the native capability
boundary, including bases whose Python counterpart additionally accepts
weights. The resulting sampled-row fit can have different learned class
metadata or smoothing from a source weighted fit. Sparse data, arbitrary
Python-style estimator protocols, metadata routing, parallel jobs, decision
functions and log-probability aggregation are outside this initial API.

Fitted `estimator_` stores the copied template. `estimators_(j)%estimator`
contains each fitted dynamic model. `estimators_features_(j)%values` and
`estimators_samples_(j)%values` hold actual one-based draws, including repeats;
`seeds_`, `n_estimators_`, `n_features_in_`, `max_samples_` and `max_features_`
record the fit. Classifiers add sorted `classes_` and `n_classes_`. Per-member
class probabilities are aligned to global classes; bases without probability
methods contribute hard votes. Native decision trees retain their depth limit
of 100 when the source default is unbounded. Fit inputs must be finite. NaN
queries are forwarded to bases that support them; infinities are rejected.

Warm starts append new fitted members and skip prior ensemble seed draws.
An unchanged count preserves the ensemble; reducing the count is rejected.
Feature width and classification labels must stay fixed during warm starts.
Stored sampling records always describe every actual fitted member. In
sklearn 1.6.1, `estimators_samples_` after warm start exposes only the latest
batch, because its generator uses the latest seeds. Native records preserve
all fitted draws; validation identifies this source property discrepancy.
Sampling records also retain original draws when later warm-start controls
change, rather than regenerating them from the latest configuration.

OOB scoring requires bootstrap and forbids warm start. Classifiers expose
`oob_decision_function_` and `oob_score_`; uncovered rows have NaN probabilities
but participate in accuracy through the first encoded class, as in sklearn.
Regressors expose `oob_prediction_` and `oob_score_`; uncovered rows retain zero
predictions for R2. OOB scores are unweighted. The source classifier OOB
implementation directly adds local probability arrays without class
alignment: a single local class broadcasts across global classes, while other
incompatible class widths fail. This source behavior is retained and the
incompatible-width case is diagnosed explicitly. Regression scoring rejects
nonfinite predictions/targets and returns NaN for a singleton. Refit without
OOB deallocates old OOB response arrays; consult the arrays' allocation status
before using the scalar OOB score.


## StackingClassifier and StackingRegressor

`stacking_classifier`, `stacking_regressor` and the named `stacking_estimator`
container are available from `sklearn`, `sklearn_ensemble` and
`sklearn_stacking`. The container is the same native type as voting_estimator,
with `name`, allocatable polymorphic `estimator`, and `drop` components.
Call `fit(x,y,estimators,final_estimator,sample_weight,splits)`; the final
estimator, weights and explicit index_split arrays are optional. Targets are
integer label vectors for classification and real64 vectors for regression.
Input arrays and supplied estimator templates are preserved.

By default, `cv=5` uses nonshuffled StratifiedKFold for classification and
KFold for regression. Classification allocation follows source first-appearance
label ordering and permits minority counts below cv when not every class is
too small. Supplied one-based splits must have nonempty, bounded train/test
indices and test sets that partition every row exactly once. Explicit train
order, test order and repeated training indices are retained; train/test
overlap is permitted as in source's iterable split protocol. `prefit=.true.`
uses copied fitted base states and their full training responses instead of CV;
it cannot be combined with explicit splits. Prefit bases retain their original
label responses, including when stacking encodes the final classifier targets.

Full fitted bases are used by `transform` and prediction. Separate fold fits
produce the out-of-fold design used to train the final estimator. Classifier
`stack_method='auto'` prefers predict_proba, then decision_function, then predict;
these three names can also be requested explicitly. Binary probability stacks
drop their first column. Multiclass probability and decision columns are kept;
missing fold probability classes are padded with zero, and source's unsupported
imbalanced decision-fold cases are diagnosed. `passthrough=.true.` appends the
original features after the base responses. Regressors stack scalar predictions.
`fit_transform` returns the full fitted-base transform, not the OOF design.

The default final classifier is native LogisticRegression with C=1, Newton
optimization, tolerance 1e-10 and at most 500 iterations. The default final
regressor is RidgeCV with leave-one-out selection over [.1,1,10]. The existing
`ridge_cv` type now uses LOO/GCV when `cv=0`; its historical standalone default
remains five-fold selection. Positive finite LOO alphas are required. LOO
weights are supported through the native ensemble dispatch; the standalone
inherited fit signature remains unweighted. GCV reports selected `alpha_`,
`best_score_` and per-candidate `cv_scores_`, including quiet singleton NaNs.

Supported base/final families are the explicit native voting/bagging dispatch
families for the appropriate target kind. Weights require native weighted fit
support; exact OLS/Ridge use the shared weighted SVD adapter, and LOO RidgeCV
supports weighted selection. In prefit mode only the final estimator is fitted,
so its weight capability is checked independently of the bases. Tree fits use
the weighted float32/xorshift builder with implicit unit weights when weights
are omitted, matching source split geometry and random feature ordering.
Existing base optimization choices and floating-point tie conventions apply.

Learned fields include `estimators_` (active named fitted slots),
`active_indices_`, polymorphic `final_estimator_`, `stack_method_`,
`n_feature_outs_`, `n_features_in_`, and `n_features_out_`. Classifiers add sorted
`classes_` and `n_classes_`. `training_meta_features_` retains the actual final
training design; `cv_splits_` and `cv_estimators_(fold,base)%estimator` retain the
fold plans and fitted states for inspection. These are native introspection
containers, not additional algorithms. They increase memory use relative to
source's transient fold fits. Passthrough layout is captured at fit time.

`predict`, `transform` and weighted `score` are supported; classifiers also
expose predict_proba/decision_function when the final estimator supports them.
Binary decision responses are real64 matrices with one column. Regression
score uses source force-finite R2 and returns NaN for a singleton. Fit features
must be finite. Query NaNs are forwarded to bases, and any passthrough NaNs
then reach the final estimator's own checks. Infinities and invalid widths are
diagnosed. Meta designs exceeding the native numerical working range are
rejected. Sparse data, multilabel indicators, arbitrary estimator protocols,
metadata routing and parallel fitting remain outside this subset.


## Target encoding

`target_encoder` is exported by `sklearn_preprocessing` and `sklearn`. Dense
real64 numeric category matrices support NaN as a learned category; infinity
is rejected. `fit(x,y)` learns full-data encodings and `transform(x)` applies
them, using the full target mean for unseen categories. Integer and real64
vector targets are accepted and must be finite. String/object features, sparse inputs, multiple
targets and feature-name generation are outside this native interface.

`target_type='auto'` selects continuous regression for fractional targets
or floating targets outside the NumPy int64 label range,
binary for one/two integral labels, and multiclass for more integral labels.
Explicit `'continuous'`, `'binary'` and `'multiclass'` are available. Sorted
numeric `classes_` define the encoded class order. Binary uses one encoded
column per input feature, including source's explicitly forced binary mode
with more than two classes (ordinal class indices). Multiclass produces
feature-major class columns; explicit multiclass with two classes is diagnosed
because the source implementation fails on that configuration. One-class
multiclass follows source's all-zero LabelBinarizer result.

`auto_smooth=true` (default) uses source empirical Bayes shrinkage from global
variance and within-category sums of squared deviations. Constant targets and
categories absent from a training fold fall back to its target mean. Set
`auto_smooth=false` and `smooth>=0` for fixed smoothing; zero gives unsmoothed
category means for observed categories. Fixed smoothing is evaluated as a
convex mixture to avoid overflowing the product of smoothing and target mean.
Finite target magnitude is bounded by `sqrt(huge(real64))/(4*n_samples)` so
variance calculations cannot overflow under the checked floating-point profile.

`fit_transform(x,y)` returns out-of-fold features and retains the full-data
encodings for future `transform` calls. This distinction prevents training-row
target leakage; it is intentional that `fit_transform(x,y)` differs from
`fit(x,y); transform(x)`. Continuous targets use KFold and classification uses
StratifiedKFold with source's first-appearance class ordering. Defaults are
`cv=5`, `shuffle=true`, `random_state=0` (the native deterministic scalar seed,
compared to Python's unspecified random state). Seeded shuffles match NumPy's
legacy RandomState. With `shuffle=false`, the native seed is ignored (the
reference recipe passes Python `random_state=None` for that configuration).
Minority classes smaller than cv are allowed if at least
one class has cv rows. Classification cross-fitting requires integral labels,
matching the source splitter's target validation; fit alone permits continuous
numeric labels in explicitly forced binary mode. `cv_splits_` retains sorted
1-based training/test indices as a native inspection container.

Automatic categories are sorted finite numeric values followed by NaN, when
observed. To specify categories, allocate `categories(n_features)` and assign
`categories(j)%values` (a `target_category` record). Each list must be nonempty,
sorted, unique, with optional NaN last; unused specified categories are allowed.
`categories_` and `encodings_` use the same ragged `values(:)` representation.
`encodings_` is feature-major and then class-major for multiclass. The vector
`target_mean_` has one element for continuous/binary targets and one per class
for multiclass; `n_features_in_` and `n_features_out_` describe learned widths.
Changing constructor controls after fitting does not alter transforms. Refit
replaces learned state and clears earlier cross-fitting diagnostics.

The native implementation preserves two sklearn 1.6.1 explicit-category edge
behaviors: omitted training values contribute to the first category's learned
statistics, while their transformed values still use the global mean;
`fit_transform` overwrites all such unknown rows with the final fold's target
mean, regardless of their held-out fold. These apply only when user-specified
categories exclude observed training values. Full automatic categories avoid
these source quirks. `target_category` and `cv_splits_` are data containers,
not additional estimator algorithms or extensions beyond sklearn. Category discovery
uses the existing dense insertion sort and lookup scans category lists; this
implementation is intended for moderate sample sizes and category counts.


## Numeric ordinal encoding

`ordinal_encoder` is exported by `sklearn_preprocessing` and the `sklearn`
facade. It provides `fit(x)`, `transform(x)`, `fit_transform(x)` and
`inverse_transform(z,unknown_mask,infrequent_mask)` on dense real64 matrices.
Numeric categories may include NaN; infinity and empty data are rejected.
Codes are zero-based, stored as real64, and each input feature produces one
output feature. String/object categories, integer output dtypes and feature-name
metadata are outside this native interface.

`categories` is optional: allocate one `ordinal_category` record per input
feature and assign its `values(:)` to provide sorted unique numeric categories,
with optional NaN last. Unallocated categories select automatic discovery.
Unused specified categories are retained. `categories_` and
`infrequent_categories_` use the same ragged representation; an empty
infrequent vector means no grouped category, including disabled grouping. `ordinal_category` aliases the
numeric container already used by TargetEncoder, not an additional algorithm.
`n_features_in_` records the fitted width. `mappings_` retains category counts,
zero-based codes, 1-based infrequent indices and the 1-based missing index
(zero means absent) as native inspection data.

`handle_unknown='error'` is the default and requires unallocated `unknown_value`
(the native representation of Python None). Use
`handle_unknown='use_encoded_value'` and assign the allocatable scalar
`unknown_value` an integral real64 value or NaN to encode unseen categories.
The allocatable `encoded_missing_value` defaults to unallocated, meaning NaN;
assign an integral real64 value or NaN to override it. NaN is treated as missing
only if included in the learned categories; otherwise it is unknown. Unknown
training values excluded by explicit categories are allowed only in the
use_encoded_value mode and do not contribute to category counts.

`min_frequency_count=0`, `min_frequency_fraction=0` and `max_categories=0`
disable their respective controls (Python None). A positive integer count or
a fraction strictly between zero and one marks categories whose counts are
strictly below the threshold. Count and fraction are mutually exclusive.
Fractional thresholds use all training rows, including missing/unknown rows.
A positive `max_categories` caps finite category codes including the grouped
infrequent code. Missing and unknown sentinels do not count toward the cap.
NaN is excluded from frequency grouping. Source stable count sorting is
retained: ties favor larger sorted numeric categories as frequent categories.
Grouped finite categories receive the last code after frequent categories.
Grouping parameters are consumed at fit time; missing/unknown controls remain
live for transforms, matching valid source parameter changes. Refit replaces
learned categories and mappings, including changes of feature width.

Inverse transforms return real64 values. Source None values and the literal
`infrequent_sklearn` have no numeric value, so both use NaN placeholders;
request the optional allocatable logical `unknown_mask` and `infrequent_mask`
outputs to distinguish them. Actual numeric NaNs have both tags false. Source
inverse ordering is retained: replace the missing sentinel, detect unknown
and infrequent codes, and let the infrequent marker win if markers coincide.
Sentinel collisions admitted by source's grouped-cardinality validation are
also admitted here and may discard category identity. Native inverse transforms
preserve their input; source inverse may mutate its encoded array.

The inverse follows source NumPy indexing conventions, including truncating
fractional codes toward zero and wrapping negative indices. Invalid indices
produce a diagnostic before array access. sklearn 1.6.1 has a grouped/missing
index inconsistency: with a NaN category, its inverse may decode a grouped code
as a numeric/NaN category or raise IndexError for the original missing index.
The native implementation preserves observable source results and diagnoses
those source index failures. Forward encodings and learned grouping remain
usable for these configurations. The reference suite retains and tests these
source exceptions explicitly. Category discovery uses the existing dense
insertion sort; transform category lookup uses binary search.


## GraphicalLasso cross-validation

`graphical_lasso_cv` is exported by `sklearn_covariance` and the `sklearn`
facade. `fit(x)` selects an alpha and fits the full-data sparse inverse
covariance. It inherits covariance, precision, location, objective/duality-gap
history, iteration/convergence state, Mahalanobis distances and covariance-error
norms from the existing GraphicalLasso family. Its `score(x)` uses the fitted
location and precision with the source Gaussian likelihood, including negative
infinity for a singular precision. Inputs are finite dense real64 arrays with
at least two features. Fitting bounds their magnitude by
`sqrt(huge(real64))/(16*n_samples*n_features)` to protect covariance arithmetic.
Both `mode='cd'` and `mode='lars'` support `covariance='empirical'`; sparse data,
metadata routing and parallel jobs remain outside this native interface.

Unallocated `alphas` selects a refined grid: `n_alphas=4` points per refinement,
`n_refinements=4`, initial upper bound equal to the maximum absolute off-diagonal
full-data empirical covariance and initial lower bound one hundredth of that.
Set allocatable `alphas(:)` for an explicit positive finite grid; supplied order
and duplicates are retained during each fold's warm-start path, after which all
results are stably sorted descending. Explicit grids use one refinement. Both
grid forms require at least two points because source 1.6.1 fails with a single
point. Refinement follows source neighboring-score and failed-candidate rules;
exact score ties select the last candidate in descending order, favoring the
smaller alpha. `alpha_` is the selected value; inherited `alpha` mirrors it after
fitting. Native `best_score_` records the selection score.

`cv=5` uses nonshuffled KFold. Allocate constructor `splits(:)` with native
`index_split` records for explicit folds; indices are 1-based, nonempty and
bounded. Their order, repeated rows and overlap are allowed, and they need not
partition the data. One explicit fold is supported. `cv_splits_` retains the
actual folds. Every refinement starts a fresh path per fold; within a path,
each successful covariance initializes the next candidate with source's 0.95
off-diagonal shrinkage. Failed candidates have score negative infinity and
retain the preceding successful warm start. Fold paths use
`int(0.1*max_iter)` iterations, including the source zero-iteration convention.
The final model uses `max_iter` (default 100). Nonnegative max_iter, positive
finite tol/enet_tol/eps and positive n_refinements are required.

An important source convention is preserved: positive-alpha CV paths center
both training and test data independently, regardless of assume_centered.
The full-data covariance and location honor `assume_centered`. The final
alpha-zero report row instead uses an EmpiricalCovariance fold fit and scores
test observations relative to that fold's training mean. That appended row is
never considered for selection. For an exactly diagonal full covariance,
source's automatic grid itself can contain alpha zero and NaNs; the native
implementation preserves that grid, its failures and possible zero selection.
A singular direct alpha-zero fit is diagnosed, matching source's unhandled
inverse failure. Successful zero-alpha fits have n_iter_=0 and one cost pair;
a positive-alpha zero-iteration fit has n_iter_=1 and an empty cost history.

`cv_results_` contains `alphas(:)`, `split_test_score(candidate,fold)`,
`mean_test_score(:)` and population `std_test_score(:)`. Negative-infinity means
and NaN standard deviations are preserved for failed folds. Native inspection
arrays `empirical_covariance(:,:,fold)`, `empirical_precision(:,:,fold)` and
`empirical_test_covariance(:,:,fold)` retain the actual alpha-zero endpoint
matrices; these are data containers, not extra estimators or algorithms.
Refit replaces the result arrays and fitted model. The CD path retains source's zero-Gram-diagonal skip, needed when a CV
training fold has constant features.

Candidate numerical failures are handled with a local IEEE exception scope,
like NumPy errstate: invalid/divide-by-zero/overflow halting modes and their
flags are restored on return. Native tests exercise restoration after NaN-grid
and failed-path calculations. Invalid input, a singular required direct inverse,
or a failed final fit still uses the package's normal diagnostic/error-stop API.

The numerical backend is the existing dense Jacobi eigensolver and native
partial-pivot determinant calculation. Near-singular empirical endpoints can
differ numerically from SciPy's eigensolver/LU at the same input precision.
Validation retains such cases and verifies covariance moments, inverse backward
errors or all four Moore-Penrose equations, and conditioned likelihoods. For a
rank-deficient precision, a partial-pivot growth/Weyl bound checks determinant
roundoff when its sign is numerically indeterminate. These checks apply only
to the appended, unselected empirical endpoint; positive-alpha path scores,
selection and final fits retain ordinary direct sklearn comparisons. Certificates
and source warnings are retained in the reference reports; no ordinary numeric
tolerance is widened for these endpoints. Which singular folds require a
certificate may vary across optimization profiles because determinant signs
near zero are roundoff-sensitive.

## LogisticRegressionCV

`type(logistic_regression_cv)` extends `logistic_regression` in
`sklearn_linear_model` and is re-exported by `sklearn`. It implements dense L2
binary and joint multinomial classification with a native full Newton solver.
Set `cs(:)` to positive candidate inverse regularization strengths, or use
`n_cs` (default 10) for a logarithmic grid from 1e-4 to 1e4. Candidate order and
repetitions are preserved. `cv` defaults to five nonshuffled stratified folds;
optional `splits(:)` supplies explicit 1-based `index_split` train/test indices.
Explicit folds may overlap or contain repeated rows and need not partition data.

`fit(x,y,sample_weight)` accepts nonnegative sample weights. Optional
`class_weight(:)` follows sorted `classes_`; alternatively set
`class_weight_balanced=.true.` for global unweighted inverse class frequencies.
Supported `scoring` values are `accuracy`, `balanced_accuracy`, `neg_log_loss`,
and binary `roc_auc`. Scoring uses raw sample weights, without class weights.
`score(x,y,sample_weight)` uses the current scoring control; ordinary
`logistic_regression%score` also accepts optional accuracy weights.

`scores_(fold,C)` stores the shared joint classification scores.
`coefs_paths_(model_class,fold,C,parameter)` stores feature coefficients followed
by the intercept when fitted; binary has one model class (the positive label),
and multinomial has one per sorted class. `path_classes_` identifies those rows.
`cs_`, `c_`, `class_weight_`, `cv_splits_`, `best_c_indices_`, and
`n_features_in_` expose fitted choices and metadata. `n_iter_path_(fold,C)` and
`converged_path_` describe native optimizer work, which is not sklearn's
newton-cg iteration count or tensor layout.

With `refit=.true.`, the first best mean-score candidate is selected and a
full-data fit starts from the mean selected fold parameters. With
`refit=.false.`, each fold selects its own first best candidate and the final
parameters and C are arithmetic means, without another fit. `refit_init_`
records those mean parameters. Inherited `n_iter_` counts only the final fit
(zero when refit is false). Zero iterations are supported; convergence flags
report the resulting unconverged paths. NaN scores follow NumPy argmax's first
NaN selection rule. Multinomial intercepts are centered to remove their common
additive null direction.

Training folds must retain every multinomial class. With an intercept and
positive iteration cap, every global class needs positive effective training
mass; a finite intercept optimum is required. Binary one-class training folds
are supported without an intercept. L1/elastic-net penalties, OvR solver modes,
multiple l1 ratios, and sklearn metadata-routing APIs are not implemented.
The CV subtype works through existing logistic-capable voting, bagging,
stacking, multiclass, multioutput, calibration, self-training, and nested
`cross_val_score` paths. See `example/logistic_cv.f90`.

## Binary decision thresholds

`fixed_threshold_classifier` and `tuned_threshold_classifier_cv` are exported
by `sklearn_threshold` and the `sklearn` facade. Call `fit(x,y,base)` with a
supported native binary classifier template. Templates and fitted bases are
copied. Integer labels, finite dense real64 input/queries, `predict`, weighted accuracy
`score`, and forwarding `predict_proba`/`decision_function` follow native
classifier conventions. Forwarded responses retain the base's original class
order and margin sign. These wrappers are not base templates for the existing
voting/multiclass dispatcher.

Both types have `response_method='auto'`, which prefers `predict_proba` and
falls back to `decision_function`. An explicit method must be supported by the
base. Assign the optional integer `pos_label` to select either fitted class;
the associated probability column or oriented binary margin is thresholded.
Fixed prediction reads the current `pos_label` and `threshold` controls.
An unallocated real scalar `threshold` selects 0.5 for probabilities or zero
for margins. Explicit finite or infinite cutoffs are supported; NaN is rejected.
A response equal to the cutoff maps to the positive class (`>=`).

Tuned controls are `cv=5`, `n_thresholds=100`, `refit=.true.`,
`scoring='balanced_accuracy'`, `store_cv_results=.false.`, and
`random_state=0`. Set `validation_fraction` in (0,1) for one stratified shuffled
holdout, or assign explicit 1-based `splits(:)`; repeats, overlap and ordering
are preserved. Otherwise nonshuffled stratified K-folds are used. Explicit
splits take precedence over a validation fraction. Set `prefit=.true.` and
`refit=.false.` to optimize a previously fitted base on the supplied validation
data. With `refit=.false.` and a single ordinary split, the final base is fitted
on that split's training rows. Multiple ordinary folds require refitting on all
data. Fixed also accepts `prefit=.true.` to copy a fitted base without retraining.
Prefit validation targets must match the two fitted classes for tuned fitting.

Set `thresholds(:)` to a finite nondecreasing candidate grid (duplicates are
allowed), or use `n_thresholds` to generate a linspace spanning each fold's
responses. The global automatic grid spans all fold extrema. Fold score curves
are linearly interpolated onto the common grid with constant extrapolation;
their arithmetic mean selects the first maximum. Curves whose endpoints satisfy
NumPy's default isclose test are rejected, including one-point grids. With an
explicit nonconstant grid, constant base responses are allowed, as in source.

Built-in objectives are `balanced_accuracy`, `accuracy`, `f1`, `precision`,
`recall`, and `jaccard`. Binary precision/recall/F1/Jaccard default to positive
label 1; assign `pos_label` for other labels. Accuracy/balanced accuracy default
to the larger fitted label for response orientation. An optional `objective`
procedure in tuned `fit` accepts `(integer y(:), integer predicted(:), optional
real(dp) sample_weight(:))` and returns a finite real64 score to maximize.
Assign `pos_label` when a custom objective needs another response orientation.

Optional nonnegative `sample_weight` is sent to base fitting and, by default,
threshold scoring. Optional `score_weight` independently overrides validation
weights, allowing weighted scoring with an unweighted base. Positive total
training/test mass is required where used. Base-specific fitting limits apply.
The custom objective receives raw validation weights. The public `score` method
always returns accuracy and accepts optional signed finite score weights with
a nonzero total, independently of the tuning objective.

Learned metadata includes sorted `classes_`, `n_features_in_`, `estimator_`,
`positive_label_`, `response_method_used_`, `best_threshold_`, `best_score_`, and
`cv_splits_`. The tuned positive label is fixed at fitting. With
`store_cv_results=.true.`, `thresholds_` and `mean_test_score_` store the common
curve, while `fold_thresholds_(fold,candidate)` and
`fold_scores_(fold,candidate)` store fold curves. Refitting with storage disabled
clears those optional arrays. See `example/threshold_tuning.f90`.

## RandomTreesEmbedding

`random_trees_embedding` is exported by `sklearn_tree_embedding`,
`sklearn_ensemble`, and `sklearn`. `fit(x,sample_weight)` and
`fit_transform(x,sample_weight)` draw a seeded uniform random target, fit
ExtraTree regressors with one sampled feature per node, and fit a
`one_hot_encoder_` to their leaf assignments. `transform` returns dense real64
binary codes, with one active column per fitted tree. `transform_csr` and
`fit_transform_csr` return owned `csr_matrix` codes corresponding to source
`sparse_output=True`, without allocating the expanded dense encoding. Temporary
leaf assignments have shape (samples,trees); the expanded width can be much
larger. Input features remain dense real64 arrays.

Controls are `n_estimators=100`, `max_depth=5`, `min_samples_split=2`,
`min_samples_leaf=1`, `min_impurity_decrease=0`, `max_leaf_nodes=0`,
`min_weight_fraction_leaf=0`, `random_state=0`, and `warm_start=.false.`.
Depth -1 means unbounded; depth zero retains the native root-only convention.
A zero leaf budget means unbounded (source None); positive budgets must be at
least two and use best-first growth. Minimum weighted leaf fractions must be
finite and in [0,.5]. Impurity decrease is finite/nonnegative.
`set_min_samples_leaf(integer_or_real)` and `set_min_samples_split(integer_or_real)`
accept integer counts or real64 fractions. Leaf fractions are in (0,1), split
fractions in (0,1]; fractions resolve with ceil(fraction*current_fit_samples),
with lower bounds one and two respectively. Integer setters restore count
controls; assigning a positive public count also overrides a prior fraction.
Fractions resolve anew for each fit, including changed-row-count warm growth. Finite sample weights, including zero/signed weights,
follow the underlying tree rules. Fits and queries accept NaNs, using learned
missing routing in `apply`. Finite features must be float32-representable;
infinities are rejected, including on warm fits that add no trees. Training
uses the same version-specific missing-feature mask as the component ExtraTree.

Warm fits preserve prefix trees and skip their seed draws before appending.
Changing controls affects newly added trees. Shrinking the forest or changing
feature width during a warm fit is rejected. A no-growth fit keeps all trees
but rebuilds the encoder from the current training rows. Consequently, an old
leaf absent from that dataset becomes an unknown category on later transform,
as in sklearn. Each fit constructs a fresh default encoder, resetting any
user changes to category, grouping, dropping and unknown-category controls.

`apply(x)` returns 1-based leaf IDs, and numeric `one_hot_encoder_%categories_`
use the same IDs. `get_feature_names_out()` returns source-style
`randomtreesembedding_TREE_LEAF` names using zero-based tree/node numbers.
Optional input names are accepted for width validation. `decision_path(x,ptr)`
returns a dense integer indicator; `decision_path_csr(x,ptr)` returns the same
indicator in owned CSR storage without a dense node-indicator matrix. Optional
allocatable `ptr(:)` and learned `node_offsets_` are zero-based cumulative node
counts, while CSR pointers and indices follow the native one-based convention. In sklearn 1.6.1,
NaNs go right in dense `decision_path`, even if `apply` goes left using learned
missing routing. This source distinction is preserved and tested.

Learned metadata includes `estimators_`, `estimator_seeds_`, `random_target_`,
`n_features_in_`, `n_features_out_`, `n_estimators_`, `n_samples_fit_`,
`n_added_`, `n_outputs_=1`, `node_offsets_`, and `feature_importances_`.
Importances average non-root-only trees and normalize, or return zeros when
all trees are roots. Degenerate signed weights may produce quiet nonfinite
importances, as in source. `estimators_samples()` returns every current fit
row for every tree. Like the source property, it reflects the latest row count
even when warm prefix trees were trained on earlier data.

## KernelCenterer

`kernel_centerer` is exported by `sklearn_kernel_centering`,
`sklearn_preprocessing`, and `sklearn`. `fit(kernel)` accepts a finite square
matrix; symmetry or positive semidefiniteness is not required. It stores
`k_fit_rows_` (training column means), `k_fit_all_` (their mean), and
`n_features_in_`. `transform(kernel)` accepts rectangular query-by-training
kernels and subtracts training column means and query row means, then adds
the training grand mean. `fit_transform` combines those steps.

Transformations allocate new arrays and preserve the caller's input.
`get_feature_names_out()` returns `kernelcenterer0`, `kernelcenterer1`, etc.,
with optional input-name width validation. Reduction order follows the tested
C-contiguous sklearn/NumPy reference, including NumPy's blocked pairwise
contiguous sums. IEEE helpers retain source NaN/Inf results if finite inputs
overflow intermediate sums/subtractions, with floating-point traps enabled.
Different NumPy input layouts may differ in reduction roundoff.
See `example/random_feature_maps.f90` for both transformers in a classifier
and centered-kernel workflow.


## KNeighborsTransformer and RadiusNeighborsTransformer

`kneighbors_transformer` and `radius_neighbors_transformer` are exported through
`sklearn_neighbor_graph`, `sklearn_neighbors`, and `sklearn`. The latter two also
export `csr_matrix`, `csr_from_dense`, and `csr_from_arrays`. These are storage
helpers for core sklearn graphs, not additional machine-learning algorithms.

`fit(x)`, `transform(x)`, and `fit_transform(x)` accept dense real64 features or
precomputed distances (`metric='precomputed'`). Precomputed training distances
must be square; query columns correspond to training samples. CSR precomputed
inputs use only stored entries: missing edges are unavailable neighbors, while
stored zeros are valid zero-distance edges. Repeated columns are retained and
can supply multiple stored neighbors. Sorting is stable by stored distance and
never modifies caller arrays. Finite nonnegative distances are required.

Controls: `mode='distance'` or `'connectivity'`, `n_neighbors=5` for the nearest
graph, `radius=1` for the radius graph, and `metric` / `p=2`. Supported metrics
are euclidean, sqeuclidean, manhattan, cityblock, chebyshev, minkowski with finite
p>=1, cosine, and precomputed. Search is brute force; there are no tree-search,
parallel, callable-metric, weighted-metric, fractional-p, or sparse-feature
interfaces. Dense queries currently materialize their full pairwise distance
matrix and CSR copy. This is not a large-data sparse search implementation.
Use well-scaled inputs whose distance arithmetic stays in real64 working range.

Distance-mode KNeighborsTransformer requests **k+1** neighbors for every query,
including held-out queries; connectivity mode requests k. Enough fitted samples
and enough stored CSR entries in every row are required at transform time.
Radius graphs include d<=radius, permit zero/infinite radius, and may have empty
rows. Distance rows are sorted by distance. Dense connectivity radius rows use
training index order; precomputed CSR rows retain distance order. Equal-distance
neighbors use stable input order. Sklearn's optimized heaps/NumPy partitions can
choose or order different exact ties; exact index parity is not promised there.

Calling `transform()` without x means an implicit training query: self indices
are excluded, as in Python `transform(None)`. K selection first requests one
additional candidate and removes self (or the first candidate if self is absent).
Repeated self entries in the selected CSR candidates are rejected for this
implicit K query; explicit queries retain duplicates. `fit_transform(x)` is an
explicit training query, so self edges are eligible. For dense features,
`transform(x,self_query=.true.)` explicitly requests the training-array identity
semantics used by cosine's zero-vector diagonal; x must equal the fitted values.
Ordinary `transform(x)` treats x as an independent query. Fitted arrays and the
effective metric/p are value copies; refitting replaces prior dense/CSR state.
Learned metadata is `n_features_in_`, `n_features_out_`, `n_samples_fit_`.
`get_feature_names_out()` uses sklearn's class prefix and zero-based positions.

CSR row pointers and column indices are **1-based**, including terminal
`indptr(n_rows+1)=nnz+1`. `validate()` checks structure; `nnz()` counts stored
entries including zeros/duplicates; `to_dense()` sums duplicate columns;
`stored_mask()` reports presence independently of value; `matmul(rhs)` multiplies
a dense right-hand side, also summing repeated entries. `csr_from_dense(x)` omits
zeros by default; set `store_zeros=.true.` to retain them. Generic CSR storage
permits nonfinite data, but graph estimators require finite distances. There is
no claim that other existing estimators accept CSR. See
`example/neighbor_graphs.f90` for a public-facade example.


## IterativeImputer: Bayesian chained regression

`iterative_imputer` is exported by `sklearn_iterative_impute`,
`sklearn_preprocessing`, and the `sklearn` facade. It implements sklearn's
experimental core IterativeImputer algorithm, rather than a public extension.
`fit(x)`, `fit_transform(x)`, and `transform(x)` accept dense real64 matrices.
Each selected feature is regressed on the other current feature estimates using
observed target rows, and only missing target values are replaced. The complete
fitted sequence of regressors is replayed at transform time. Observed caller
values are preserved, including values outside the imputation bounds.

The `estimator` prototype is a native `bayesian_ridge`, defaulting to sklearn's
BayesianRidge controls. Its public controls can be changed before fitting; each
step gets a fresh value copy. Arbitrary Python estimators, other native base
families, sample weights, metadata routing, sparse inputs and callbacks are not
part of this interface. Posterior uncertainty uses the existing Bayesian ridge
covariance and noise precision. The package has no Python/SciPy runtime dependency.

Controls include `max_iter=10`, `tol=1e-3`, `initial_strategy` (mean, median,
most_frequent or constant), `fill_value=0`, `imputation_order` (ascending,
descending, roman, arabic or random), `skip_complete`, `keep_empty_features`,
`add_indicator`, `sample_posterior`, `random_state=0`, and
`n_nearest_features=0` (zero means Python None/all other features). Correlation-
weighted neighbor sampling without replacement follows NumPy RandomState draw
batching. Zero-variance correlations get the source exploration floor 1e-6.
Random update order follows the same initial shuffle and per-round reshuffles.
The private MT19937 state persists through transforms and subsequent fits,
matching sklearn's reused random_state_ behavior; copied fitted models have
independent copies of that state. Configure controls before fitting.

NaN marks missing values by default. For a finite marker, set
`missing_is_nan=.false.` and assign `missing_values`. Other NaN/Inf inputs are
rejected in finite-marker mode; infinities are rejected in NaN mode. Original
missing masks determine appended indicators, including indicators for dropped
empty columns. Empty columns are dropped unless `keep_empty_features=.true.`;
retained empty columns use initial constant fill or zero for other strategies.
Complete-at-fit columns get regressors by default so they can be imputed later;
`skip_complete=.true.` instead uses their initial statistics for new missingness.
A one-column fit, max_iter=0, or an entirely missing effective matrix returns
initial imputation without constructing a regression sequence. An entirely
missing query matrix also uses initial imputation, matching source's fast path.

Deterministic fits clip predictions to scalar `min_value`/`max_value`, or optional
full-input-width `min_values(:)`/`max_values(:)` vectors; dropped columns are
removed from these vectors. Defaults are the finite real64 extremes, equivalent
to unbounded imputation for ordinary finite results; IEEE infinite limits are
also accepted. Bounds must be ordered and cannot contain NaN. Posterior mode
uses inverse-CDF sampling from the corresponding truncated Gaussian, clamping
posterior means that lie outside bounds as in source. It runs all rounds without
early stopping, and repeated transforms advance the RNG. Deterministic early
stopping uses the maximum row sum of absolute changes, strictly below tol times
the largest absolute observed value. `converged_` reports that early-stop test;
no convergence warning is printed by the native library. Use well-scaled
matrices whose regression and covariance arithmetic stays in real64 range.

Learned fields include `n_features_in_`, `n_features_with_missing_`, `n_iter_`,
`valid_features_`, `indicator_features_`, `initial_statistics_`, and
`imputation_sequence_`. The missing-feature count follows source and includes
complete features when skip_complete is false. Each `imputer_triplet` stores
`feat_idx`, `neighbor_feat_idx`, and its fitted `estimator`; indices are 1-based
positions in the retained feature matrix. Valid/indicator feature indices refer
to original input columns. Initial statistics use zero for dropped empty
columns, whereas Python's internal SimpleImputer stores NaN there.

`get_feature_names_out()` returns original x0/x1/etc. names, or accepts optional
input names for width validation, followed by missingindicator_NAME indicator names.
Returned names have fixed length 128. A tested sklearn 1.6.1 naming quirk is
preserved: constant initialization with keep_empty_features=false drops empty
data columns but retains their names through its initial imputer. Names can
therefore outnumber data columns for that specific source case. Fitted-model
assignment deep-copies the sequence and RNG; refitting replaces the learned
sequence, statistics, masks and bounds. See `example/chained_imputation.f90`.


Posterior values inherit the Bayesian ridge thin-SVD convention documented
above: in wide rank-deficient regressions, the retained null-space completion
is nonunique. Different valid SVD bases can change predictive uncertainty and
therefore posterior draws, later regressions and transformed values. Exact
sklearn-default posterior parity is not promised for this case. The retained
hard fixtures validate covariance spectra and action on the observed row space,
then replay sklearn with that certified native covariance. Direct-default
output discrepancies remain in the report; they are not hidden by larger
numerical tolerances. This affects four of the current 324 fixtures, while
all other fixtures compare directly with sklearn's default BayesianRidge.


## Histogram gradient boosting (numeric features)

`hist_gradient_boosting_regressor` and `hist_gradient_boosting_classifier` are
exported by `sklearn_hist_gradient_boosting`, `sklearn_ensemble`, and `sklearn`.
These implement sklearn's numeric histogram/Newton boosting family, including
native missing-value routing. Input features are dense real64 and may include
NaN and +/-infinity. Targets must be finite. Regression losses are squared_error
(default), absolute_error, quantile, poisson and gamma; quantile=0.5 by default.
Poisson targets must be nonnegative with at least one positive value; Gamma
targets must all be positive. Poisson/Gamma predictions use an exponential link.
Classification uses log_loss, arbitrary integer labels and one Newton tree per
class for multiclass problems (one tree for binary and single-class problems).

Common controls: max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
max_depth=0 (Python None), min_samples_leaf=20, max_bins=255,
l2_regularization=0, random_state=0, optional integer monotonic_cst(:), and
warm_start=false. max_leaf_nodes=0 similarly means Python None. Binning uses
feature-wise distinct-value midpoints or midpoint quantiles, excluding NaNs.
Above 200,000 rows it uses a seeded sample of that size without replacement.
Thresholds are clipped above at 1e300, with a dedicated final missing-value bin.
Gradients and Hessians are float32 as in sklearn, while histogram sums, Newton
values, gains and predictions are float64. Numeric best-first growth includes
histogram subtraction, depth/leaf limits, 1e-3 minimum child Hessian sums,
regularized leaf values and monotonic child bounds. For absolute/quantile losses,
terminal values are refitted to residual medians/quantiles and ignore L2, as in
source. Odd medians and these quantile baselines avoid an unnecessary mean
calculation, preserving valid constant large targets such as 1e308.

NaN routing is learned by scanning both directions when a feature had missing
training values. If none were seen, new NaNs follow the child with more rows;
ties go right. Infinite numerical thresholds distinguish missing-only splits.
Sample weights are optional, finite, nonnegative and must have positive total
mass; zero-weight rows still count toward minimum leaf sizes and binning.
Classification accepts class_weight='none' or 'balanced', plus optional
class_weights(:) in sorted classes_ order. An explicit vector takes precedence.
Signed sample weights and arbitrary class-weight dictionaries are outside this
native interface. Monotonic constraints must be -1, 0 or 1, one per feature;
any constraint array is rejected for multiclass classification, matching source.

Interaction constraints are supported for regression, binary and multiclass
classification. Set `interaction_cst='no_interactions'` for additive trees or
`interaction_cst='pairwise'` for paths involving at most two distinct features.
The default is `'none'`. Alternatively allocate `interaction_groups(:)`, whose
elements have type `histogram_feature_group` and an allocatable integer
`features(:)` component. These explicit groups take precedence over the named
mode; feature indices are **one-based**. For example:

```fortran
allocate(model%interaction_groups(2))
model%interaction_groups(1)%features = [1, 2]
model%interaction_groups(2)%features = [2, 3]
call model%fit(x, y)
```

Groups may overlap. Each split retains only groups containing that feature;
children may split on the union of those retained groups. Duplicate indices
are accepted. An unallocated or zero-length feature array is an empty group.
All omitted features form one additional group, so an allocated zero-length
group list imposes no restriction. Indices outside `[1,n_features]` are
rejected. Changing constraints during warm-start fitting affects new trees;
old trees retain their structure. Derived-type assignment copies groups and
fitted trees independently. `histogram_feature_group` is exported by
`sklearn_hist_gradient_boosting`, `sklearn_ensemble` and `sklearn`.

`max_features` is a real fraction in `(0,1]`, default `1`. At each eligible
node, the grower selects `max(1,ceiling(max_features*n_allowed_features))`
features without replacement, after applying interaction constraints. The
mask is shuffled even when rounding retains every feature, provided the
fraction is below one. A fraction of exactly one consumes no feature-sampling
random numbers. Invalid/nonfinite fractions are rejected before fitting.

The native PCG64 stream uses NumPy 2.2.6 scalar-uint32 SeedSequence and the
second MT19937 seed drawn at cold fit, as in sklearn 1.6.1. The stream continues
across boosting iterations and warm starts, including changes to the fraction.
Estimator assignment independently copies its state and cached half-word.
Refitting without warm start reseeds it. No NumPy/Python runtime is required.

Constraint groups retain the nonnegative-integer set layout used by
CPython 3.13.3. Feature arrays correspond to Python list/tuple groups;
duplicate entries collapse, merges preserve set iteration order, and omitted
features use sklearn's set-difference rule. The same ordering controls both
sample-mask positions and equal-gain feature ties. This reproduces seeded
high-index group cases that previously differed when indices were sorted.
The helper is native Fortran and adds no Python runtime dependency. Its
CPython-derived operations retain the PSF terms in
`LICENSES/cpython-LICENSE.txt`; the main package remains MIT licensed.

The current audit passes 432 high-index/group-order fixtures against
unmodified sklearn 1.6.1: 58,284 comparison groups and 36,665 leaf paths per
profile, with maximum absolute error 1.78e-15 at rtol=atol=3e-10 and exact
split-feature/child-link checks. It includes the original 36-case diagnostic,
whose 21 earlier seed-order differences are resolved. Expanded cases cover
classification, weights, missing values, warm starts, duplicate and overlapping
groups, omitted-feature groups, pairwise constraints and equal-gain ties.
No sorted/adapted sklearn reference is used.

Including retained histogram fixtures, both profiles pass 142,718 literal
sklearn comparison groups across 3,001 fixtures and 97 input guards. The set
helper separately passes 7,832 exact CPython comparisons / 6,345,121 integer
values across 64 operation sequences, including collision and resize cases
through 80,000 keys. PCG64 retains 785,120 exact NumPy value checks. All 369
native tests pass in the checked build; nine relevant native tests also pass
with the resampling, set, PCG64, tree and boosting modules rebuilt at `-O3`. Both profiles
use the same checked dependency archive. These checks target the documented
interfaces and versions; they do not establish whole-project sklearn parity.

Validation-holdout checks pass 400 sklearn 1.6.1 model fixtures / 21,112
comparison groups / 39,218 leaf paths per profile, including score histories,
stopping iterations, bin maps, split structure, predictions and probabilities.
Cases cover all supported losses, class balancing, missing values, feature
sampling/constraints, absolute validation counts, changed validation sizes and
stopping flags during warm starts, and infinite/NaN validation losses.
The split/RNG audit additionally passes 2,408 exact groups across 344 valid
cases and 216 matched rejections, including full uint32 seeds and RNG state
continuation. The retained splitter suite passes 820 fixtures / 20,820 sklearn
result groups plus 2,460 input-identity checks in each profile.

Numeric and explicitly marked categorical splits are implemented. Automatic
dataframe dtype discovery, string-valued feature matrices, custom loss/scorer
objects and parallel backends remain outside this dense real64 interface.
Recursive partial dependence is described in the inspection API. The default native
`early_stopping=.false.` explicitly disables stopping. When enabled, the
default `validation_fraction=.1_dp` selects a 10% holdout, matching Python
`early_stopping=True, scoring='loss', validation_fraction=.1`. Set the fraction
to zero for Python `validation_fraction=None` and training-loss stopping.
A positive `validation_count` selects an absolute number of validation rows
and takes precedence over the fraction. Fractions must be finite in `[0,1)`;
counts must be nonnegative. Geometry and class-coverage checks apply when a
holdout is actually used. Set `early_stopping_mode='auto'` to reproduce
sklearn's automatic policy: `do_early_stopping_` is true only when the original
input has more than 10,000 rows, before any holdout split. The default mode
`'explicit'` continues to use the `early_stopping` boolean. Auto mode overrides
that boolean. Custom Python scorer objects remain outside this interface.

Holdout rows are shuffled with the original uint32 binning seed. Classification
uses sklearn's stratified class allocation, independent of sample weights.
Both the bin mapper and the intercept use only training rows. Optional weights
are split with the data; each used partition requires positive total mass.
`train_score_` and `validation_score_` store the selected score, starting with
the intercept-only model on cold fits. With `scoring='loss'` (the default), they
store negative training loss. The validation score determines stopping when a
holdout exists; otherwise the training score does. Disabled stopping creates empty
score histories on a cold fit and ignores otherwise valid holdout sizes.



Categorical features can be selected with an allocated logical
`categorical_features(:)` mask in original feature order, or with one-based
`categorical_indices(:)`. The two representations are mutually exclusive;
duplicate indices are allowed. An empty selection uses the numeric path.
`is_categorical_` exposes the fitted mask in original order (all false for an
entirely numeric fit). Finite real levels, including negative and fractional
values, are sorted and ordinal encoded from all fitting rows before holdout
splitting. NaN is missing. Unseen finite prediction levels map to missing;
infinite categorical values reject. Numeric columns still accept infinities.
Each categorical feature must have at most `max_bins` nonmissing levels;
all-missing categorical columns are supported.

As in sklearn 1.6.1, the preprocessor places categorical columns first.
`bin_mapper_` and predictor split-feature indices use this internal order.
Interaction-group indices use the same internal order in the pinned reference;
monotonic constraints are supplied in original order and remapped. Nonzero
monotonic constraints on categorical features reject. Prediction methods accept
original column order and original real levels. Warm fits with the same categorical selection recompute the encoder
and bin mapper; stored predictors use the current known-category mask for raw
prediction, including when the level vocabulary changes.

Categorical splits order eligible categories by G/(H+10), apply the Source
Hessian-adjusted support threshold of ten, and scan both directions through the
middle. Low-support categories go right. Missing values can join an eligible
category set; when fitting has no missing values, unknown/missing prediction
levels use the larger training child (right on a count tie). Binned and raw
category masks are retained in each `histogram_node` as four int64 bitset words.
The low-level mapper accepts `is_categorical` and per-feature `known_categories`
arrays; its native preconditions require sorted distinct integer category codes
in [0,254] with cardinality no greater than max_bins. Low-level negative
categorical values map to missing during binning. High-level negative real
levels are ordinal encoded before reaching that mapper.

One-category/missing splits preserve sklearn 1.6.1's stored predictor bitset
behavior, including the default bitset-index-zero reuse. Fresh training-stage
updates use the grower's actual category partition; validation, warm prediction
reconstruction and public prediction use stored predictor masks. The reference
checks exercise both split directions and compare these paths independently.

Named early-stopping scores are selected with `scoring`. Use `'default'` for
Python `scoring=None` (R2 for regressors, accuracy for classifiers). Other names
are `'r2'`, `'explained_variance'`, `'neg_mean_squared_error'`,
`'neg_root_mean_squared_error'`, `'neg_mean_absolute_error'`,
`'neg_median_absolute_error'`, `'neg_mean_absolute_percentage_error'`,
`'max_error'`/`'neg_max_error'`, `'neg_mean_squared_log_error'`,
`'neg_root_mean_squared_log_error'`, `'neg_mean_poisson_deviance'`,
`'neg_mean_gamma_deviance'`, `'accuracy'`, `'balanced_accuracy'`, `'neg_log_loss'`
and `'roc_auc'` for binary or one-class targets (one-class scores are NaN).
Metric target/domain restrictions apply. Max-error
scorers reject scoring weights, including weights from class balancing, as in
sklearn. Regression responses apply the inverse link; classification metrics
use labels, probabilities or raw margins as required. The public `score` methods
also accept optional `sample_weight`.

Named scorers evaluate training scores on a deterministic 10,000-row sample
when the training partition is larger; classification sampling is stratified.
The original full uint32 binning seed initializes this separate sample, and
weights do not affect selection. Validation scores use the full holdout. Loss
scoring uses all training rows. A named scorer is checked and cached on the first cold fit
with stopping enabled. Unused scorer names are ignored when stopping is
disabled. Warm-start changes between named scorers retain that
cached scorer, matching sklearn 1.6.1; attempting to initialize a named scorer
only during a warm fit is rejected. Baseline class priors use NumPy's pairwise
reduction order and geometric-mean link to preserve balanced-class tie choices.

The stop test uses `n_iter_no_change=10` and `tol=1e-7` by default. It stops
when none of the latest n scores exceeds the earlier reference plus tol;
higher scores are better. IEEE infinite/NaN losses from finite extreme
validation targets are retained, including zero-weight infinite losses.
NaN comparisons follow sklearn's stopping behavior without triggering the
checked build's floating-point traps. Check `early_stopped_` and `n_iter_`.

Warm fits recreate the split from the original seed and retain both histories.
Changing validation controls or enabling stopping after a warm prefix follows
source history behavior: no extra intercept-only score is inserted. Changing
`random_state` during warm fitting does not replace the saved split or feature
sampling seed. The shuffle and stratified-shuffle splitters also accept an
optional `rng_state=` legacy RNG argument, advancing that object's state; this
allows full uint32 seeds without narrowing them to a default integer.

Warm starts retain the original baseline and prefix trees, refit the bin mapper,
and append up to max_iter. Shrinking below n_iter_, changing feature width,
changing loss family, or changing classifier labels/classes is rejected.
Other growth controls affect appended trees. As in source, warm training raw
predictions use the new bin map with existing bin cuts, while public prediction
uses stored numerical thresholds. Fit parameters should normally be kept stable
when continuing training. Fitted assignment deep-copies all trees and bin maps.

Learned fields: n_iter_, n_features_in_, n_classes_, n_trees_per_iteration_,
baseline_prediction_, predictors_, bin_mapper_, train_score_, early_stopped_,
and classifier classes_. predictors_ has shape (iteration, tree/class).
Each internal histogram_tree holds a depth-first nodes_ array with feature,
bin_threshold, numerical threshold, left/right child indices, count, depth,
missing_go_to_left, value and gain. Indices and bin cuts are 1-based; zero
feature/children mark leaves. Leaf values include shrinkage, while internal
values follow the unshrunk source grower convention. A budget-finalized leaf
can retain a positive candidate gain, as in sklearn. Internal helper modules
sklearn_histogram_binning and sklearn_histogram_tree support this family and
are not additional estimator algorithms or general public tree APIs.

`predict(x)` returns a real vector or integer class labels. `predict_proba(x)`
returns binary two-column or multiclass probabilities. For a single fitted
class sklearn still returns two probability columns; this behavior is retained.
`decision_function(x)` and `raw_predict(x)` return (rows, trees-per-iteration)
matrices, including a one-column matrix for binary classification. Staged
methods materialize arrays: staged_predict returns (rows, iterations),
staged_predict_proba returns (rows, probabilities, iterations), and
staged_raw_predict returns (rows, trees-per-iteration, iterations). Score uses
the existing unweighted R2/accuracy implementations and their limits.

Overflowing baselines, nonfinite gradients and gradients outside float32 range
are diagnosed. Use well-scaled targets and weights whose loss arithmetic stays
in the working range. The independent uint32 binning seed can span the full
0..2**32-1 range; internal seeding uses the new standalone
seed_legacy_uint32(rng,seed_int64) helper. Existing legacy_random_state%seed
keeps its original nonnegative default-integer interface. This helper extends
NumPy stream support without introducing another ML algorithm or dependency.
See `example/histogram_boosting.f90` for both estimators.

Class labels are sorted in O(n log n) time. Binary training loss retains the
source softplus cutoffs and stable negative tails, including zero-tolerance
stopping on a one-class, heavily weighted fixture. Existing composite estimator
dispatch (including voting, bagging, stacking and threshold wrappers) does not
yet accept these two estimator types.


## Image patch extraction and reconstruction

`sklearn_image` and the `sklearn` facade provide `patch_extractor`,
`extract_patches_2d` and `reconstruct_from_patches_2d`, corresponding to sklearn's
image feature extraction algorithms. Inputs and outputs use real64 arrays.
Axes follow Python: (height,width[,channels]) for one image,
(images,height,width[,channels]) for a batch, and
(patches,patch_height,patch_width[,channels]) for patches. The color overloads
retain their channel axis even when its length is one; the grayscale overloads
return arrays without that axis. This is a static-rank Fortran API distinction
from Python's automatic singleton-channel squeeze.

Set `patch_extractor%patch_size=[height,width]`; its default [0,0] selects
[image_height/10,image_width/10] with integer division. Images smaller than ten
in either direction require an explicit positive size. Set `max_patches` to a
positive integer count, or `patch_fraction` to a real value strictly between
zero and one. Both default to zero, meaning all patches, and cannot both be
nonzero. A fraction is truncated toward zero and may produce an empty patch
array. Integer limits are capped at the total number of spatial positions.
Whenever a limit or fraction is specified, sampling is with replacement,
even when that count equals all possible positions. Rows are drawn first,
then columns, with the legacy NumPy RandomState stream. `random_state=0` is the
native deterministic default. Each transform resets this integer seed and
shares the stream across images in batch order. Mutable external RandomState
objects and a process-global random stream are not exposed.

`fit(x)` only validates controls and stores no fitted data. `transform(x)` and
`fit_transform(x)` accept grayscale rank-three or color rank-four batches;
transform does not require fit. All image dimensions must be nonempty and
extraction inputs finite. Exhaustive enumeration advances width first, then
height, then image. Outputs own their storage and do not modify inputs.
Standalone `extract_patches_2d(image,patch_size,...)` takes a rank-two or
rank-three image and the same optional max_patches, patch_fraction and
random_state controls; it requires an explicit positive patch size.

`reconstruct_from_patches_2d(patches,image_size)` returns a rank-two or rank-three
image. It places patches width first, then height and sums their overlapping
entries. Extra patches are ignored; missing patches leave zero contributions.
The source denominator is retained exactly: at pixel (i,j), using 1-based
indices, divide by min(i,patch_height,height-i+1) times
min(j,patch_width,width-j+1). In particular, this denominator is independent of
how many patches were supplied and can exceed the actual overlap count when
patches span more than half an image. Such outputs intentionally follow sklearn
and need not reconstruct the original image. Reconstruction accepts IEEE
NaN/Inf patch values and quietly propagates arithmetic overflow, preserving
source behavior even with runtime floating-point traps enabled. Image and patch
dimensions must be positive, patches must fit, and channel counts must agree.
Image graph builders, sparse pixel graphs and arbitrary-dimensional patch
extraction are not provided by this increment.


## Neighborhood components analysis

`neighborhood_components_analysis` is exported by `sklearn_nca`,
`sklearn_neighbors` and the `sklearn` facade. It learns a dense linear embedding
by maximizing the expected number of correctly classified stochastic
leave-one-out neighbors. The diagonal neighbor probability is zero. Squared
Euclidean distances feed a row-wise stable softmax; fitting uses the analytic
matrix gradient and unbounded L-BFGS-B with ten corrections.

Controls mirror sklearn NCA: `n_components=0` means None/default input width,
`init='auto'`, `warm_start=.false.`, `max_iter=50`, `tol=1e-5`, and native integer
`random_state=0`. tol controls both projected-gradient and relative-function
stopping, as in scipy.optimize.minimize(tol=...). The optimizer's default
15,000 evaluation limit and 20 line-search evaluations are retained. max_iter
must be positive; zero iterations are not an initialization-only API.

Initialization supports identity, random Gaussian, PCA, LDA and auto. Auto
chooses LDA if output width <= min(input width,classes-1); otherwise PCA if
output width < min(input width,samples); otherwise identity. Assign an
allocatable `init_matrix(rows,input_width)` to use an explicit transform,
taking precedence over init. If n_components is nonzero, its value must equal
the matrix's row count. With an existing warm-start model, the previous
components are reused after validation, even if a different n_components is
requested, matching source behavior. Feature width changes are rejected.
PCA uses native Jacobi SVD; LDA implements the source within-class standard
scaling and between-class SVD. Nonunique SVD bases/signs can differ. A deficient
LDA between-class rank can reduce the actual output width; zero usable rank is
diagnosed. Automatic/explicit LDA needs more samples than classes. One-class
and all-singleton labels remain valid with identity/random initialization.

Methods are `fit(x,y)`, `transform(x)` and `fit_transform(x,y)`, using dense
finite real64 feature matrices and integer labels. Fit needs at least two
samples. Transform returns raw X times transpose(components_), without
centering; the result has one column per fitted component. Inputs are not
modified. Learned state includes components_, initial_components_, gradient_,
objective_ (the positive objective being maximized), n_features_in_,
n_optimizer_iter_, n_function_evaluations_, converged_ and optimization_message_.
`n_iter_` follows sklearn's callback counter: one plus the number of completed
optimizer iterations, including 1 for immediate convergence. The diagnostic
objective/gradient evaluation after termination is excluded from the optimizer
evaluation count. The latest line-search status, relative step, bracket bounds
and bracket flag are available in line_search_status_, line_search_step_,
line_search_bracket_ and line_search_bracketed_.

An optional procedure pointer `callback` receives (transformation,iteration)
after each accepted optimizer step. The real64 vector is flattened in Python
row-major order, and iteration starts at one. Callback arguments are read-only;
a callback may inspect the current line-search diagnostics. Python callback
mutation, verbose console formatting, metadata routing and feature names are
not implemented. Explicit matrix initialization and deep-copy warm starts are
covered by native tests. See `example/neighborhood_components.f90`.

NCA has O(samples**2) working memory and a nonconvex objective. Native Fortran
reductions and the vendored Fortran optimizer can produce different long
optimization trajectories from NumPy/SciPy's C/BLAS implementation. This can
materially change final components and query transforms on sensitive fixtures;
identical matrices or iteration counts are not promised. Validation retains
direct fitted-output comparisons where they agree and reports every divergent
fixture separately. It checks source objective/gradient formulas at native
parameters, source transforms, initialization metrics, accepted-step decrease,
Wolfe curvature or the optimizer's explicit bracket-warning termination, and
source stopping conditions. It does not mark divergent matrices as direct
matches. SVD initialization comparisons use the induced metric A.T*A to account
for orthogonal basis freedom; source fitting is replayed from the checked
native initialization matrix when comparing optimization outputs.

Large intermediate products outside the native working range are diagnosed;
finite input alone cannot guarantee representable SVD, squared-distance or
gradient arithmetic. `nca_objective_gradient` in sklearn_nca is an internal
numerical/validation helper and is not re-exported by the sklearn facade.
The L-BFGS-B 3.0 numerical kernel is a pinned, unmodified local fpm dependency
under vendor/lbfgsb with retained BSD-3-Clause terms; original project code
remains MIT. Its four vendor modules are excluded from core source-module and
estimator counts. No external BLAS binary or network fetch is required.


## Dictionary vectorization and feature hashing

`sklearn_feature_extraction` and the `sklearn` facade export `dict_vectorizer`
and `feature_hasher`, with helper records feature_row, feature_item and
feature_string. These records represent native ordered feature streams; they
are storage helpers, not additional estimator algorithms. Both vectorizers
produce real64 CSR matrices with 1-based pointers and column indices.
`transform` and `fit_transform` return csr_matrix; `transform_dense` and
`fit_transform_dense` explicitly materialize dense real64 arrays. This method
choice replaces Python's dynamically typed sparse/dense return value; there
is no native sparse or dtype constructor switch. General estimator support
for CSR inputs remains limited to the APIs listed elsewhere in coverage.

A feature_row has allocatable items(:) or tokens(:). Each feature_item has an
allocatable key, a numeric value (default 1), optional category string, optional
categories(:) of feature_string, and is_none flag (default false). Assigning a
category creates a unit indicator; a category list creates unit indicators for
each entry, including repeats, and an empty list creates none. Numeric values
use the key unchanged; is_none maps Python None to NaN for DictVectorizer.
A feature_string stores its exact bytes in allocatable text. Keys and strings
must be allocated, but empty strings are valid. A row with neither collection
allocated represents an empty mapping/token list. Supplying both collections,
both category forms, or a categorical None value is diagnosed. Item order is
preserved and keys may repeat, corresponding to a .items() stream or pair
input. Fortran fixed-length padded strings retain their trailing blanks; use
trim explicitly when those blanks are not part of the intended name.

DictVectorizer defaults to sort=true and separator='=' (an unallocated native
separator means the default). Assign a deferred-length separator for arbitrary,
empty or multibyte separators. fit learns numeric keys and key+separator+value
categorical names; a hash table provides vocabulary lookup without scanning
all learned names. sort=false preserves first encounter order; sort=true
orders strings lexicographically by unsigned bytes. For valid UTF-8 strings
this matches Python Unicode ordering. No Unicode normalization or case folding
is performed. String keys are supported; arbitrary Python object keys and
alternative numeric dtypes are outside this native API.

Methods include fit, transform, fit_transform, the dense variants,
get_feature_names_out, vocabulary_index, inverse_transform and restrict.
feature_names_ is an array of feature_string and n_features_out_ is its width.
vocabulary_index returns a 1-based column or zero for an unknown name.
Transform ignores unknown names, retains explicit numeric zeros and retains
repeated CSR entries for categorical lists or colliding expanded names.
CSR rows are sorted by column. Changing separator after fit changes how query
categories are expanded; sort is consumed only when fitting. fit(empty_rows)
learns an empty vocabulary; fit_transform and transform require a nonempty
sample sequence. Empty mappings may produce a valid zero-column result.

restrict accepts a logical mask of fitted width or a list of unique 1-based
indices, retaining the requested column order and updating lookup. Negative,
zero, duplicate and out-of-range indices are diagnosed. Source's malformed
vocabulary behavior for repeated restrict indices is not reproduced.
inverse_transform accepts a dense matrix or csr_matrix of fitted width and
returns numeric feature_row items using expanded names; it does not recover
the original categorical fields. Inputs must have positive dimensions and
finite stored values. Dense inverse omits zeros. Sparse inverse includes a
column when any of its original stored entries is nonzero, even if duplicate
entries sum to zero, matching source. Duplicate values use NumPy 2.2.6
contiguous pairwise reduction, as in SciPy sparse scalar lookup. Dense
materialization uses sequential CSR addition; these two source operations can
produce different answers on ill-conditioned duplicates. Output items are ordered by column.
Nonfinite numeric values are accepted in forward DictVectorizer transforms,
as in sklearn, and rejected on inverse input. Original arrays and learned
models are independent under normal Fortran allocatable assignment.

FeatureHasher is stateless and supports input_type='dict' (default), 'pair' or
'string'. Dict/pair modes use items; string mode uses tokens and unit counts.
String-valued items hash key+'='+category with value one. Category lists and
None values are rejected by FeatureHasher. Numeric zero inputs are skipped;
collisions are summed, retaining a stored zero after cancellation. Output CSR
rows have sorted unique indices. Defaults are n_features=1048576 and
alternate_sign=true. The sign is the sign of the signed MurmurHash3 result;
columns are abs(hash) modulo n_features, including the INT32_MIN case. The
positive native integer n_features range matches source's int32 column limit.
fit only validates controls and transform does not require a fitted model.
The native byte implementation matches sklearn's MurmurHash3 x86_32 at seed
zero. Categorical keys represent UTF-8 text. Numeric item keys and string-mode
tokens may also contain raw bytes corresponding to Python byte names. Native
records do not infer Python repr(bytes_key) when combining a byte key with a
string category. The public `murmurhash3_32` helper is available through both
`sklearn_murmurhash` and `use sklearn`. It accepts raw-byte/UTF-8 character
strings, int32 scalar keys, bounded int64 scalar keys representing Python
integers, logical scalar keys, and int32 arrays of ranks 1 through 15. Array
results preserve shape and support strided and empty inputs. Scalars and arrays
return int64 storage: signed int32 values by default, or the full unsigned
0..4294967295 range with `positive=.true.`. A scalar int64 key must fit signed
int32; arrays require int32 elements.

The optional scalar seed defaults to zero and must fit uint32. Native 8-, 16-,
32- and 64-bit integer seeds and logical seeds are accepted; values above signed int32's
range use an int64 seed. Character lengths include embedded NULs and trailing
spaces; encode text as UTF-8 bytes before calling. The portable modular
arithmetic avoids signed overflow and assembles words explicitly little-endian.
The underlying byte kernel is unchanged. Successful calls preserve IEEE state.

```fortran
program murmurhash_example
 use sklearn, only: murmurhash3_32
 use, intrinsic :: iso_fortran_env, only: int32,int64
 implicit none
 integer(int32) :: keys(2,2)
 integer(int64), allocatable :: hashes(:,:)
 integer(int64) :: signed, positive
 signed=murmurhash3_32('foo')
 positive=murmurhash3_32('foo',seed=0,positive=.true.)
 if(signed/=-156908512_int64.or.positive/=4138058784_int64)error stop
 keys=reshape([0_int32,1_int32,-1_int32,42_int32],[2,2])
 hashes=murmurhash3_32(keys,seed=4294967295_int64,positive=.true.)
 if(any(shape(hashes)/=[2,2]).or.any(hashes<0))error stop
 print *, 'Seeded text and unsigned integer-array MurmurHash: PASS'
end program
```

IEEE NaN/Inf numeric values follow the installed forward-transform behavior,
including FeatureHasher's implementation despite its finite-value docstring.
Quiet arithmetic preserves IEEE results with floating-point traps enabled.
Native row sorting is stable. SciPy can use different equal-index sorting or
reduction orders, so finite ill-conditioned collision sums are also checked
against explicit forward-error bounds for diagnosis if a direct comparison
differs. The retained suite requires direct numerical comparisons within its
stated tolerance, with no accepted roundoff exceptions. Sparse inverse uses
the measured source pairwise order directly.
All hash values and CSR structure comparisons remain exact. CSR counts are
limited by the existing native integer storage capacity. See
example/structured_features.f90 for a minimal numeric/categorical example.


## Callable transforms and transformed regression targets

`function_transformer` is exported through `sklearn_preprocessing` and `sklearn`.
Its `func` and `inverse_func` procedure pointers accept a dense real(dp) matrix
with intent(in) and return an allocatable real(dp) matrix. An absent callback
means identity. Procedures and any captured/module state must remain valid for
the lifetime of the transformer and its copies. Callbacks own their numerical
domain and may change output dimensions. No Python kwargs, sparse arrays,
arbitrary object inputs, pandas output containers or metadata routing are provided.

Methods are fit, transform, fit_transform, inverse_transform and
get_feature_names_out. Transform needs no preceding fit. Defaults are
validate=false and check_inverse=true. Fit records n_features_in_ even without
validation. Optional feature_string feature_names(:) records explicit column
names; each fit resets this metadata. With validation enabled, inputs must be
nonempty and finite; forward transforms enforce a known fitted input width.
Inverse transforms validate their own input without enforcing the forward
width. Callback outputs are not separately validated by FunctionTransformer.

For feature names, set feature_names_out='one-to-one' or associate names_func.
The latter receives class(*) transformer and feature_string input_features(:),
returning an allocatable feature_string vector. An empty vector represents
unknown input names for that callback. Names are either explicitly supplied,
stored on fit, or generated as x0, x1, ... from the known input width.
A one-to-one request with no known input width/names is diagnosed rather than
returning Python's zero-dimensional object array containing None. One-to-one
names for zero-column, unvalidated inputs require explicit feature names.

When both callbacks are present, fitting optionally checks a round trip on
rows 1, 1+step, ... with step=max(1,n/100). Tolerances are rtol=1e-7 and
atol=1e-9, matching sklearn 1.6.1's dense inverse helper. Warning conditions are
reported as inverse_checked_ and inverse_consistent_ instead of Python warnings.
A failed numerical inverse check does not prevent fitting. Incompatible check
shapes are diagnosed; rank-two NumPy broadcasting and NaN/Inf comparisons are
preserved for the dense check.

`transformed_target_regressor` is exported by `sklearn_compose` and `sklearn`.
Allocate regressor and transformer from native prototypes, or associate func
and inverse_func together. Combining a transformer with callbacks is rejected.
The default base is LinearRegression; the default transformer is a validated
FunctionTransformer. Supported exact transformer types are function_transformer,
standard_scaler, minmax_scaler, maxabs_scaler, robust_scaler, power_transformer
and quantile_transformer. Fitted copies are held in regressor_ and transformer_;
prototypes are left unchanged. FunctionTransformer cloning copies its controls
and procedure pointers while dropping learned metadata.

fit accepts vector or matrix targets, with optional sample_weight. It fits the
transformer on all unweighted targets, transforms y, then fits the base with
weights where supported. Original targets and transformed training targets
must be finite and nonempty; transformed sample count must equal X's count.
Single transformed outputs accept the regression types supported by the native
base dispatcher: linear_regression and its existing descendants, sgd_regressor,
kneighbors_regressor, decision_tree_regressor/extra_tree_regressor, kernel_ridge
and dummy_regressor. Base-specific controls and limitations continue to apply.
Exact LinearRegression and Ridge additionally use the existing weighted SVD
helper. Other bases inherit the dispatcher's current weighting restrictions.

Multiple transformed outputs currently support exact linear_regression, ridge,
elastic_net, lasso, kneighbors_regressor, kernel_ridge and dummy_regressor.
These models fit outputs independently, preserving the corresponding sklearn
semantics. regressor_ then contains a target_regressor_bundle with one fitted
model_ per estimators_ slot. Joint multi-target trees and CV estimators are
rejected in this path. Storage helper types are not additional algorithms.

predict_matrix always returns a rank-two inverse-transformed result; predict
returns a vector and requires one output column. transformed_predict exposes
base predictions before inversion. training_dim_, n_outputs_,
n_transformed_outputs_ and n_features_in_ record training dimensions. Fortran's
static ranks require separate vector/matrix prediction methods. Inverse output
is otherwise controlled by the callback, without a forced original width or
finite-output restriction. score computes R2 on the original target scale,
with uniform averaging across output columns and optional score weights.

The wrapper's check_inverse defaults true and checks every max(1,n/10)-th row
with NumPy's rtol=1e-5, atol=1e-8. Its inverse flags are separate from an embedded
FunctionTransformer's flags. Original-target constant R2 can change from 1 to
0 after a one-ulp prediction difference; it is not smoothed or clamped beyond
sklearn's force_finite rule. See example/transformed_targets.f90.


## ColumnTransformer and FeatureUnion

`column_transformer` is exported by `sklearn_compose`; `feature_union` by
`sklearn_pipeline`. Both are available through `sklearn`. They combine dense
rank-two real(dp) matrices using the existing native transformer implementations.
The storage helper `transformer_branch` holds an allocatable name, an action
('transform', 'drop' or 'passthrough'), an allocatable class(*) model and a
real(dp) weight (default one). Actions drop/passthrough ignore an allocated model.
Model allocation is explicit, for example:

```fortran
allocate(columns%transformers(1))
columns%transformers(1)%name='numeric'
columns%transformers(1)%columns=[1,3]
allocate(columns%transformers(1)%model,source=scaler)
z=columns%fit_transform(x)
```

Supported exact child types are function_transformer; standard_scaler,
minmax_scaler, maxabs_scaler, robust_scaler; simple_imputer, knn_imputer,
missing_indicator; one_hot_encoder, ordinal_encoder; power_transformer,
quantile_transformer, kbins_discretizer, spline_transformer; pca, truncated_svd;
and variance_threshold. ColumnTransformer and FeatureUnion can recursively
contain either composition type. The underlying model's numerical controls
and restrictions still apply. MissingIndicator logical output is promoted to
real(dp) before weighting/concatenation, as with a numeric sklearn composition.
No supervised y dispatch, sample-weight routing, arbitrary external estimator
objects, sparse outputs, joblib parallel execution or Python parameter-search
framework is provided by this increment.

ColumnTransformer uses transformers(:) as prototypes and transformers_(:) as
fitted branches. Exactly one selector is required on every prototype branch:
columns(:) contains 1-based integer positions (duplicates/order preserved),
mask(:) is a logical vector of input width, column_names(:) is a feature_string
vector, or selector is a procedure pointer. The callback is a subroutine accepting X,
the input feature_string vector and an allocatable integer intent(out) position
vector; it is evaluated only on fit. Allocation is checked after the callback,
so an unallocated selection is diagnosed safely in optimized builds. Generated
x0, x1, ... names are supplied to the callback when explicit names are absent. A zero-length selector is valid and
its transformer is not fitted. Selections may overlap. Negative/zero native
indices are diagnosed; Python negative indices, scalar rank-one selection,
and Python slices are represented using explicit native position vectors.

remainder is another transformer_branch, with default action='drop'. Set its
action to 'passthrough', or to 'transform' and allocate its model. Its selected
columns are the sorted complement of all explicit selections, including dropped
branches. If nonempty, remainder is appended after the explicit fitted branches;
its fitted name is 'remainder'. Its weight is applied like other branches.
Fit clones child prototypes. FunctionTransformer cloning drops learned metadata
and preserves callback pointers/controls. Empty/drop branches are skipped and retain prototype
storage. Native intrinsic allocatable assignment makes independent model copies;
procedure targets and module/captured callback state remain the caller's responsibility.

fit(X,feature_names) and fit_transform(X,feature_names) optionally record explicit
feature_string names. ColumnTransformer fit uses fit_transform internally, like
sklearn. transform(X,feature_names) can then map reordered named query columns,
accept extra columns and omit fitted columns used only by dropped/empty branches.
Active names must be present and unique in the query. Without names on both fit
and query, positional queries require the fitted feature width. These explicit
arrays implement named-column semantics; they are not a pandas container API.
Global finite-value validation is delegated to children, allowing passthrough
and imputation branches to retain the appropriate NaN behavior.

n_features_in_, n_features_out_, feature_names_in_ and sparse_output_ expose
fitted metadata; sparse_output_ is always false in this dense implementation.
named_transformer_index(name) returns the 1-based transformers_ position or
zero. output_indices(name) returns the corresponding 1-based output positions;
empty/drop branches and an absent remainder return an empty vector. Branch
output_start_/output_stop_ are inclusive native bounds, with stop<start for an
empty slice. ColumnTransformer weights are read from prototype branch controls
on every transform, allowing weight changes without refitting.

Native FeatureUnion transform/name calls require a fitted graph, including
stateless-only unions. FeatureUnion uses transformer_list(:), with no column selectors: every branch
receives the complete input. Fitting updates the models in transformer_list,
matching sklearn's fitted-list convention, while Fortran value semantics do not
mutate an independently allocated caller variable. Passthrough becomes a fitted
one-to-one FunctionTransformer. fit invokes child fit; fit_transform invokes child
fit_transform when available (or fit then transform). A fit-only union has
n_features_out_=-1 because no output was evaluated; fit_transform records its
actual width and output slices. These width/slice fields are native bookkeeping.
The native API additionally accepts an empty transformer_list, returning an empty
matrix; sklearn 1.6.1 rejects an empty list during fit. An all-dropped union is
accepted by both. Native unprefixed names for an empty/all-dropped union return
an empty vector; sklearn 1.6.1 raises a NumPy empty-concatenate error on its
unprefixed all-dropped naming path. These are explicit native empty-container
adapters, not additional algorithms.
transform uses the current branch weights. A passthrough-only union need not
enforce fitted input width because its FunctionTransformer has validate=false.

Both compositions concatenate active results in branch order. If no branches
are active, they return shape (input_rows,0). Active zero-width blocks
participate in row consistency checks. A single branch may change the row count,
matching sklearn; multiple branches must have equal result row counts. The
compositions do not force the input row count onto a valid child result.

get_feature_names_out(input_features) uses explicit/stored/generated input names
and delegates child naming. verbose_feature_names_out defaults true, prefixing
branch names with '__'. False returns unprefixed names and diagnoses duplicates.
ColumnTransformer additionally accepts a name_formatter procedure pointer:
character(*) transformer_name and feature_name inputs, returning allocatable
character(:). This represents sklearn's callable formatter; Python format-string
parsing is not provided. Custom formatter output follows sklearn's callable
path without an additional uniqueness constraint. Numeric one-hot names use
shortest round-trip decimal strings with Python float decimal/exponent layout.
KNNImputer names reproduce sklearn 1.6.1's omission of all-missing columns even
when keep_empty_features retains their numeric output, so source names can have
a different length from numeric output. A child's missing name API is diagnosed.
See example/feature_composition.f90 for numeric/categorical branches and nesting.


## Sequential Pipeline

`pipeline` and the storage helper `pipeline_step` are exported by
`sklearn_pipeline` and `sklearn`. Allocate steps(:), set each step's allocatable
name, and allocate its model from a native estimator/transformer. action defaults
to 'model'; 'passthrough' represents sklearn's None/'passthrough'. Drop is not
a pipeline action. Names must be unique, omit '__' and avoid constructor-control
names. At least one step is required. For example:

```fortran
allocate(model%steps(2))
model%steps(1)%name='scale'
allocate(model%steps(1)%model,source=scaler)
model%steps(2)%name='regress'
allocate(model%steps(2)%model,source=regressor)
call model%fit(x,y)
predicted=model%predict(x)
```

Fitting updates the models inside steps, matching sklearn's default fitted-step
convention. Allocatable assignment/copying preserves native value semantics;
independently allocated caller variables and sliced/copied pipelines do not
share mutable learned arrays. Procedure targets and callback module/captured
state remain the caller's responsibility. No joblib memory cache, Python
get_params/set_params framework or metadata routing is provided.

Intermediate transformers always use fit_transform, including TargetEncoder's
cross-fitted training encodings. A final transformer uses fit on Pipeline fit,
and fit_transform on Pipeline fit_transform. Targets are passed unchanged
through intermediate steps. Final estimator type determines classification or
regression independently of target dtype: integer regression targets become
real-valued regression data, and integral real classification labels are checked
and converted to native integer labels. Native labels must fit default integer.
Each child retains its existing data-domain and parameter restrictions.

Supported transformer steps include the composition dispatcher's 17 existing
unsupervised types, column_transformer, feature_union, nested pipeline,
select_k_best, generic_univariate_select and its select_percentile/select_fpr/
select_fdr/select_fwe descendants, and target_encoder. Selectors preserve their
native typed-target conventions: integer targets use classification scoring,
real targets regression scoring unless the native selector's controls override
that choice. For regression scoring this corresponds to explicitly selecting
f_regression in sklearn, rather than its Python SelectKBest default f_classif.
TargetEncoder keeps its own configured/auto target-type rules.

Pipelines can appear inside ColumnTransformer/FeatureUnion branches as well as
contain either graph type. An internal abstract dense_transformer protocol
provides this recursive bridge without a circular module dependency. It is an
implementation interface, not another algorithm. The current parallel graph
fit API does not forward y, so a pipeline embedded in such a branch must be
fittable without a supervised target. An outer sequential pipeline does forward
y to its supervised steps.

Final estimators include the native base dispatcher's classifier and regressor
types, nested pipelines and transformed_target_regressor. Classifiers include
logistic_regression and its native descendants, Gaussian/multinomial-family NB,
SGD, k-neighbors, decision/extra trees, perceptron, passive-aggressive,
ridge-classifier families, LinearSVC/SVC and DummyClassifier. Regressors include
linear_regression and its native descendants, SGD, k-neighbors, decision/extra
trees, kernel_ridge and DummyRegressor. Exact LinearRegression and Ridge use
the existing weighted SVD helper. Other bases retain the dispatcher's weighting
limits. Matrix targets currently require a transformed_target_regressor final
estimator, directly or inside a nested pipeline; other native scalar-target
bases are not silently replaced with independent multioutput models.

fit accepts X alone, a real target vector, an integer target vector, or supported
real matrix targets. Optional sample_weight goes to the final estimator, with
semantics equivalent to final_step__sample_weight in a Python pipeline. It does
not train intermediate scalers/selectors with weights. fit_transform accepts
optional vector targets and requires a transformer/passthrough final step.
transform requires every active step to transform; inverse_transform requires
all active steps to provide a native inverse and applies them in reverse order.
Imputer/one-hot inverse paths absent from the underlying native types remain
unsupported. A FunctionTransformer's default identity inverse remains its own
contract, even when its forward callback changes width.

predict returns a real vector for scalar regression; predict_matrix returns
rank-two regression output, including multiple outputs from a supported final
TTR. predict_class returns integer classifier labels. predict_proba and
decision_function delegate to supported final classifier methods; binary
native decision scores have shape (samples,1). Methods are present as native
bindings and diagnose unavailable final-estimator capabilities. Native
transform/predict/score/name/inverse calls require fitting first, including
stateless-only pipelines. predict_log_proba, clustering-only final estimators,
fit_predict, partial_fit and arbitrary external estimator objects are outside
this increment's dispatch.

score delegates the final estimator's score semantics after preprocessing:
accuracy for classifiers, R2 for ordinary regressors/TTR, and the native GLM's
D2 for Tweedie/Poisson/Gamma descendants. Optional score weights are supported
where the underlying native score permits them; weighted native GLM D2 remains
unsupported. Pipeline scoring transforms each input once before delegating.
Targets and weights are validated by the relevant child/score helpers; the
pipeline does not impose the original X row count on a valid row-changing
transform before final fitting.

get_feature_names_out(input_features) chains supported child name methods.
Optional explicit feature_string names model named dense input; standard child
outputs are numeric matrices. Names remain available to fitting while steps
are passthrough or unvalidated identity FunctionTransformers; other numeric
outputs drop the input-container naming state. The pipeline records original
input metadata separately for chained output-name generation. TargetEncoder
multiclass names preserve integer versus real target-label formatting.

named_step_index(name) returns a 1-based index or zero and works before fitting.
Access fitted models through steps(i)%model. slice(first,last) returns an
independent, contiguous, inclusive 1-based pipeline copy; negative indices,
strides and Python's shared estimator references are not represented by this
helper. Fitted slices can transform/invert or expose names for a preprocessing
prefix. Slice input metadata comes from the first selected step's fitted input.

n_features_in_, feature_names_in_, n_features_out_, estimator_kind_, target_rank_
and classes_ provide native bookkeeping. estimator_kind_ is zero for a
transformer, one for a classifier and two for a regressor; classes_ is copied
on fitting. n_features_out_ is known after fit_transform or a final passthrough,
and otherwise -1. Step input_width_/output_width_/input_names_ record fitted
stage boundaries; integer_target_ records supervised label representation.
These are stored fields rather than Python delegated properties. In particular,
an all-passthrough native pipeline can generate x0, x1, ... names from recorded
width; Python can return None on that empty-transform naming path.
See example/sequential_pipeline.f90 for an imputation/scaling pipeline inside a
column transformer followed by regression.


## SelectFromModel

Import select_from_model from sklearn_feature_selection, sklearn, or the
implementation module sklearn_model_selection_features. Configure a native
base with allocate(selector%estimator,source=base), or pass base as the optional
estimator argument to fit/fit_transform. The selector stores independent copies;
its fitted child is estimator_. Caller objects are not mutated. With prefit=true,
fit copies a supported fitted model; get_support and transform can also use the
configured prefit estimator directly before fit. Native feature names require
fit. Fitted n_features_in_ records the dense input width.

Signatures (optional arguments shown in brackets):

```
call selector%fit(x, y_real_or_integer [,estimator,sample_weight,feature_names])
call selector%fit(x, y_matrix [,estimator,feature_names])
call selector%fit(x [,estimator,feature_names])  ! prefit=true only
z = selector%fit_transform(...)               ! same argument sets
call selector%partial_fit(x,y_real [,sample_weight,feature_names])
call selector%partial_fit(x,y_integer [,classes,sample_weight,feature_names])
z = selector%transform(x)
original_width = selector%inverse_transform(z)
mask = selector%get_support()
indices = selector%get_support_indices()      ! 1-based
scores = selector%feature_importances()
threshold = selector%threshold_value()
names = selector%get_feature_names_out([input_features])
```

During fit/fit_transform, target representation does not choose the estimator
role: a regression child accepts integer targets and a classifier accepts integral,
in-range real targets. Matrix targets require a native multi-task estimator.
fit without targets requires prefit=true; targets/weights are ignored for a
prefit child. Fitting imports optional feature_string names. Explicit names
passed to get_feature_names_out must match fitted metadata; otherwise names
are generated as x0, x1, ... . inverse_transform fills removed columns with zero.
Zero selected columns are allowed for transform; inverse_transform requires
nonempty finite input and the selected width.

threshold='auto' selects 1e-5 for Lasso/LassoCV, L1 ElasticNet/multi-task variants
and prefit L1 SGD flags; otherwise it uses the mean importance. Supported text
controls include 'mean', 'median', '1.25*mean' and '0.75 * median'. To supply a
numeric threshold set threshold='value' and numeric_threshold=<real>, including
positive/negative infinity. This two-field spelling replaces Python's union
of string/float/None. threshold_value() computes the current threshold, including
on a direct prefit model; it replaces Python's threshold_ property. NaN numeric
thresholds, nonfinite scales/importances and invalid expressions are rejected.

norm_order is real storage for a nonzero integer or positive/negative infinity.
Vectors use absolute values; matrices use column norms over response/class
rows. max_features=-1 means no cap, otherwise it is an integer in [0,p]. Caps
are computed into max_features_ on fit/first partial_fit and applied before the
threshold with stable descending order (earlier columns win exact ties). The
support is recomputed when requested from current fitted importances and controls.

importance_getter is 'auto', 'coef_', 'feature_importances_' or 'callback'. The
native coefficient adapters cover linear_regression descendants, logistic
regression descendants, ridge classifiers, perceptron/PA classification, SGD
and multi-task linear models. Tree adapters cover CART/ExtraTree descendants,
random forests/ExtraTrees descendants and gradient boosting. Native fit/weight
restrictions of these children apply. Custom importance callbacks can also
extract from other supported native base-dispatch models. Arbitrary Python
attribute paths are represented through a callback rather than reflection.

For importance_getter='callback', associate importance_func with a subroutine
(model,values,matrix): class(*) intent(in) model, allocatable real(dp)
intent(out) values(:,:), logical intent(out) matrix. A vector is represented
by one row and matrix=false; matrix=true applies norm_order down the rows.
Associate max_features_func with an integer function(x) returning a valid cap;
this is evaluated once per fit or first partial_fit. A callable cap requires
fit even for a prefit estimator. Procedures must outlive the selector.

partial_fit supports the existing SGD regression/classification bases and
prefit copying. Its typed entries use real targets for SGD regression and
integer labels for SGD classification. On the first SGD classification call pass the complete classes
array; later calls retain model state and cap. First cloning from an already
trained SGD base discards its fitted state, matching sklearn clone semantics.
Pipeline supports the selector as a supervised intermediate or final transformer;
its current weight forwarding applies to the final estimator. Parallel column
and feature graphs do not route supervised targets to this selector.


## General parameter search

Import grid_search_cv/randomized_search_cv and parameter helpers from sklearn_search
or sklearn. The existing sklearn_model_selection module remains independent of
these meta-estimators to avoid dependency cycles. Each search stores an allocated
class(*) estimator; configure param_grid(:), with each grid containing axes(:).
An axis has an allocatable name and values(:) of parameter_value, made by param
(real(dp)), param(integer), param(logical), param(character), or param() for None. Axes are sorted
by name; products use rightmost-fastest order, and arrays of grids concatenate.
A grid with no axes represents one empty parameter dictionary. Axes require
nonempty values and unique names. Grid length()/at(i) and enumerate(), plus
enumerate_grids(grids), expose the same 1-based candidate order.


Histogram gradient boosting classifier/regressor models are supported as dense
Pipeline final estimators and by the shared CV and parameter-search adapters.
Fit weights, class metadata, probabilities and decision responses delegate to
the child. Meta-estimators validate matrix shape and target lengths; NaN/Inf
acceptance belongs to the child and any Pipeline preprocessing. Histogram
numeric features therefore retain their existing nonfinite-input support.

Clone sites make parameter-only histogram copies. They retain scalar controls,
monotonic/categorical selections, interaction groups and class weights, and
clear trees, encoders, score histories, RNG continuation and sticky explicit-fit
weight history. A fitted warm-start template starts fresh in each CV fold,
search candidate and refit, while ordinary Pipeline fitting retains the child's
warm-start behavior. Caller templates remain unchanged by CV/search.

Histogram scalar search controls include max_iter, max_leaf_nodes, max_depth,
min_samples_leaf, max_bins, random_state, n_iter_no_change, learning_rate,
l2_regularization, max_features, tol, warm_start, loss, scoring, early_stopping,
validation_fraction, and regressor quantile/classifier class_weight. Native
validation_count and early_stopping_mode controls are also accepted. Nested
Pipeline names use the usual step__parameter spelling. Supply param('auto') for
Source early_stopping='auto'; a logical value restores explicit boolean mode.

Use `param()` (parameter_value kind 5) for an explicit Python None value. For
histogram search, None clears max_depth/max_leaf_nodes limits, uses training-only
validation, selects default estimator scoring, or clears class weights,
monotonic constraints, categorical selections or interaction constraints.
Numeric depth/leaf/count zeros are invalid search values; bare-estimator zero
sentinels do not replace None in search axes. validation_fraction accepts a
strictly positive real fraction below one, a positive integer validation count,
or None, and replaces both native validation controls together. Array-valued
constructor controls survive cloning; their replacement by general array-valued
search axes remains outside scalar parameter storage. categorical_features can
be cleared with None or 'from_dtype' for dense ndarray-style inputs. String
interaction policies replace explicit interaction groups; replacing class_weight
clears an existing native class_weights vector. Random-state None/object inputs
remain outside the native integer-seed interface.

Native class_weights vectors correspond to encoded class positions. The pinned
sklearn 1.6.1 histogram classifier applies dictionary weights after label
encoding; reference dictionaries use those encoded positions. This behavior is
recorded explicitly by the adapter checks. Histogram classifiers have no native
predict_log_proba method, matching the reference, so CV log-response requests
are rejected. One-class predict_proba retains the reference's two-column result.

For randomized_search_cv configure n_iter (default 10) and random_state (default
0, nonnegative native integer). Finite spaces sample without replacement, capped
at the total grid length. To represent a distribution, leave an axis's values
unallocated and associate rvs with a function(legacy_random_state) returning a
parameter_value. If any distribution is present, sampling uses replacement and
chooses each supplied grid uniformly, matching ParameterSampler. A distribution
callback may use the legacy RNG's uniform/normal/integer_index methods and must
outlive the search. Grids cannot be exhaustively enumerated with distributions.
Direct helper sample_parameters(grids,n_iter,random_state) uses the same policy.
Large spaces are sampled by mixed-radix indexing without exhaustive expansion.

Call fit(x,y[,sample_weight]) with real or integer vector y. task='auto' recognizes
supported classifier models (including Pipeline tails); a regressor accepts
integer targets, and a classifier accepts integral in-range real labels.
Regression targets are converted to real before fitting; a Pipeline transformer
whose native scoring choice depends on integer target representation therefore
receives real targets through this search API. Use a custom fitting callback
for a different native target-typing convention.
task='regression'/'classification' is available for custom adapters. cv defaults
to 5 and produces unshuffled KFold/StratifiedKFold; the latter encodes classes by
first appearance, as sklearn. Supply cv_splits(:) of index_split for arbitrary
folds, including precomputed group/time splits. Indices are 1-based, nonempty and
in range; duplicates and train/test overlap are accepted. Fit weights are sliced
for each training fold and used for the final refit; CV scoring is unweighted,
as with disabled source metadata routing. X is a dense real64 matrix and y
is a vector; feature-value validation is delegated to the estimator.

The default scoring='auto' uses estimator scoring. Built-in classifier names:
accuracy, balanced_accuracy, f1_macro, f1_weighted, neg_log_loss and binary roc_auc.
Regression names: r2, neg_mean_squared_error, neg_root_mean_squared_error and
neg_mean_absolute_error. Regression GLM auto scores retain the native D2 score.
The default neg_log_loss scorer infers test labels and requires the probability
class count to match, as sklearn; a custom scorer can provide explicit label
semantics. Associate scorer_func with a scalar function(model,x,yr,yi) instead
of a name, or allocate scorers(:) for named multiple metrics. search_scorer has
64-character name/scoring fields and an optional func with that same signature.
Only one target optional is present, according to the task. Do not configure
both scorer_func and scorers. Procedures must outlive the fitted search.

refit=true is the default. Single-metric refit chooses the first minimum-rank
candidate; multiple metrics require refit_metric to name the selection metric.
refit=false omits best_estimator_; single-metric searches still store best
metadata, while multi-metric searches have best_index_=0. Associate refit_func
with integer function(search_cv_results) to choose a 1-based candidate, with
refit=true. Callable refitting omits the best_score_ value/availability flag.
best_score_available_ distinguishes absent scores from valid NaN results.
For a multi-metric callable refit, score delegation additionally needs an
explicit refit_metric; the source callable-refit multi-metric score method has
no named selection metric. Refit models and parameter sets are independent
native value copies; scalar callback pointers retain their procedure targets.

cv_results_ stores params(:), metric_names(:), split_test_score(candidate,fold,
metric), mean_test_score(candidate,metric), std_test_score and rank_test_score.
return_train_score=true adds analogous train arrays. Ranks use exact minimum
rank ties; NaNs rank below finite scores, and all-NaN columns have rank 1.
Native timing arrays fit_time/score_time are candidate-by-fold, with mean/std
vectors. n_splits_, n_features_in_, folds_, best_index_, best_params_, best_score_,
classes_ and refit_time_ provide bookkeeping. n_features_in_ records input width
even without refitting. best_index_ is 1-based; zero means unavailable. Standard
deviations use population normalization. Fold means are unweighted across folds.

After refit, predict(x) returns real regression values; predict_class(x) returns
integer labels. predict_proba and decision_function delegate supported native
capabilities, with binary margins stored as n-by-1 matrices. score(x,y) uses the
fitted selected scorer. A later fit clears previous best models and train-score
arrays. Access the fitted child directly through best_estimator_.

Built-in setters cover common scalar controls of Ridge/OLS/ElasticNet and
logistic models, SGD, Gaussian/discrete NB, neighbors, CART/ExtraTree, forests,
gradient boosting, SVC/LinearSVC, scaling, PCA and simple/model-based selectors.
Nested names such as model__alpha address Pipeline steps; selector estimator__
paths and transformed-target regressor__ paths are supported. A Pipeline step
can be set to the text 'passthrough'. Unimplemented parameter paths are errors;
there is no silent acceptance. Native child option restrictions still apply.

For other parameter structures, associate set_params_func with subroutine
(model,parameter_set). For a custom estimator fitter, associate fit_func with
subroutine(model,x,yr,yi,sample_weight). Model arguments are class(*), x is a
real matrix, and targets/weights are optional vectors with the same typing as
the scoring callback. A fitter must reset training state on each call, as a
cloned estimator would. These hooks also support custom native regression
models with task='regression'; default prediction adapters remain restricted
to known native model types. Callbacks can inspect best_estimator_ directly.
The sole supported error_score policy is 'raise', which is the native default.
No parallelism, fit-error recovery, arbitrary Python reflection, sparse arrays,
unsupervised fitting or matrix targets are implemented here.


## General cross-validation

Import cross_validate, cross_val_predict, cross_val_predict_class and option/
result helpers from sklearn_validation or sklearn. The general cross_val_score
is exported only by sklearn_validation; the facade retains its older typed
linear/logistic helper. When using both modules, rename the general function:

```
use sklearn_validation, only: cv_score=>cross_val_score
```

```
results = cross_validate(estimator,x,y[,options,sample_weight])
results = cross_validate(estimator,x[,options,sample_weight]) ! no target
scores = cv_score(estimator,x,y[,options,sample_weight])
scores = cv_score(estimator,x[,options,sample_weight])
predictions = cross_val_predict(estimator,x,y[,options,sample_weight])
labels = cross_val_predict_class(estimator,x,y_integer[,options,sample_weight])
```

x is a finite real(dp) matrix. Supervised y is a real or integer vector. Options
are a cross_validation_options value; default cv=5, task='auto', scoring='auto',
method='predict', error_score='raise'. Task auto recognizes supported native
classifier prototypes and Pipeline tails; explicit 'classification'/'regression'
support custom native adapters. Integral, in-range real class labels are accepted.
An integer regression target fits real-valued bases; its integer representation
is preserved through default native Pipeline fits so supervised selectors retain
their native scoring dispatch. Custom fit callbacks receive real regression or
integer classification targets, according to task.

options%cv_splits(:) overrides cv with index_split values containing allocated,
nonempty 1-based train/test indices in range. Otherwise classification uses
unshuffled StratifiedKFold with first-appearance class encoding; regression and
no-target cases use KFold. cross_validate allows repeated tests and arbitrary
valid folds. cross_val_predict additionally requires every sample exactly once
in held-out indices; missing/repeated entries are errors. Predictions restore
the original sample order even when folds/test indices are nonmonotone.

Scoring names and search_scorer records reuse the parameter-search adapters.
Set options%scoring to a supported single metric, associate scorer_func with a
scalar callback, or allocate scorers(:) for named multiple metrics. Names/scoring
fields have length 64. Scalar callbacks have signature function(model,x,yr,yi),
with class(*) intent(in) model, real(dp) x(:,:), optional real(dp) yr(:), optional
integer yi(:), returning real(dp). At most one target is present. No-target
scoring requires explicit callbacks. Do not set both scorer_func and scorers.
The general scalar wrapper rejects multiple-scorer arrays and suppresses train
scoring/returned models/indices, regardless of the corresponding option flags.

cross_validation_result contains test_score(fold,metric), metric_names(:),
fit_time(:), score_time(:), n_splits and n_features_in. Set return_train_score to
allocate train_score(fold,metric), return_estimator to allocate estimators(:), and
return_indices to allocate indices(:). Each cv_estimator slot has an allocated
class(*) model containing that fold's fitted copy. No final full-data refit is
performed; caller templates remain untouched. Fit weights are sliced by training
indices, including duplicates; scoring is unweighted with disabled metadata
routing. Pipeline weights reach the final estimator. Existing native child
weighting/solver restrictions apply. Times are native wall-clock measurements
and exclude train scoring from score_time, following sklearn's ordering.

cross_val_predict returns an allocated real(dp) matrix: n-by-1 for scalar
regression/class predictions and binary decisions, or n-by-nclass for ordinary
class response matrices. method accepts 'predict', 'predict_proba',
'predict_log_proba' and 'decision_function'; the latter three require a classifier.
Global sorted integer labels are encoded to 0..k-1 before response-method fits,
as sklearn does. Missing fold classes get zero probability columns or
-huge(1._dp) log/margin columns. Missing-class decision outputs must represent
more than two fold classes and have compatible column widths. Built-in NB and
boosting log methods preserve stable log values. Other supported log APIs use
quiet log(probability), including -infinity for zero; KNN has no such API.
The typed class adapter requires method='predict', classifier task and one
integral finite response column, returning an allocated integer vector.

Associate fit_func with subroutine(model,x,yr,yi,sample_weight), using class(*)
intent(inout) model and the optional target/weight vectors above. It must reset
fitted state as a fresh clone would. No-target default fits use supported native
composition transformers; weights there require an explicit fitter. Associate
response_func with function(model,x,method) returning an allocated real(dp)
matrix for custom prediction adapters. For classifier response alignment,
classes_func may provide an allocated integer vector of that fitted model's
encoded class indices. Otherwise native class metadata are used. Encoded classes
must be unique and in global range. Procedure targets must outlive their use.

This API supports serial dense/vector tasks, explicit fail-fast diagnostics,
known native default adapters and custom native callbacks. It has no general
Python cloning/reflection, sparse or precomputed pairwise slicing, metadata
routing, parallelism, fit-error replacement, matrix/multilabel targets or
no-target OOF prediction. The broader sklearn translation remains ongoing.


## Learning curves and permutation significance tests

`sklearn_validation` and the `sklearn` facade now expose `learning_curve`,
`validation_curve` and `permutation_test_score`, adapted from sklearn 1.6.1
`model_selection/_validation.py` and `_split.py`. These functions add no estimator
classes: the inventory remains 217 core types and 125 source modules, with 126
native test programs. There are now 106 core reference suites retaining 429,685
result groups, plus the separate 42-group legacy NumPy RNG suite. The new
34-case rejection registry brings 16 registries to 3,124 cases.

Learning curves accept real or integer targets, or no targets with a scoring
callback. `learning_curve_options` extends `cross_validation_options`; supply
fractional `train_sizes` in (0,1] or integer `train_counts`, never both. Defaults
are five evenly spaced fractions from 0.1 to 1. Sizes are sorted and deduplicated
against the first fold's training length. Later shorter folds clip their prefixes;
`actual_train_sizes` records the resulting counts. Seeded optional training-index
shuffles use the existing NumPy-compatible legacy RNG. Results contain folds,
sizes, and train/test score matrices indexed by size then fold. Optional timing
matrices report individual fits, with test scoring time for batch fits and both
train/test scoring time for incremental fits, matching the pinned source.

Batch fits start afresh for each size/fold. Incremental learning is available for
SGDRegressor, SGDClassifier and GaussianNB through
`exploit_incremental_learning`; fitted prototype state is cleared, each fold gets
one model, and successive chunks update it with partial_fit. Classifiers receive
the full target class set. Custom models can supply `partial_fit_func` and
`incremental_init_func`; the latter must clear any custom fitted state. Pinned
sklearn 1.6.1 forwards fit parameters unsliced on its incremental path, so full
vector sample weights normally fail the child learner's chunk-length check here
as well. Empty chunks on uneven folds also retain the source learner's rejection.

Validation curves take a parameter name and typed `parameter_value` array made
with `param(...)`. Parameter order and duplicates are retained; each value/fold
gets a fresh fit. Native nested Pipeline parameters and an optional
`set_params_func(model, parameter_set)` callback use the existing search adapters.
The result stores the parameter range, folds, and train/test score matrices.

Permutation tests return the observed mean CV score, all permuted scores, and
`pvalue=(1+count(permuted_score >= observed_score))/(1+n_permutations)`. A positive
permutation count is required (default 100); the seed defaults to zero. Optional
integer groups constrain target shuffling within each group. Default classifier
folds are recomputed for each permuted target; explicit folds remain fixed.
One cloned model is reused across folds within each observed/permuted run,
matching the pinned source, including custom fit callbacks. Fit weights retain
their original row association and are sliced per fold. NaN comparisons do not
count as exceedances.

Scope remains serial dense real64 X, vector targets, scalar scoring and
`error_score='raise'`, with the existing child estimator restrictions. Sparse
inputs, metadata routing, parallel execution, recoverable errors and multioutput
targets are not provided. Native callbacks receive normalized targets; ordinary
Pipeline fits retain original integer regression targets. Procedure pointer
lifetimes remain the caller's responsibility. No extension algorithms or new
dependencies were introduced. Original contributions remain MIT, with retained
sklearn BSD attribution.

The direct source suites retain 2,733 learning-curve groups over 360 fixtures,
1,584 validation-curve groups over 264 fixtures and 960 permutation groups over
240 fixtures. Learning fixtures include 21 matching source rejections for
one-class prefixes or empty incremental chunks. Comparisons cover complete
score arrays, prefix sizes, fold indices, fit traces, callback counts, parameter
order, incremental resets, seeded shuffles, groups, nonfinite scores and exact
p-values. Timing checks compare shapes and nonnegative values, not wall times.
See `example/model_learning_curves.f90` for a complete public API example.


## Seeded regression, manifold and quantile sample generators

Seven additional sklearn 1.6.1 datasets are available from `sklearn_datasets`
and the `sklearn` facade. Implementation is in `sklearn_sample_generators`,
adapted from `datasets/_samples_generator.py` with retained BSD-3-Clause
attribution. There are now 126 core source modules and 127 native test programs;
the estimator/transformer/splitter inventory remains 217. The new reference suite
brings 107 core suites to 430,357 retained result groups. The separate 42-group
NumPy RNG suite remains excluded. Twenty-one rejection cases bring 17 isolated
registries to 3,145 cases. No public extension or dependency was added.

All outputs are allocated by the subroutine: X has shape (samples,features),
regression/latent targets are real vectors and classification labels are integer
vectors starting at zero. Samples must be positive. The interfaces are:

```
call make_friedman1(n_samples,n_features,x,y,noise,random_state)
call make_friedman2(n_samples,x,y,noise,random_state)
call make_friedman3(n_samples,x,y,noise,random_state)
call make_sparse_uncorrelated(n_samples,n_features,x,y,random_state)
call make_s_curve(n_samples,x,t,noise,random_state)
call make_swiss_roll(n_samples,x,t,noise,random_state,hole)
call make_gaussian_quantiles(n_samples,n_features,x,labels,n_classes,mean,cov,shuffle,random_state)
```

Trailing parameters are optional. Noise defaults to zero and must be finite and
nonnegative; an omitted seed deterministically selects zero. These seven routines
use independent local NumPy-compatible legacy RandomState streams and do not
change the Fortran global RNG. Required sample/feature sizes follow the existing
native dataset API rather than Python's optional size defaults. The four earlier
native dataset routines retain their existing RNG behavior.

Friedman1 requires at least five features; only the first five enter its nonlinear
response. Friedman2 and Friedman3 share the four-feature ranges of the electrical
circuit benchmark, using square-root and arctangent responses respectively.
Sparse uncorrelated regression returns a dense Gaussian design, four informative
linear terms and unit Gaussian response noise. At least four features are required;
the pinned Python implementation fails by indexing for smaller positive counts,
while native code provides an explicit diagnostic.

S-curve and Swiss roll return noisy three-dimensional coordinates plus the clean
latent coordinate t. Swiss roll supports the source `hole` option, default false,
including its discrete corner draws and parameter order. Even a single sample
returns a length-one native t vector, whereas Python squeezes t to a scalar.
Gaussian quantiles support a finite mean vector (default zero), scalar isotropic
covariance (default one, including zero), class count (default three), and optional
sample shuffling (default true). Samples must be at least the class count. Radial
sorting precedes label allocation; any remainder belongs to the last class.

Draw order follows the source, including row-major feature draws, cached Gaussian
values, manifold noise generated in (3,samples) order, Gaussian quantile draws
before sorting, and legacy Fisher-Yates shuffling. Source comparisons check full
feature and target arrays, not only moments. The suite retains 672 groups over
336 fixtures: seven generators, four seeds and twelve configurations, including
one-row outputs, odd lengths, high feature counts, zero/nonzero noise, hole/no-hole,
zero covariance, shifted means, singleton classes and uneven class allocation.
It also runs 21 isolated invalid-input cases.

Run `python validation/compare_sample_generators.py --profile checked`, or use
`--profile release` / `--executable` for an existing binary. The public example is
`example/synthetic_sample_generators.f90`. Python is used only for validation.
Original native contributions remain MIT; sklearn-derived portions retain the
existing upstream BSD notice and the existing RNG notices remain applicable.


## Clustered classification and Hastie benchmark generators

`make_classification` and `make_hastie_10_2` are now exported by
`sklearn_datasets` and the facade. They adapt sklearn 1.6.1
`datasets/_samples_generator.py` in `sklearn_classification_datasets`. The
`classification_dataset_options` type stores generation parameters; it is not
counted as an estimator. The inventory remains 217 core estimator/transformer/
splitter types, with 127 source modules and 128 native test programs. There are
108 core reference suites retaining 430,965 groups, plus the separate 42-group
legacy RNG suite. Thirty-three new isolated rejection cases bring 18 registries
to 3,178 cases. No extension algorithm or new dependency is introduced.

```
type(classification_dataset_options) :: options
options%n_informative=4
options%n_redundant=2
options%n_repeated=1
options%n_classes=3
options%weights=[.2_dp,.3_dp]
options%random_state=42
call make_classification(120,9,x,labels,options)
call make_hastie_10_2(120,x,labels,random_state=42)
```

Both routines allocate real X matrices and integer label vectors. Native sample
and feature counts are required, following the existing dataset API; an omitted
seed deterministically uses zero rather than Python's global random state.
`make_classification` accepts optional options with Python's remaining defaults:
2 informative, 2 redundant, 0 repeated features; 2 classes and 2 clusters per
class; flip_y=0.01; class_sep=1; hypercube=true; shift=0; scale=1; shuffle=true.

The generator covers distinct binary hypercube vertices, scaled random polytopes,
per-cluster random covariance, redundant linear combinations, repeated columns,
uninformative Gaussian columns, weighted cluster allocation, randomly replaced
labels, affine transforms, sample shuffling and independent feature shuffling.
Informative dimensions above 30 follow the source's leading random bits plus
30-bit distinct vertices. Empty clusters still consume their covariance draws.
Full and partial class weights retain source truncation and cyclic remainder
allocation. Weights are not normalized: totals below one receive the remaining
samples, and overallocated clusters are clipped to the requested row count, as
in the source. A missing last class weight is inferred from one minus the sum.

Options `feature_shift(:)` and `feature_scale(:)` represent Python vector
transforms and override the corresponding scalar fields. `random_shift` and
`random_scale` represent Python shift=None and scale=None. Random flags cannot
be combined with explicit vectors. Scalars and vectors must be finite; scalar
scale must be positive, while vector scales may include zero and negative
entries, matching the source array parameter path. Native weights must be finite
and nonnegative, including an inferred last class; negative-weight slice behavior
accepted incidentally by Python is outside the native scope. Cluster products and
weighted cluster sizes must fit native default integers. Noise fractions must be
in [0,1], class separation positive, feature blocks must fit, and the requested
vertices must be representable by the informative dimensions.

Hastie 10.2 generates ten standard Gaussian features with labels +1 where squared
radius exceeds 9.34, and -1 otherwise. Labels are native integers rather than
Python's float array, with identical class values. Both generators use independent
local legacy RandomState-compatible RNG streams and leave caller options intact.

The shared bagging sampling helper now allocates its population pool only for
its permutation branch. Tracking and reservoir selection retain their previous
random draws without a needless population-sized allocation; this makes sampling
small vertex sets from a 2**30 population practical. Native tracking membership
uses a linear search, so very large tracked subsets can still be expensive.

The new source suite retains 608 result groups over 304 fixtures: 256 clustered
classification fixtures (32 configurations, eight seeds including the largest
native positive default integer) and 48 Hastie fixtures, including 12,000-row
benchmark draws. Complete features and labels are compared against sklearn.
Cases cover each sampling branch, empty and overallocated clusters, inferred/
zero/unnormalized weights, all feature blocks, one class, all/no label flips,
high informative dimensions, random polytopes and scalar/vector/random affine
transforms. There are also 33 isolated invalid-input checks.

Run `python validation/compare_classification_datasets.py --profile checked`;
use `--profile release` or `--executable` for an existing canonical driver.
See `example/classification_sample_generators.f90` for public usage. Original
native contributions remain MIT with retained sklearn BSD and existing RNG
notices. No external repository was imported.


## Gaussian-process covariance kernels and fitted kernel snapshots

`sklearn_gp_kernels`, also exported by `sklearn`, provides RBF, Matern,
RationalQuadratic, ExpSineSquared, DotProduct, ConstantKernel and WhiteKernel
counterparts through a value-type `gp_kernel`. Constructors are
`rbf_covariance(length_scale,fixed)`, `matern_covariance(length_scale,nu,fixed)`,
`rational_quadratic_covariance(length_scale,alpha,fixed_length,fixed_alpha)`,
`periodic_covariance(length_scale,periodicity,fixed_length,fixed_periodicity)`,
`dot_product_covariance(sigma_0,fixed)`, `constant_covariance(constant_value,fixed)`
and `white_covariance(noise_level,fixed)`. Parameters have sklearn's defaults.
RBF and Matern accept scalar or per-feature length scales. Matern supports all
positive finite nu values and positive infinity, with closed forms for 0.5, 1.5,
2.5 and infinity and a log-scaled Bessel K evaluation otherwise.

Kernel expressions support sum, product and integer/real powers, including
nonnegative real64 constants on either side of + or *. Flat internal expression
storage gives independent value copies without recursive allocation ownership.
The public methods are `%matrix(x[,y])`, `%diag(x)`, `%gradient(x)`, `%theta()`,
`%with_theta(theta)`, `%n_dims()` and `%is_set()`. Gradients are with respect to
log hyperparameters, in source order: left before right in compositions, alpha
before length scale for RQ, length scale before periodicity for periodic kernels.
Fixed flags omit whole parameter groups from theta and gradient width, including
all coordinates of a fixed anisotropic length scale. Power exponents and Matern
nu are not included in theta, matching sklearn. `%with_theta` returns a copy.

White noise contributes only on the diagonal of auto covariance. A supplied Y
always produces zero white cross covariance, even for identical arrays. Kernel
diagonals use a direct O(samples * expression_nodes) path. Gradients accept only
auto covariance, represented by their x-only signature. Length scales, RQ alpha
and periodicity must be finite and positive; constants, white noise and dot-product
sigma_0 finite and nonnegative. Zero active scalar values use negative-infinite
log theta, as in the source. Invalid real powers raise a diagnostic; gradients
at zero bases use zero for nonnegative powers. Inputs remain nonempty finite
dense real64 matrices. Hyperparameter bounds and optimizer integration,
PairwiseKernel/CompoundKernel adapters and sparse/object inputs are not provided.

Both `gaussian_process_regressor` and `gaussian_process_classifier` accept an
optional `%kernel` expression. This replaces their legacy amplitude/length-scale
RBF configuration (and GPR white-noise field). When no expression is set, existing
scalar controls retain their meaning. Fit clones the configured kernel into an
internal snapshot, so later input-kernel or scalar edits do not alter an existing
fit; a subsequent fit uses the changed configuration. This also fixes the older
GPR behavior of consulting live scalar kernel controls during prediction.
GPR now supports unfitted prior predictions: zero means, kernel covariance and
kernel standard deviations. Posterior covariance is returned without diagonal
clipping, matching sklearn; standard deviations clip negative roundoff variances.
The existing scalar alpha, vector-target regression, binary/OVR classification,
normalization and fixed-parameter training scope remains. Automatic hyperparameter
optimization, GPR multiple targets, vector alpha and posterior sampling remain
outside this increment. Set `optimizer=None` for the Python reference equivalent.

General Matern values use an adapted MIT SciFort Bessel helper from
`c:/fortran/scifort/src/special/bessel_k.f90`, source SHA256
`b03ec89063b912c46e2d0899d79f10eb0375b81cc978ffb2808fc82798d0a53d`.
Its copyright header is retained and the full license is in LICENSES/scifort-MIT.txt.
Only the implementation support module is imported; SciFort is not linked and
its additional Bessel APIs are not exported by the facade. General Matern length
gradients use an analytic Bessel-ratio identity. The pinned source approximates
these with a 1e-10 forward difference; comparisons therefore also use independent
1e-5 central differences of sklearn kernel values. This numerical choice adds no
extension algorithm. All kernel algorithms have sklearn counterparts; original
native interfaces remain MIT with retained sklearn BSD notices.

The inventory remains 217 core estimator/transformer/splitter types, with 129
source modules and 130 native test programs. Kernel expression/evaluation storage
is counted separately from that estimator inventory. There are 109 core reference
suites retaining 440,097 groups, plus the separate 42-group legacy RNG suite.
Twenty-seven new rejection cases bring 19 isolated registries to 3,205 cases.

The new suite retains 9,132 groups over 876 fixtures: 300 standalone kernel,
288 GPR and 288 GPC fixtures. It compares auto/cross matrices, diagonals, theta,
fixed groups, gradients, cloning, shifted parameters, prior/posterior predictions,
uncertainty, Cholesky/dual state, binary/multiclass probabilities and likelihoods,
fitted snapshots and refits. There are also 45 independent general-Matern central
gradient groups and 48 SciPy log-Bessel support points within the stated group
count. Duplicate rows, zero scalar kernels, anisotropy and nested expressions are
retained. The development central-gradient maximum error was 3.82e-10; source
forward-difference gradients differed by up to 1.22e-4 due to their small step.
The source comparison uses 3e-4 tolerance for those noisy gradients and stricter
central-difference checks, rather than claiming bitwise equivalence.

Run `python validation/compare_gp_kernels.py --profile checked`; use
`--profile release` or `--executable` for completed binaries. The existing
`compare_gp_classification.py` now accepts the same profile/executable arguments,
so regression gates never need concurrent fpm invocations. See
`example/gaussian_process_kernels.f90` for a complete public example.


The GP kernel suite additionally retains three constant-kernel multiclass tie
certificates per profile. Each has three equally populated classes and a constant
Gram/cross matrix: the OVR heads are permutation-equivalent, so exact normalized
probabilities are 1/3 for every class. Source and native probabilities must both
satisfy this symmetry within 64*epsilon*sum(abs(Laplace_erf_coefficients)), and
reported labels must belong to the analytically tied class set. Observed source
and native labels, class counts and errors are retained in the reports. Optimized
reductions select a different tied class in these fixtures; all other label
comparisons remain exact. These three certificate groups are included in the
9,132-group total; no fixture is dropped or relabeled.


## Multi-target GP regression and marginal-likelihood kernel fitting

`gaussian_process_regressor` now supports matrix targets, observation-specific
noise, log-marginal likelihood evaluation/gradients and opt-in bounded L-BFGS-B
kernel fitting with seeded restarts. Algorithms adapt sklearn 1.6.1
`gaussian_process/_gpr.py`, with existing kernel derivatives and the already
vendored L-BFGS-B 3.0 implementation. Native defaults retain optimizer='none';
set `%optimizer='fmin_l_bfgs_b'` to learn free parameters in an explicit kernel.
Legacy scalar RBF controls remain fixed, matching the no-free-parameter default
kernel convention. GPC optimization is not added in this increment.

Use `%fit(x,y)` with a real vector or (samples,targets) matrix. Scalar `%alpha`
is retained; an allocated `%alpha_values(:)` overrides it and accepts one value
(broadcast) or one per training row, all finite and nonnegative. Noise is added
in normalized target units without target-scale adjustment, as in sklearn. The
same covariance hyperparameters are shared across independent output columns,
and joint likelihood is the sum of their likelihoods. `%n_targets=0` means
automatic; a positive count configures prior output width and validates fitted
width. `%n_targets_` and `%n_features_in_` describe the fitted data.

`%predict_multi` and `%predict_std_multi` always return (samples,targets)
matrices; `%predict_cov_multi` returns (samples,samples,targets). This explicit
rank remains for a one-column matrix, whereas Python squeezes one-target
predictions. Existing vector prediction/std/cov methods work with one target and
raise a clear diagnostic for multiple targets. Matrix `%score` averages target
R2 scores uniformly, with optional finite nonnegative sample weights; one-row
R2 returns NaN. Covariance and standard deviation scale independently with each
target's normalization. Matrix normalization clips near-zero scales; vector
normalization replaces only exact zeros, following the source distinction.
Scalar/one-column fast-axis reductions use the existing NumPy-compatible pairwise
sum contract, including the non-binary constant-target regression case.

New fitted storage includes normalized `%y_train_`, `%alpha_multi_`, target mean/
scale vectors, and public `%kernel_`. `%alpha_`, `%y_train_mean_` and
`%y_train_std_` remain authoritative for single-target prediction compatibility;
matching matrix fields retain copies for diagnostics. Input `%kernel` remains
unchanged by fitting; learned parameters are in `%kernel_`.

`value=model%log_marginal_likelihood(theta,gradient,clone_kernel)` evaluates the
joint likelihood and optional derivative with respect to log kernel parameters.
With no theta it returns the cached fit likelihood and cannot return a gradient.
The default clone_kernel=true leaves fitted state intact; false updates fitted
kernel parameters, matching the source's side effect, without rebuilding cached
prediction factors. A non-positive-definite candidate returns negative infinity
and a zero gradient, while an invalid final fit raises a diagnostic.

`gp_kernel%bounds()` returns log bounds in (n_dims,2) form, including (0,2) for an
all-fixed expression. `%with_bounds(log_bounds)` returns a copy. Initial free
bounds default to log([1e-5,1e5]) for each parameter; composed kernels preserve
child bounds and theta clones retain them. This typed log-matrix API represents
Python's per-hyperparameter positive-domain constructor bounds. Ordered finite
or correctly signed infinite endpoints are accepted; random restarts require
finite bounds. Bounds remain in the same order as theta/gradient.

The optimizer uses ten L-BFGS correction vectors, default projected-gradient
tolerance 1e-5, ftol=2.220446049250313e-9, and 15,000 iteration/function limits,
matching SciPy defaults. `%n_restarts_optimizer` adds log-uniform initial points
from the local legacy RNG, seeded by `%random_state` (default zero). The first
run starts from the configured theta; the lowest objective is selected with
first-best tie behavior. Controls `%tol`, `%ftol`, `%max_iter` and `%max_fun`
allow explicit solver settings. Diagnostics include run points/objectives,
iteration/evaluation totals, convergence and the chosen termination message.
Optimizer paths and iteration counts need not be bit-identical to SciPy's C
translation. General Matern derivatives retain the prior analytic implementation
rather than sklearn's noisy 1e-10 numerical difference.

The inventory remains 217 core estimator/transformer/splitter types and 129 core
source modules, with 132 native test programs. A new suite brings 110 core
reference suites to 448,167 retained groups, plus the separate 42-group legacy
RNG suite. Twenty-eight new rejection cases bring 20 registries to 3,233 cases.
The suite retains 8,070 groups over 384 fixtures, including 96 optimization
comparisons across nine kernel configurations, scalar/vector noise, vector/
matrix/one-column targets, normalization, priors, weighted scores, bounds,
likelihood clone semantics and non-PD candidates. Posterior state is compared
strictly at the native learned theta; learned objectives and predictions are
also compared with independent SciPy optimizations, including every restart.
Likelihood gradients are checked with independent sklearn central differences.
No fixture is dropped for an optimizer-path difference.

Reproduce with `python validation/compare_gpr_advanced.py --profile checked`,
or use `--profile release` / `--executable` for an existing driver. See
`example/gaussian_process_regression.f90` for multi-target fitting with learned
kernel parameters and heteroscedastic noise. Posterior sampling, sparse data,
metadata routing and general GP classifier kernel optimization remain outside
this increment. No new dependency or public extension algorithm is introduced.
Original contributions remain MIT with the existing sklearn, NumPy and optimizer
notices retained.


## GP classifier likelihood gradients, kernel fitting and warm starts

`gaussian_process_classifier` now evaluates binary Laplace marginal-likelihood
gradients and optionally learns kernel parameters using bounded L-BFGS-B with
seeded restarts. Multiclass one-vs-rest heads are optimized independently and
retain separate fitted `%kernels_(:)` in sorted class order; binary fits have
one kernel. Prediction uses each head's own covariance and diagonal. Original
scalar RBF controls remain supported and fixed. Native optimizer='none' remains
the default; set `%optimizer='fmin_l_bfgs_b'` for free parameters of an explicit
kernel expression. No classifier algorithm outside sklearn is added.

Controls `%n_restarts_optimizer`, `%random_state`, `%max_iter`, `%max_fun`, `%tol`
and `%ftol` follow the GP regressor's native interface, using the existing
L-BFGS-B 3.0 implementation with ten correction vectors, gtol=1e-5,
ftol=2.220446049250313e-9 and default 15,000 iteration/evaluation limits. Each
head receives the same scalar RNG seed, matching sklearn's independently cloned
binary estimators. There is a pinned-source distinction: sklearn 1.6.1 GPC
exponentiates its uniform draw in log bounds before passing it as optimizer
theta. This differs from GPR, which passes the log-uniform draw directly. Native
GPC deliberately preserves that exponentiation and subsequent bound clipping;
it does not silently substitute the GPR convention. Raw initial points are
retained in `%optimization_initial_points_` and compared directly with sklearn.

`%warm_start` reuses the last posterior mode while evaluating candidate kernels.
It defaults false. A new fit resets caches, as sklearn's outer classifier
recreates its binary estimators. Fit performs the source's likelihood evaluation
and separate predictive posterior-mode calculation. Fitted mode-control snapshots
preserve the settings used at fit even if parent controls are edited later.
`%posterior_mode_` retains fitted prediction state; `%mode_cache_` tracks the
separate likelihood-evaluation cache, including updates on cloned evaluations.
`%fit_initial_cache_` records the cache entering the final predictive mode solve.

`value=model%log_marginal_likelihood()` remains callable from an intent(in) model
and returns the cached fit value. With a theta vector, optional allocated output
`gradient` returns the binary derivative, and optional `clone_kernel` defaults
true. Cloned evaluation preserves fitted kernel/prediction factors while updating
the mode cache, as in the source. False updates fitted kernel parameters without
rebuilding prediction factors. Multiclass evaluation accepts either one shared
theta or class-major concatenated head parameters and returns mean likelihood;
multiclass gradients raise a diagnostic, matching sklearn. Requesting a cached
gradient without theta is rejected via `eval_gradient=.true.`.

The likelihood derivative implements GPML Algorithm 5.1, including the third
logistic derivative and posterior-mode correction. Posterior iteration follows
Algorithm 3.1 and retains the pre-update pi/W/L and previous likelihood at the
source stopping point. NumPy-compatible pairwise sums, source multiplication
grouping and a standard C-runtime log1p call reduce numerical differences without
adding a package dependency. General Matern gradients retain the existing analytic
Bessel implementation; independent central differences additionally validate them.

Diagnostics distinguish posterior convergence from optimizer convergence and
retain per-head iteration/evaluation totals, per-run points/objectives, per-run
termination messages and convergence flags, and the selected run's status.
`%optimization_eval_cache_` retains the input cache associated with each returned
run objective, including a solver-restored accepted point after line-search stops.
Warm objectives depend on cache history and truncated Newton convergence, so
validation replays sklearn's mode solve from the same recorded input state for
endpoint and final-prediction transitions. Independent full sklearn fits still
check learned likelihoods and probabilities, every restart result and initial
point. No fixture is removed for a path difference. Explicit likelihood evaluations leave the cached fit likelihood unchanged.

The inventory remains 217 core estimator/transformer/splitter types and 129 core
source modules, with 134 native test programs. A new suite brings 111 core
reference suites to 457,011 retained groups, plus the separate 42-group legacy
RNG suite. Thirteen new rejection cases bring 21 registries to 3,246 cases.
The new suite retains 8,844 groups over 324 fixtures: two/three classes, nine
kernel configurations, three seeds and six cold/warm/optimized/truncated-mode
configurations. It includes 96 independent optimization comparisons, 288 restart
endpoint checks, analytic/central gradients, posterior state, shared/packed theta,
clone/mutation semantics, refits and exact labels. Development learned-probability
differences were below 5e-6 and selected likelihood differences below 8e-7;
conditional posterior and cache transitions agreed to near machine precision.

Run `python validation/compare_gpc_advanced.py --profile checked`; use
`--profile release` or `--executable` for completed binaries. See
`example/gaussian_process_classification.f90` for learned multiclass kernels.
One-vs-one GPC, multiclass likelihood gradients, object/sparse kernels and metadata
routing remain outside this increment. Original native interfaces and diagnostic
storage remain MIT, with sklearn, NumPy and the existing optimizer notices
retained. No external repository or dependency is imported.


## Gaussian process one-vs-one classification

Set `model%multi_class='one_vs_one'` before fitting a
`gaussian_process_classifier`. The default remains `'one_vs_rest'`. For more
than two classes, heads follow lexicographic pairs of sorted classes: (1,2),
(1,3), ..., (c-1,c). Each head trains only on its two classes, preserving input
row order. All existing covariance expressions, optimizer controls, seeded
restarts and warm-start likelihood evaluations apply independently to each pair.
Binary fits retain the same prediction and probability behavior in both modes.

`predict` combines pair predictions with sklearn's bounded confidence correction:
each head votes by the sign of its latent mean, while its positive-class
probability is subtracted from the first class's confidence and added to the
second's. The correction `confidence/(3*(abs(confidence)+1))` breaks vote ties
without overturning a one-vote lead; exact final ties select the first class.
For multiclass one-vs-one fits, `predict_proba` raises a diagnostic, as in sklearn.

`%class_pairs_(2,heads)` contains one-based sorted class indices (zero for OVR
and binary fits). `%n_training_samples_(head)` gives each head's row count;
`%training_indices_(:count,head)` maps those rows to the original training array.
Head-specific pi, square-root weights, posterior modes, alpha and cache columns
use their leading `count` rows. Cholesky factors use the leading count-by-count
block. Trailing rows/blocks are zero padding, including optimizer cache storage.
The global `%x_train_` retains the original training array. OVR and binary fits
continue to use all rows, with their previous state shapes and behavior.

The cached likelihood is the mean over binary heads. Explicit evaluation accepts
one shared theta or a pair-major concatenation of every fitted head's theta.
Clone/mutation and cache semantics match the existing GPC interface. Multiclass
gradients remain unsupported. sklearn 1.6.1's outer packed-theta check mistakenly
uses the number of classes rather than the number of pairs; for four or more
classes it cannot evaluate a full packed OVO kernel. The native interface accepts
the full pair count and is validated against the independent binary estimators.
This is a documented Fortran interface adaptation of the same core algorithm.

Refitting resets all subset maps and caches, including transitions between OVO,
OVR and binary fits. The fitted decomposition is retained if `multi_class` is
edited after fit; call `fit` to change it. See `example/gaussian_process_ovo.f90`.


## Gaussian process prior and posterior sampling

`draws=model%sample_y(x,n_samples=1,random_state=0)` returns a matrix with shape
`(n_query,n_samples)` for a single target. Use `sample_y_multi` for shape
`(n_query,n_targets,n_samples)` with one or more targets. Unfitted models sample
the prior and use the configured `n_targets` (zero means one automatic target).
Fitted models sample the posterior using the fitted kernels, target count and
normalization scales, even if the configured kernel is subsequently changed.
Zero requested draws return a zero-length final axis. Negative draw counts or
seeds, nonfinite predictive moments and outputs exceeding default-integer array
capacity are rejected. The single-target method rejects multiple targets.

Sampling uses the existing scalar-seeded NumPy RandomState-compatible generator,
with seed zero by default independently of the fit-time `random_state`. Each
call owns its RNG state and leaves Fortran's intrinsic RNG and the fitted model
unchanged. The draw order is target-major, then sample-major, then query-major;
all query normals are consumed even for rank-deficient or zero covariance.
Different targets are sampled independently, matching sklearn's multioutput GP.

The covariance factor uses the existing native Jacobi SVD, with matrix scaling
before decomposition to avoid overflow/underflow when covariance entries are
squared. Zero covariance is handled directly; singular covariances do not need
jitter. Nonnegative singular values follow NumPy's default SVD sampling rule.
Native singular-vector signs and bases can differ from NumPy's LAPACK backend,
so individual seeded trajectories are not promised to match sklearn. Native
calls with the same inputs and seed are reproducible. The sampled Gaussian law,
normal-stream structure, cross-target independence and predictive moments are
validated independently of basis orientation; scalar paths also match directly.

sklearn 1.6.1 has a singleton-query prior shape bug: `predict` squeezes the mean,
then `sample_y` fails for both one and multiple targets. The Fortran methods
retain the explicit shapes above. Those source failures are recorded and the
intended scalar draws are compared with NumPy's direct multivariate-normal call.
See `example/gaussian_process_sampling.f90`.


## FactorAnalysis randomized fitting and orthogonal rotation

`factor_analysis` adds `%rotation='none'|'varimax'|'quartimax'` and
`%svd_method='lapack'|'randomized'`. Native defaults remain `'none'` and `'lapack'`
to preserve existing behavior; `'lapack'` selects the native full Jacobi SVD,
without a LAPACK dependency. Set `%iterated_power` (default 3) and `%random_state`
(default 0) for seeded randomized fitting. Power counts zero through two use
unnormalized power steps; higher counts use pivoted-LU normalization, matching
sklearn's automatic rule. Ten oversamples, automatic wide-matrix transposition,
Householder range QR and SVD sign selection reuse the existing native core.
The RNG is seeded once per fit and advances across fitting iterations. Zero
factors produce the same diagonal noise model in either solver mode.

Rotation is applied after fitting, preserving noise variance, fitted covariance,
precision, likelihood history and iteration count up to roundoff. Latent
coordinates and loading interpretation change. Varimax subtracts the normalized
column-energy term; quartimax omits it. The orthogonal polar-factor iteration
uses sklearn's fixed 100-step limit and relative 1e-6 criterion. Native SVD's
missing left null-space columns are completed orthogonally before forming a
polar factor, so rank-deficient or zero loadings retain an orthogonal rotation.

`%rotation_matrix_` has shape `(factors,factors)` with
`components_ = matmul(transpose(rotation_matrix_), unrotated_components)`. `%n_rotation_iter_` and `%rotation_converged_` describe the separate
rotation solve. With no rotation or zero factors they are zero/true and the
matrix is identity (empty for zero factors). All-zero nonempty loadings can
reach the 100-step limit with an unchanged model. Refit resets these diagnostics.
Controls/noise initialization must be finite and valid. The existing component
limit `0 <= n_components <= min(n_samples,n_features)` and `-1` full-feature
selection remain; exactly zero singular values retain the likelihood floor.

SVD signs and rotation axis permutations are not unique. Reference checks align
signed factor permutations and compare covariance, precision and scores directly.
At tol=0 capped fits, last-step improvements within an explicit floating-point
bound can give different convergence flags; those fixtures retain certificates.
One-feature, one-factor varimax has identically zero criterion, and cubic rounding
can make the source helper stop in two steps rather than reach its limit. This
iteration-only difference is recorded while factors and orthogonality remain
strictly checked. See `example/factor_analysis_rotation.f90`.


## Probabilistic PCA and automatic dimension selection

`pca` adds `%dimension_mode='count'|'variance'|'mle'|'zero'` and fitted
`%n_components_`. Default `'count'` keeps the existing integer `n_components`
interface, including its legacy zero-means-all convention. Other modes override
that integer field: `'variance'` uses `%variance_fraction` (default .95, strictly
between zero and one), `'mle'` applies Minka's likelihood-based rank selection,
and `'zero'` selects sklearn's explicit zero-component model. MLE requires
samples >= features. Fraction selection uses a strict cumulative-variance
threshold (right-sided search), so an exactly met threshold retains another
component. Zero total variance selects one component in fraction mode and can
select zero in MLE mode, following sklearn 1.6.1. The existing zero ratio
convention remains: undefined 0/0 variance ratios are stored as zero.

`%mle_log_likelihood_(:)` is allocated only for MLE fits. Entry 1 represents rank
zero and is negative infinity; entry r+1 assesses rank r. The final feature rank
is not assessed, as in sklearn. Candidates whose rank eigenvalue is below 1e-15 return negative infinity.
Exact spectral ties can make Minka's logarithm undefined; fitting raises an
explicit diagnostic, corresponding to sklearn's math-domain failure. Refitting
in another dimension mode clears the diagnostic array. Full native Jacobi SVD
remains the PCA backend for this increment.

New `get_covariance`, `get_precision`, `score_samples(x)` and `score(x)` methods
implement sklearn's probabilistic PCA contracts. The covariance combines the
retained principal directions with isotropic `noise_variance_`. The pinned
sklearn 1.6.1 implementation scales the directions by sqrt(explained_variance)
again when whitening is enabled; the native generative covariance deliberately
preserves that behavior. Precision and likelihood use a Cholesky factor of this
covariance. They require a proper positive-definite covariance, and raise a
clear diagnostic for zero covariance or noise-free reduced-rank models. There
is no singular-Gaussian pseudodensity. Covariance remains available for such
models, as do their transforms and inverses. A zero-dimensional inverse returns
the fitted mean for each input row; transform results have a zero-width axis.

SVD directions are not unique in zero or tied eigenspaces. Reference checks keep
those fixtures, verify orthonormality, eigen equations and membership in the
independent sklearn eigenspaces, then evaluate source operators in the certified
native basis. Exactly zero-variance whitening magnifies floating-point projection
residuals; training projections are compared before whitening in those certified
null directions. Existing `fit_transform` remains fit followed by transform; it
does not reproduce LAPACK U-based null-whitening coordinates. Gaussian moments and selected dimensions remain independently
checked. See `example/probabilistic_pca.f90`.


## PCA solver selection

`pca%svd_solver` accepts `'full'` (the preserved native default), `'randomized'`,
`'covariance_eigh'` and `'auto'`. `%fit_svd_solver_` records the resolved backend.
Full SVD remains the native Jacobi implementation. Covariance eigendecomposition
forms the uncentered Gram matrix, subtracts n times the mean outer product
and divides by n-1 before the symmetric Jacobi solve, clips negative roundoff eigenvalues and derives singular values.
It avoids explicitly centering a data copy. Its full feature spectrum, including
wide-matrix zero eigenvalues, is used for the source-specific residual-noise mean.
As in sklearn, forming covariance squares the conditioning sensitivity.

Randomized fitting uses `%iterated_power=-1` for automatic 4/7 powers or a
nonnegative explicit count, `%n_oversamples=10` (positive),
`%power_iteration_normalizer='auto'|'none'|'LU'|'QR'` and `%random_state=0`.
Automatic normalization is none for up to two powers, LU otherwise. The local
legacy NumPy-compatible RNG is seeded once per fit; it leaves the intrinsic RNG
unchanged. Automatic transposition, QR range extraction and projected SVD reuse
the existing core. PCA requests unflipped factors and resolves signs from the
right vectors, as in sklearn. Missing zero-singular vectors are completed
orthogonally in this PCA caller without changing older consumers' null handling.

`fit_transform` for randomized fitting returns the projected left singular
coordinates (`U*S`, or `U*sqrt(n-1)` when whitening). A later `transform(x)` uses
the fitted right directions and can differ at low power counts, matching sklearn.
Full/covariance backends retain the native fit-then-transform behavior, including
the documented nonunique null-whitening coordinates. Zero-covariance randomized
whitened training coordinates retain an orthogonal left basis even though later
transforms are zero. Singular directions do not have unique coordinates.

Automatic routing follows sklearn 1.6.1: covariance_eigh for at most 1,000
features and n_samples >= 10*n_features; otherwise full for a maximum shape
at most 500 or MLE selection; otherwise randomized for a positive integer count
below .8*min(shape); full for the remaining cases. The first covariance condition
also takes precedence for MLE and variance-fraction modes. Randomized fitting
requires count mode; fraction, MLE and explicit zero modes use full/covariance
backends or automatic routing. Legacy count zero still means all components.
Refits reset the fitted solver and all existing dimension diagnostics.

The internal randomized SVD helper now accepts optional oversampling (including
zero), normalization and sign controls. Its existing 4/7-power, ten-oversample,
LU-normalized, sign-flipped defaults are preserved. Requested ranks larger than
the matrix's smaller dimension are truncated to that dimension, including the
new unnormalized path. See `example/pca_solver_selection.f90`. ARPACK and CSR input routes are documented in the dense/CSR PCA section below;
alternate numerical dtypes remain outside this implementation.


## Dense and CSR randomized TruncatedSVD

`truncated_svd` adds `%algorithm='randomized'`, `%n_iter=5`,
`%n_oversamples=10`, `%power_iteration_normalizer='auto'|'none'|'LU'|'QR'` and
`%random_state=0`. The native default `%algorithm='full'` preserves the existing
exact dense SVD backend; this tag is a Fortran compatibility choice, not a
sklearn TruncatedSVD constructor value. Randomized fitting is the sklearn
counterpart. It requires at least two features and a positive requested rank
not exceeding feature count. Requests above sample count are clipped to the
returned smaller matrix dimension, as in sklearn. Native fitted
`%n_components_` and `%n_features_in_` expose the actual shape.

`fit`, `fit_transform` and `transform` accept dense real64 matrices or the
existing `csr_matrix` type. CSR fitting accepts randomized or ARPACK algorithms;
query CSR matrices can be transformed by any fitted backend. This section
describes randomized fitting; the ARPACK section below specifies its different
training-coordinate and variance conventions. Reduced
coordinates, stored components and inverse transforms are dense. The input
matrix is never centered. `fit_transform` returns the actual `X @ components.T`
projection, unlike randomized PCA's projected-left coordinates. Explained
variance is computed from those returned coordinates, not singular-value energy.
Zero total feature variance retains the native zero ratio convention.

The randomized core uses CSR forward/transpose products and dense reduced
workspaces without allocating a dense copy of the input. Wide transposition,
LU/QR/no normalization, seeded draws and sign selection share the existing
dense core. Each estimator call owns its RNG and leaves sparse input storage
unchanged. Zero-singular vectors are completed orthogonally for this estimator.
CSR variance includes implicit zeros and uses two centered passes, aggregating
unsorted duplicate values within each row before computing squared deviations.
Stored zeros and duplicates remain unchanged in the caller's object.

sklearn 1.6.1 TruncatedSVD has a parameter-validation typo: it lists 'OR' where
its documented QR normalizer should be accepted. Native QR works. Reference
fixtures record those source errors and execute the actual sklearn QR algorithm
with parameter validation disabled for those otherwise valid configurations.
Duplicate input references use a canonicalized copy of the same scipy CSR matrix
for numerical matrix semantics. Native inputs need not be sorted or canonical.
SVD null bases are nonunique and are verified against source null spaces;
nonzero coordinates remain compared directly. See
`example/sparse_latent_semantics.f90`. CSC input storage and sparse inverse
outputs remain outside this increment. ARPACK support is described below.


## KernelPCA learned inverse

`kernel_pca` adds `%fit_inverse_transform=.false.` and `%alpha=1`.
Enable inverse fitting before `fit` or `fit_transform` to learn a kernel-ridge
pre-image of the original dense features from their latent coordinates.
`%x_transformed_fit_` stores those training coordinates and `%dual_coef_`
stores the sample-by-feature solution of `(K_latent + alpha I) dual = X`.
The latent kernel is uncentered and uses the same kernel, degree, coef0 and
fitted gamma as the forward model. In particular, automatic gamma remains
`1 / original_feature_count`, rather than being recomputed for latent width.

`inverse_transform(z)` returns a dense sample-by-original-feature matrix for
new latent rows. It is a learned approximation. For the linear kernel it does
not restore the original feature mean, matching sklearn; use ordinary PCA
when mean-restoring linear reconstruction is required. Supported kernels are
linear, RBF, polynomial, cosine and sigmoid. Nonnegative finite alpha is
accepted, including zero when the resulting kernel system is positive definite.
An indefinite or singular system is rejected by Cholesky, as in the source's
positive-definite solve. Inverse fitting with a precomputed kernel is rejected.

Inverse queries must be finite, nonempty and have the fitted latent width.
A refit with inverse fitting disabled clears both inverse-model arrays, so
reenabling the option requires a new fit. Explicit zero-eigenvalue components
remain usable; removing all components leaves no valid inverse feature space.
See `example/kernel_preimage.f90`. This increment retains the existing dense
Jacobi eigensolver and adds no new dependency or public estimator type.


## SVD linear discriminant analysis

`linear_discriminant_analysis` adds `%solver='svd'`, `%tol=1.e-4_dp`,
`%n_components=0` and `%store_covariance=.false.`. The native default solver
remains `'lsqr'` for compatibility; select `'svd'` for sklearn's default solver
algorithm. Native zero components denotes automatic `min(features, classes-1)`
selection (sklearn `None`). Positive requests cannot exceed that limit.
SVD fitting uses empirical class priors by default, within-class standardization and two
thin SVDs, with absolute within-rank and relative between-rank thresholds.
It supports wide and rank-deficient data and individual singleton classes,
provided there are at least two classes, more samples than classes and at least
one retained within-class direction. Native zero shrinkage denotes unregularized
fitting; nonzero shrinkage is rejected with SVD.

`fit_transform(x,y)` and `transform(x)` return centered discriminant coordinates.
`%scalings_` stores all retained discriminant axes, `%xbar_` the prior-weighted
center and `%explained_variance_ratio_` the between-class singular energy ratios.
`%within_rank_`, `%between_rank_` and `%n_components_` expose actual fitted ranks
and transform width. Component selection caps transform width; classification
still uses all retained discriminant axes, matching sklearn. Axis signs are
nonunique; reference comparisons align signs while checking predictions directly.

By default SVD never allocates a feature-by-feature covariance or precision
matrix. `%store_covariance=.true.` stores the population pooled covariance in
each inherited `%covariance_(:,:,class)` slice. SVD does not fit the inherited
QDA precision/logdet diagnostics. Switching back to LSQR clears SVD-specific
arrays and restores existing covariance-based fitting. Binary `%coef_`,
`%intercept_` and decision scores retain two native class rows; subtract the
first class from the second to obtain sklearn's single binary margin.

Coincident class means yield zero transform columns and NaN explained variance
ratios, matching source. An empty within-class rank receives an explicit native
diagnostic; sklearn 1.6.1 instead fails indexing an empty singular-value array.
LSQR transform is unsupported as in sklearn. Queries must be finite, nonempty
and match training feature count. See `example/discriminant_projection.f90`.
Sparse inputs remain outside this interface; the eigen solver and custom priors
are documented below.


## Eigen linear discriminant analysis

`linear_discriminant_analysis%solver='eigen'` enables sklearn's generalized
within/between covariance eigenproblem, including scalar `%shrinkage` in [0,1].
The native default remains `'lsqr'`. Eigen fitting uses population within-class
covariance and total covariance with the same scalar shrinkage, then solves
`(total - within) v = lambda within v` through Cholesky whitening and the native
symmetric eigensolver. The within covariance must be positive definite; positive
shrinkage can regularize rank-deficient data when its average variance is
positive. Two or more classes and more samples than classes remain the native contract.
Empirical priors are the default; custom priors are documented below. Singleton
classes are supported.

`%scalings_` stores a full feature-by-feature basis normalized in the within
covariance metric, sorted by decreasing eigenvalue. Native `%eigenvalues_`
exposes those generalized eigenvalues. `%explained_variance_ratio_` follows
sklearn's sorted normalization over all eigenvalues. `%n_components=0` means
automatic `min(features,classes-1)`; positive requests obey that bound.
`%n_components_` is the resulting transform width. Classification uses the
full basis, independently of that cap. The SVD-specific `%within_rank_` and
`%between_rank_` diagnostics do not describe eigen fitting. `%tol` is validated
but does not truncate the eigen basis, as in sklearn.

`transform` and `fit_transform` return `X @ scalings_(:, :n_components_)` without
centering, matching the eigen solver's source convention. This differs from
SVD's centered projection. Eigen fitting always retains within covariance
regardless of `%store_covariance`, as does source; inherited covariance slices
repeat it, precision slices store its inverse and logdet entries its log
determinant. Refitting with another solver clears `%eigenvalues_`.

Repeated eigenvalues allow rotations of their eigenspaces, including the choice
of axes at a component cutoff. Reference certificates check those subspaces,
covariance normalization and the generalized eigen-equation. Coincident class
means with zero between energy preserve source's NaN variance ratios; eigen
transform width is retained even in that case. See
`example/shrunk_discriminant_projection.f90`. Custom covariance-estimator objects remain outside this interface. Automatic
shrinkage and custom priors are documented below.


## Automatic LDA covariance shrinkage

Set `%shrinkage_mode='auto'` for sklearn `shrinkage='auto'` with the LSQR or
eigen solver. The native default `'fixed'` preserves existing scalar shrinkage.
Automatic mode overrides the scalar `%shrinkage` value, which remains validated
as a finite number in [0,1]. SVD rejects automatic shrinkage.

Each class is standardized independently using corrected two-pass variance and
sklearn's mean-dependent constant-feature bound. The existing native Ledoit-Wolf
estimator fits standardized data, then its covariance is rescaled to feature
units and combined with empirical class priors. Eigen fitting separately applies
this procedure to the whole training set for its total covariance. Applying a
single Ledoit-Wolf estimate to the pooled within covariance is not equivalent.
`%class_shrinkage_` records ordered class coefficients; `%total_shrinkage_`
records the eigen total coefficient, or -1 when it is not fitted. Fixed and SVD
refits clear these diagnostics. No external runtime dependency is added.

Automatic LSQR uses a numerical pseudoinverse and accepts rank-deficient or zero
within covariance, matching source least squares. Its inherited logdet is
negative infinity when the solve drops a direction. The existing fixed LSQR
singular-covariance contract remains unchanged. Eigen still requires a positive
definite within covariance. Automatic within/total estimates can produce an
indefinite between matrix; negative generalized eigenvalues are retained.

Automatic-mode decision columns use the first positive-prior class as a zero reference and
evaluate equivalent centered affine margins. This avoids subtracting huge common
terms when a nearly constant feature has a large mean relative to its variance.
Stored class-row coefficients and intercepts remain available. Ordinary reference
fixtures compare source margins and probabilities directly. Ill-scaled fixtures
retain 80-digit classifier certificates and scale-aware eigenvalue/basis checks
when source double precision loses the small quantities. Uncentered eigen query
coordinates still use the fitted axes; unresolved source eigenspaces are checked
in the covariance metric. For isotropic standardized covariance, the shrinkage
coefficient is numerically indeterminate while the fitted covariance is unchanged.
See `example/automatic_discriminant_shrinkage.f90`. Custom covariance-estimator objects remain outside this native interface;
custom priors are documented below.


## Custom class priors for LDA and QDA

Allocate `%priors(:)` in sorted `%classes_` order before fitting either
`linear_discriminant_analysis` or `quadratic_discriminant_analysis`. Leaving it
unallocated preserves empirical class frequencies. LDA input weights must be
finite, nonnegative, match the class count and contain a positive entry. QDA
preserves its supplied vector without those fit-time checks, as detailed below.
The input vector is preserved; `%priors_` stores fitted values.

LDA renormalizes when `abs(sum(priors)-1)>1.e-5`, matching sklearn, and sets
`%priors_normalized_`. No warning is printed; the fitted flag records the event.
Vectors already within that tolerance remain unchanged. LDA rejects a sum
outside the finite working range before arithmetic overflow. QDA retains supplied
weights without normalization, including finite weights whose sum would overflow;
posterior normalization happens during prediction, as in sklearn. Deallocate
`%priors` and refit to restore empirical behavior.

LDA priors weight each class covariance, SVD's center and between-class geometry,
and all class intercepts. Explicit-prior LSQR uses numerical least squares for
singular covariance; the default empirical/fixed LSQR contract is unchanged.
SVD stored covariance also follows supplied class weights. For LDA, zero-prior
classes remain in class metadata with zero posterior and never win prediction.
Their log priors use explicit negative infinity without floating-point traps.
Automatic scores use the first positive-prior class as their zero reference;
`%reference_class_` gives that one-based index, or zero for other score conventions.
A unit-sum one-positive-prior SVD fit has zero transform width and undefined (NaN)
variance ratios, matching source.

QDA fitting for a class with fewer samples than features now retains
`min(class_samples,features)` thin-SVD directions, as sklearn does. Positive
`%reg_param` regularizes those retained singular values; covariance, precision
and logdet describe that subspace. Zero-singular directions are completed
orthogonally. They are nonunique and can affect wide-QDA query posteriors; source
comparisons certify the training span, projector and source spectrum and evaluate
the source classifier with the same valid retained null direction. The direct
SVD QDA path below additionally accepts zero regularization, and its reference
grid keeps unconditioned Source predictions. See `example/prior_weighted_discriminants.f90`.
Custom covariance-estimator objects and sparse inputs remain outside this API.


## Weighted discrete Naive Bayes streaming

`multinomial_nb`, `bernoulli_nb` and `complement_nb` now accept optional
`sample_weight(:)` in `fit`, and expose
`partial_fit(x,y,classes,sample_weight)`. The first partial call requires the
complete class set; later calls may omit it or repeat the same set in any order.
Classes are stored sorted. Unknown labels, changed class sets and changed feature
width are rejected. `fit` resets all accumulated state and infers classes from y.
Derived-type assignment copies streaming state independently.

`%feature_count_` stores raw weighted class-by-feature event counts,
`%class_count_` weighted class masses and `%n_features_in_` the fitted width.
Bernoulli counts use the strict `%binarize_threshold` comparison; original input
must be finite and the threshold finite/nonnegative, matching source validation.
Complement adds `%feature_all_`, the feature totals across classes. Probabilities
and priors are recomputed from accumulated counts after each update, without
reapplying smoothing to old counts. Inputs remain dense real64. Nonnegative
scalar smoothing and feature-wise Multinomial/Complement smoothing are described
in the nonnegative NB smoothing section below; thresholded Bernoulli is retained.

An allocated `%class_prior(:)` supplies ordered nonnegative finite prior weights;
it overrides `%fit_prior` and is used without renormalizing, matching sklearn.
Otherwise empirical priors use weighted class counts, or `%fit_prior=.false.`
selects uniform priors. Complement ignores class priors in multiclass joint
scores, as in source, but retains the fitted log-prior diagnostics.

Finite signed sample weights may all be zero. Empirical zero-total-mass
priors remain NaN; unobserved classes with positive total mass have negative
infinite empirical log priors. A normalized one-feature Complement model has
undefined feature weights/probabilities (NaN), matching source. These values
are created explicitly without floating-point traps; NaN argmax behavior follows
source. Bernoulli likelihoods that round to unit feature probability retain source NaNs
without evaluating log(0) or opposing infinities. Source-score ties within
roundoff use label certificates in validation.
See `example/streaming_document_nb.f90`. Direct CSR support is described below.
Raw Bernoulli mode and signed/weighted-score additions are described below.
Count/smoothing intermediates must fit real64 range.


## Prior-aware NearestCentroid

`nearest_centroid` accepts `%prior_mode='uniform'` (default) or `'empirical'`.
An allocated `%priors(:)` overrides the mode and supplies finite nonnegative
weights in sorted `%classes_` order. `%class_prior_` stores fitted priors:
weights are normalized unless their sum is close to one using the source
1e-8 absolute / 1e-5 relative tolerance. All-zero custom weights retain source
NaNs after normalization. Input prior weights are preserved. `%n_features_in_`
records the fitted width; fitting again resets fitted statistics.

With approximately uniform fitted priors, `predict` uses raw Euclidean/Manhattan
distance to the means/medians. Otherwise it maximizes minus squared distance
after dividing nonzero within-class feature scales, plus twice log class prior.
Zero scales leave that feature unscaled. Zero priors have negative-infinite
scores. This source routing means uniform-prior predictions can differ from
the largest probability, since probabilities always use standardized scores.

For Euclidean models, `decision_function(x)` returns (n_samples,1) binary score
differences or (n_samples,n_classes) multiclass scores. `predict_log_proba` and
`predict_proba` return class-ordered matrices from the source score softmax.
These methods diagnose unsupported Manhattan use, matching source availability;
Manhattan `predict` still supports all prior modes. `score` remains unweighted
accuracy. See `example/prior_weighted_centroids.f90`.

Pooled scales and deviations use unshrunk centroids, including source NaN/Inf
statistics for zero variance and singleton classes. Singleton uniform predictions
remain available when centroids are finite, but standardized methods reject
undefined scales as in source. Shrinkage can turn zero times infinite deviations
into NaN centroids; subsequent prediction then rejects them. All-global-constant
features are rejected. Sparse arrays and Python warning objects are not part of
this interface. Data, prior sums and standardized-distance intermediates must
fit the native real64 working range, checked before arithmetic. Fit values
are bounded by sqrt(huge(real64))/(16*sqrt(n_samples*n_features)); query and
standardized values use sqrt(huge(real64))/(16*n_features). Each supplied prior
must be at most huge(real64)/n_classes before summing.


## Nonnegative discrete NB smoothing

`multinomial_nb`, `bernoulli_nb` and `complement_nb` now accept finite scalar
`alpha>=0`. Their `%force_alpha` defaults to true, retaining zero/tiny values;
false floors effective smoothing to 1e-10 without changing input controls.
All three additionally accept allocated `%alpha_per_feature(:)`,
which overrides scalar alpha and must have n_features finite nonnegative
entries. Flooring applies per feature. Bernoulli follows installed sklearn
1.6.1's class/feature broadcasting artifacts: the denominator adds twice the
alpha vector to class counts before reshaping. With n_classes=n_features,
class c uses alpha(c) in its denominator; a single feature broadcasts to all
classes. A single class with multiple features expands feature_log_prob_ to
(n_features,n_features) and probability outputs to n_features columns. Other
unequal class/feature counts reject vector smoothing. Predictions diagnose an
expanded column that has no class label, matching the source IndexError.
Dense and CSR inputs and partial_fit preserve these source behaviors.

Zero priors are accepted even when every fixed prior is zero, matching source;
fixed priors remain unnormalized. `partial_fit` recomputes smoothed probabilities
from raw accumulated counts with the current alpha controls. Changing smoothing
then making a zero-weight update therefore recomputes probabilities without
changing counts. `fit` resets fitted state, preserving input controls.

Dense likelihood arithmetic preserves source NaN/Inf behavior. In particular,
zero times an infinite feature weight is NaN; query rows and classes are handled
individually. Complement normalization retains Inf/Inf and 0/0 NaNs. Positive-
infinite joint scores normalize to NaN at infinite entries and negative infinity
elsewhere, matching source logsumexp behavior. Undefined empirical priors,
zero-total smoothed rows and unit Bernoulli probabilities remain explicit NaNs,
without invalid/zero floating-point traps. Source first-NaN argmax is retained.
Complement counts now follow source addition-before-subtraction order, including
positive smoothing lost at large totals. Python warning objects are not emitted.

See `example/feature_smoothed_nb.f90`. Direct CSR support is described below.
Raw Bernoulli mode and
signed weights/weighted score are supported by subsequent additions. Count/smoothing/query intermediates must fit the
native real64 working range; existing explicit count range checks are retained.


## CSR discrete Naive Bayes

`multinomial_nb`, `bernoulli_nb` and `complement_nb` overload `fit`, `partial_fit`,
`joint_log_likelihood`, `predict_log_proba`, `predict_proba`, `predict` and `score`
for `type(csr_matrix)`, alongside their existing dense interfaces. Import CSR
storage from `sklearn_sparse` or the `sklearn` facade. Its pointer and column
arrays are 1-based. Optional sample weights, first-call class declarations,
fixed/uniform/empirical priors, smoothing controls and fitted diagnostics use
the same contracts as dense input. Dense and CSR updates can be interleaved in
one fitted model. A new `fit` resets state regardless of representation.

Training traverses stored entries and keeps dense (n_classes,n_features) fitted
statistics. Sparse prediction uses CSR multiplication and returns dense
(n_samples,n_classes) scores/probabilities. Sample matrices are never converted
to dense in the estimator. Inputs are validated and preserved. Empty rows and
zero-stored-entry matrices with positive dimensions are supported. CSR indices
may be unsorted and duplicate columns are retained. Matrix structure and finite
data are checked; Multinomial/Complement stored values must be nonnegative.

Sparse source likelihoods differ from dense likelihoods when weights include
NaN/Inf: omitted entries contribute nothing, while stored zeros participate in
IEEE multiplication. Bernoulli thresholds stored entries independently and
eliminates resulting zeros before counting or prediction; duplicate entries are
not first summed. Signed finite Bernoulli entries below the nonnegative threshold
are therefore removed. These rules match installed sklearn 1.6.1, including
representation-dependent zero-smoothing predictions. The shared source
normalization and first-NaN argmax rules remain unchanged.

Use `example/sparse_document_nb.f90` for a 10,000-feature weighted document fit.
Gaussian/Categorical NB, pipeline/meta-estimator sparse inputs and CSC/COO storage
remain outside this interface. Raw Bernoulli mode,
signed sample weights and weighted score are supported by subsequent additions. Fitted
statistics still require O(n_classes*n_features) storage, even for sparse data.

## Coordinate-descent NMF

`nmf` now accepts `solver='cd'` for dense nonnegative real64 matrices and the
Frobenius loss. For example:

```fortran
type(nmf) :: model
real(dp), allocatable :: weights(:,:),query_weights(:,:)
model%solver='cd'
model%init='nndsvda'
model%n_components=3
model%alpha_w=.02_dp
model%alpha_h=-1._dp ! same as alpha_w
model%l1_ratio=.5_dp
model%shuffle=.true.
model%random_state=42
weights=model%fit_transform(x)
query_weights=model%transform(x_query)
```

The CD initializer is `auto`, `random`, `nndsvd`, `nndsvda`, `nndsvdar` or
`custom`. `auto` chooses NNDSVDa when the requested count is no larger than the
smaller matrix dimension, otherwise random. NNDSVD variants require that rank
bound. Custom initialization uses `fit(x,w0,h0)` or
`fit_transform(x,w0,h0)` with nonnegative, finite, nonzero matrices of shapes
`(n_samples,k)` and `(k,n_features)`; the supplied arrays are preserved.
`n_components=0` selects `n_features`, or infers `k` from custom H.
NNDSVD retains the shared initializer's explicit zero-norm/null-direction
handling for degenerate matrices.

`alpha_w>=0`, `alpha_h>=0` (or `-1` for same), and `l1_ratio` in `[0,1]`
control L1/L2 penalties. W penalties are scaled by `n_features`; H penalties
by `n_samples`. `shuffle` permutes coordinates on each W/H sweep using a local
scalar-seeded NumPy-compatible legacy RandomState. Initialization and solving
start separate streams from the same seed, following sklearn's integer-seed
contract. `tol=0` is accepted by CD.

Fitted state includes `components_`, `reconstruction_err_`, `n_iter_`,
`n_components_`, `n_features_in_` and `converged_`. The native diagnostics
`cd_initial_violation_` and `cd_violation_` record the first and last sweep's
sum of absolute projected gradients. CD stops when the initial violation is
zero or the last/initial ratio is at most `tol`. An exhausted `max_iter` may
leave `converged_` false. `transform` starts W at zero, holds fitted H fixed,
and preserves fitted state. All-zero H is rejected by transform, as in sklearn.
`inverse_transform` multiplies codes by fitted H.
At the floating-point stationarity limit, reduction rounding can change the
exact-zero stopping decision and iteration count relative to sklearn; reference
validation retains those cases and certifies both projected gradients.

Native defaults remain `solver='mu'`, `n_components=2`, `max_iter=1000` and
`tol=1e-6`; these differ from sklearn 1.6.1 defaults. Both solvers now support
the initialization and regularization controls above. CD requires `beta_loss=2`.
There is no sparse CD input, verbose
output or Python warning protocol. CD data, factors and regularization are bounded conservatively
within the real64 working range; unsupported extremes receive diagnostics.
See `example/coordinate_descent_nmf.f90` for an exact rank-one custom fit.

## Beta-divergence NMF multiplicative updates

`nmf%solver='mu'` implements the dense sklearn 1.6.1 multiplicative-update/MM
algorithm. Set numeric `beta_loss=2` for Frobenius, `1` for generalized KL, `0`
for Itakura-Saito, or another finite real beta for the general divergence.
Beta at most zero requires strictly positive training and query X. The MM
exponent is `1/(2-beta)` for beta below one, `1/(beta-1)` above two and one
otherwise. Prediction denominators follow source float32-epsilon flooring;
small factors follow the source float64-epsilon stability cutoffs.

MU shares `auto`, `random`, custom and NNDSVD initialization, automatic component
counts and dimension-scaled L1/L2 regularization with CD. `shuffle` is accepted
and ignored by MU, following sklearn. Integer seeds use the shared local legacy
NumPy-compatible RNG. This replaces the earlier basic MU path's runtime-RNG
initialization, update arithmetic and per-iteration stopping rule; the default
parameter values remain unchanged.

MU tests convergence every ten iterations, using the strict condition
`(previous_error-error)/initial_error < tol`. The errors are square roots of
twice the unpenalized beta divergence. `tol=0` disables this test. A zero-over-zero
ratio does not converge, matching source IEEE semantics without a trapped
division. Fitted native diagnostics `mu_initial_error_`, `mu_error_` and
`mu_previous_error_` retain the initial, final and previous checkpoint errors.
The checkpoint variable can equal the final error when the iteration limit is
exhausted immediately after a checkpoint.
`reconstruction_err_` is `mu_error_`, including for non-Frobenius losses. MU
clears the CD diagnostics; CD clears the MU diagnostics.

MU `transform` initializes every W entry to `sqrt(mean(X)/n_components_)`, holds
H fixed and preserves fitted state. For KL with L1 regularization, sklearn 1.6.1
adds the penalty in place to its cached H sum on successive transform sweeps;
the native path follows that cumulative-denominator behavior. Each transform
starts a fresh cache. All-zero fitted H is rejected as in sklearn.

Inputs remain dense real64; sparse MU, named-string loss selectors, Python
warnings are outside this interface.
Powers, products, reductions and ratios are checked against the native real64
working range before evaluation. Extreme finite parameters or factors may
therefore receive a diagnostic where Python produces nonfinite values.
See `example/beta_divergence_nmf.f90` for a regularized KL fit and transform.

## Positive linear-model coefficients

Set `positive=.true.` on `linear_regression`, `ridge`, `elastic_net`, `lasso`,
`elastic_net_cv` or `lasso_cv` to constrain coefficients to be nonnegative:

```fortran
type(linear_regression) :: model
type(ridge) :: regularized
model%positive=.true.
call model%fit(x,y)
regularized%positive=.true.
regularized%alpha=1._dp
call regularized%fit(x,y)
```

X and y may contain either sign; the intercept remains unrestricted. The
default is false. Direct fits remain vector-target fits. Supported pipeline,
transformed-target, bagging, independent multioutput and chain adapters retain
the flag when cloning. Existing weighted OLS/Ridge composition paths apply
weighted centering and square-root weight rescaling before fitting constraints.
Other native weight-support limits remain as documented for each wrapper.

Positive OLS uses a dense Lawson-Hanson active set with Householder QR and
Givens column removal. Positive Ridge solves the same constrained quadratic
objective using NNLS on `[X_centered; sqrt(alpha)*I]` and `[y_centered; 0]`.
Ridge therefore requires O(n_features**2) augmentation storage. Positive OLS
does not allocate that augmentation or the unconstrained SVD's square V matrix.
`rank_` is zero for positive OLS/Ridge as an unavailable-diagnostic sentinel;
sklearn does not expose rank on this path. Source-compatible coefficient
constraints, intercepts and predictions are the numerical contract.

Positive ElasticNet/Lasso projects each coordinate update to zero rather than
allowing a negative soft-thresholded coefficient. Their CV wrappers use the
positive option throughout every candidate/fold and final refit. Existing native
coordinate-change convergence diagnostics are retained; they do not duplicate
Python's dual-gap iteration counts.

There are two documented numerical differences from the installed reference.
The native NNLS implementation zeros the entire accepted column's QR tail,
including its final row. SciPy 1.15.3 leaves that last row stale, which can make
some wide fits violate KKT optimality after column removal. The corrected native
solution is checked against independent BVLS and optimality certificates.
Ridge's exact constrained solve can differ from sklearn's finite L-BFGS stopping;
these differences receive strong-convexity certificates. Nonunique NNLS
solutions can choose different coefficient representatives and consequently
different predictions outside the training row space; validation records those
cases explicitly rather than asserting coefficient identity.

The flag is inherited through native coefficient-storage types. Fits on native
BayesianRidge, ARD, OMP, Huber, RANSAC, TheilSen, passive-aggressive, Tweedie,
Poisson/Gamma and RidgeCV reject true because those sklearn estimators do not
provide this option. Sparse positive fits, a public NNLS optimizer API and
additional direct-fit sample-weight signatures are outside this addition.
Extreme designs, coefficients or predictions outside the native real64 working
range receive diagnostics. See `example/positive_linear_models.f90`.

## Free nonnegative matrix factorization

`sklearn_decomposition` and the `sklearn` facade export:

```fortran
call non_negative_factorization(x, w, h, n_iter, n_components=0, &
  init='auto', solver='cd', update_h=.true.)
```

`w` and `h` are allocatable real64 output matrices; `n_iter` is an integer
output. Optional controls are `n_components`, `w0`, `h0`, `init`, `update_h`,
`solver`, numeric `beta_loss`, `tol`, `max_iter`, `alpha_w`, `alpha_h`,
`l1_ratio`, integer `random_state` and `shuffle`. Inputs are preserved and the
returned factors own their storage. This differs from Python's possible
in-place modification of custom initializers.

The function defaults follow sklearn 1.6.1: CD, automatic component count,
200 iterations and tolerance `1e-4`. The native seed defaults to zero;
Python's `random_state=None` uses process RNG state. Automatic rank is encoded
by zero: custom initialization and fixed-H solves infer it from `h0`;
other fits use the number of features. `init='auto'` represents Python `None`,
and `alpha_h=-1` represents `'same'`. Existing `nmf` type defaults are unchanged.

With `update_h=.true.`, both factors are fitted using the existing CD or MU
solver. `init='custom'` requires both `w0` and `h0`. Other initialization modes
ignore supplied factors. With `update_h=.false.`, `h0` is required and returned
unchanged. Supplied `w0` and initialization mode do not initialize the solve:
CD starts W at zero; MU starts it at `sqrt(mean(X)/rank)`. Named initialization
and solver controls are still validated, as in sklearn. The fixed-H iteration
count is returned. The existing regularization, numerical-range restrictions,
MU beta-loss behavior and sklearn 1.6.1 cumulative KL/L1 denominator behavior
apply to this function too.

Only dense real64 inputs are supported. Python warnings, verbosity, named
string loss selectors and sparse inputs are outside this interface. See
`example/fixed_component_factorization.f90`.

## HashingVectorizer text features

`hashing_vectorizer` is exported by `sklearn_feature_extraction_text` and the
`sklearn` facade. `transform` and `fit_transform` return real64 `csr_matrix`
objects with the project's 1-based pointers and column indices. The default
`n_features=1048576` is sparse; `transform_dense` and `fit_transform_dense`
explicitly allocate a dense result. No vocabulary, IDF or learned state is stored.
`transform` works before fitting. `fit` and `partial_fit` validate the native
configuration and leave it unchanged; fitting does not analyze the documents.

```fortran
type(hashing_vectorizer) :: vectorizer
type(csr_matrix) :: features
vectorizer%n_features=1024
vectorizer%ngram_max=2
features=vectorizer%transform([character(24)::'a red apple','a blue ocean'])
```

Controls follow sklearn 1.6.1: `analyzer='word'`, `'char'` or `'char_wb'`,
`ngram_min`/`ngram_max` (both default one), `lowercase=.true.`,
`alternate_sign=.true.`, `binary=.false.` and `norm='l2'` (`'l1'` and `'none'`
are also supported). The word analyzer uses Unicode 15.1 alphanumeric characters and underscore.
`token_min_length=2` represents the default regex; positive N represents
`(?u)\b\w{N,}\b` within the pinned Unicode 15.1 domain. Tokens and n-grams use dynamic
storage without a fixed token-length limit; learned vectorizers now also use dynamic tokens.

Set `english_stop_words=.true.` for sklearn's pinned 318-word English list,
or assign a character array to `stop_words` for a custom list. These choices
are mutually exclusive. Custom entries use their original case, with trailing
Fortran padding ignored. Word stop filtering precedes n-gram construction.
Character analyzers ignore word stop filtering and the word minimum length.
Character analysis collapses whitespace runs of at least two characters to one
space, preserving a single whitespace character. `char_wb` pads each whitespace
word on both sides and emits a short padded word once when it is shorter than
the requested n-gram length, matching sklearn.

`analyze(document)` returns the exact ordered `feature_string` token sequence,
corresponding to the result of applying sklearn's built analyzer. Character
array document arguments discard trailing padding spaces. To preserve every
byte, including trailing spaces, pass an array of `feature_string` records
(imported from `sklearn_feature_extraction` or the facade) with allocated `%text`.
A scalar `analyze` argument uses its entire supplied length. Empty documents and
all-filtered rows are valid; an empty document sequence is rejected by transform.

Hashing reuses the existing MurmurHash3/FeatureHasher implementation, including
signed collisions, sorted CSR indices and explicit stored cancellation zeros.
Binary mode fills every stored entry with one AFTER aggregation, including a
stored zero, before row normalization. Zero rows remain zero. Nonnegative models
such as MultinomialNB require `alternate_sign=.false.`; the example demonstrates
feeding the resulting CSR features directly to that classifier.

Text analysis accepts strict UTF-8 and uses pinned Unicode 15.1 properties.
Malformed UTF-8 receives a diagnostic. Unicode/ascii accent stripping is
supported as documented below. Custom regexes/callables, filename/file inputs,
encoding/error policies, float32 output,
Python warnings and general text-transformer pipeline dispatch are outside this
interface. See `example/hashed_text_documents.f90`.

## Normalizer, Binarizer and sparse preprocessing functions

`sklearn_preprocessing` and the `sklearn` facade export the `normalizer` and
`binarizer` types, together with dense/CSR overloads of `normalize` and `binarize`.
The types support `fit`, `transform`, `fit_transform` and
`get_feature_names_out`. Numeric transforms work before fitting; fitting records
`n_features_in_` and optional `feature_names_in_`, without learning numeric
statistics. The native unfitted width sentinel is zero. After fitting, query
widths must match. Feature-name output requires fitting, even when names are
explicitly supplied; it preserves fitted names or generates `x0`, `x1`, ... .
An unnamed refit clears old names. Optional fit names are `feature_string`
records; numeric matrix queries carry no external column-name object.

```fortran
type(normalizer) :: unit
type(binarizer) :: binary
real(dp), allocatable :: z(:,:), scales(:)
unit%norm='l2'
z=unit%fit_transform(x)
binary%threshold=.5_dp
z=binary%transform(z)
z=normalize(x, norm='l1', axis=0, norms=scales)
```

Normalizer's `norm` accepts `'l1'`, `'l2'` (default) or `'max'`; its estimator
methods normalize rows. Binarizer's finite `threshold` defaults to zero, with
strict `value > threshold` comparison. The free `normalize` function additionally
accepts `axis=1` for rows (default) or `axis=0` for columns and an optional
allocatable `norms` output representing sklearn's `return_norm=True`. Dense
returned norms include sklearn's near-zero guard: a computed norm below
`10*epsilon(real64)` becomes one, and its vector remains unchanged. This corrects
the old free function's exact-zero-only guard. Nonzero sparse norms do not use
that dense guard. Sparse L1/L2 returned norms are rejected, as in sklearn 1.6.1;
sparse max normalization returns raw norms, including zero for an empty vector.

Both dense and CSR input values must be finite and have nonempty dimensions.
CSR row L1/L2 normalization uses stored entries, preserving their indices,
duplicates and explicit zeros. Max normalization coalesces duplicate columns
before measuring the norm and retains explicit cancellation zeros. Column
normalization returns CSR in the ordering obtained by converting sklearn's CSC
result back to CSR. Sparse binarization requires a nonnegative threshold,
processes each stored entry, removes resulting zeros, and retains qualifying
duplicate entries and their order. Sparse Binarizer fitting can validate a
negative threshold, but transformation rejects it. Inputs are preserved; output
arrays own their storage. In-place/`copy=False` behavior, CSC objects, float32
output, Python warning protocols and sparse composition dispatch are not exposed.

Quiet IEEE arithmetic follows source outcomes on extreme finite inputs: norm
overflow can produce an infinite returned norm and zero normalized values;
max normalization of overflowing duplicate sums can yield NaNs. These outcomes
are compared explicitly with sklearn/SciPy, without a native trapped overflow
or invalid division. Ordinary norm reductions may differ at rounding precision.

Both estimator types implement the existing dense transformer protocol, so they
work inside Pipeline, FeatureUnion and ColumnTransformer with one-to-one names.
They have no supported inverse transform. The shared voting/bagging/stacking/
pipeline classifier dispatcher now forwards supported sample weights to the
MultinomialNB hierarchy, including BernoulliNB and ComplementNB. Its old
weight rejection and capability flag were stale after weighted discrete NB was
implemented. Weight domains remain those of the underlying estimators; separate
multioutput/chain dispatchers retain their existing documented limits. New
reference cases cover weighted and unweighted pipelines, voting and bagging
with all three NB classes. See `example/stateless_feature_preprocessing.f90`.

## PolynomialFeatures estimator and retained array API

`polynomial_features` is now both an estimator type and the retained array-call
generic, exported by `sklearn_preprocessing` and `sklearn`:

```fortran
type(polynomial_features) :: poly
real(dp), allocatable :: z(:,:)
integer(int64), allocatable :: exponents(:,:)
poly%degree=4
poly%min_degree=2
poly%include_bias=.false.
z=poly%fit_transform(x)
exponents=poly%get_powers()       ! alias: poly%powers_()
z=polynomial_features(x,3)       ! earlier array-call syntax still works
```

The type supports dense/CSR `fit`, `transform`, `fit_transform`,
`get_feature_names_out`, `get_powers` and its `powers_()` alias. Degree and count
fields use int64. Controls are maximum `degree=2`, `min_degree=0`,
`include_bias=.true.` and `interaction_only=.false.`. The degree pair represents
sklearn's `(min_degree,max_degree)` form; a minimum of zero/one excludes no
positive-degree term, and bias inclusion is independent of that minimum.
Degree zero without bias is rejected. Interaction-only ranges above the input
width may produce a valid zero-column result. The former degree-12 ceiling is
removed from the array call, which also accepts optional `min_degree` after its
earlier four arguments. Type constructors use keywords (or set fields after
declaration); the first positional structure-constructor component is the
internal transformer parent, not Python's degree argument.

Fitting validates finite/nonempty input and records `n_features_in_`, int64
`n_output_features_`, degree snapshots and optional `feature_names_in_`. It
counts combinations without allocating the expansion or exponent table. Count
arithmetic checks int64 overflow and uses exact reduced binomials and a
Vandermonde difference for narrow high-degree ranges. Fit-only counts can exceed
the package's CSR column range. `get_powers` materializes an int64 matrix shaped
`(n_output_features_,n_features_in_)`; names and powers are generated on demand.
Numeric transformation and metadata require fitting. Queries must match input
width. Changing degree/bias/interaction controls requires refitting. Unnamed
refits clear fitted names. Feature names preserve supplied UTF-8 strings and use
source ordering, spaces and exponent suffixes; bias is named `1`.

Dense output is a Fortran column-major array, corresponding to source `order='F'`;
the Python memory-order selector is not exposed. Dense multiplication reuses the
previous degree's suffix products in sklearn's association order. It streams two
degree buffers instead of retaining the entire lower-degree expansion when only
higher degrees are requested. Sparse output is real64 CSR. Global feature-column
ranks use exact combinatorial counts, while sparse enumeration uses stored row
features. Degrees at most three retain explicit product zeros, as in sklearn's
CSR fast path; the higher-degree CSC path removes zero products except original
linear entries. Quiet IEEE multiplication retains source infinities and NaNs.
For higher degrees, potentially overflowing rows also account for implicit zeros,
matching SciPy's sparse multiplication union semantics (`Inf * 0` may store NaN).
The dense and sparse association paths can legitimately differ on extreme inputs.

Two sklearn 1.6.1 defects receive explicit corrections:

- Noncanonical CSR inputs are copied, sorted and coalesced before expansion.
  The raw source fast path can compute incorrect duplicate-column products
  (for a row representing `[5,1]`, one observed square was `19` rather than `25`).
  Native results use the public canonical-CSR oracle, with ordinary cases also
  checked against the equivalent dense expansion. Raw source results/errors are
  retained in validation reports. Coalescing must leave finite input values;
  duplicate sums that overflow receive a diagnostic.
- Zero-column interaction results have empty powers/name arrays. Source can raise
  from `vstack([])` or sparse `hstack([])` for these otherwise fitted shapes;
  those exceptions are retained and the native empty arrays preserve dimensions.

CSR output columns and stored counts retain the package's default-integer index
limit; dense/powers/name allocations check addressable ranges and allocation
status. Very large fit-only counts do not imply a materializable expansion.
Outputs own their storage; input arrays remain unchanged. CSC objects, float32
output, Python warning protocols and sparse pipeline dispatch are not exposed.
Dense Pipeline, FeatureUnion and ColumnTransformer use the existing transformer
protocol and polynomial output names. There is no inverse transform. See
`example/polynomial_feature_pipeline.f90`.

## Image and grid graph builders

`grid_to_graph` and `img_to_graph` are exported by `sklearn_image_graph`,
`sklearn_image` and the `sklearn` facade. Both return owned real64 `csr_matrix`
objects, with sorted, 1-based columns. Use `%to_dense()` for the counterpart of
source `return_as=np.ndarray`; COO/CSC output classes and a dtype selector are
not exposed.

```fortran
type(csr_matrix) :: lattice,gradient
logical :: selected(2,3)
real(dp) :: image(2,3)
lattice=grid_to_graph(2,3)        ! n_z defaults to one
selected=.true.
gradient=img_to_graph(image,selected)
```

`grid_to_graph(n_x,n_y,n_z,mask)` builds axis-adjacent voxel connectivity with
unit edge weights and unit diagonal entries. All dimensions must be positive;
`n_z` is optional. Its optional logical mask may be scalar or rank one, two or
three, with total size equal to the grid volume. Multidimensional masks flatten
in C order, matching source. Pass `mask=` when omitting `n_z`.

`img_to_graph(image,mask)` accepts real64 scalar, vector, matrix and rank-three
arrays. A vector maps to source `atleast_3d` shape `(1,n,1)`; a matrix maps to
`(n_x,n_y,1)`. An image mask must have the same rank and shape as the image.
Zero-volume images and empty selections return valid `(0,0)` CSR matrices.

Voxel numbering follows NumPy C order: z varies fastest, then y, then x.
Masking compacts selected voxel numbers in that order. Only immediate axis
neighbors are connected, in both directions; there are no diagonal spatial
neighbors or wraparound connections. Image edge weights are absolute differences
of adjacent voxel values, and diagonal entries contain the selected image values.
Explicit zero gradients and zero diagonals remain stored. Negative values,
NaNs and infinities are accepted, as in source. Quiet IEEE arithmetic preserves
NaN/infinity results without triggering the checked build's arithmetic traps.

The native image mask path corrects sklearn 1.6.1's singleton-axis defect:
source squeezes the image when selecting diagonal values but leaves its mask
unsqueezed. Same-shaped masks can therefore raise `IndexError`. Native masks
retain their declared shape; reference reports retain those source exceptions
and use the public source function with a mask matched to its internally
squeezed image as the numerical oracle. Arbitrary malformed mask sizes/shapes are diagnosed.

Construction visits the grid and selected edges, using O(volume + stored entries)
memory rather than allocating dense adjacency. CSR dimensions/stored counts
retain the package's default-integer range; checked int64 volume/count arithmetic
precedes allocations, with diagnostics for unsupported ranges/allocation failure.
See `example/image_graphs.f90`.

## Quiet subtraction at the real64 boundary

The shared internal `ieee_difference` helper now preserves correctly rounded
finite differences at the overflow boundary. For example, both
`huge(1._dp) - (-1.e200_dp)` and `1.e200_dp - (-huge(1._dp))` round to the largest
finite real64 value under default round-to-nearest arithmetic. The earlier
`HUGE+b` guard could return infinity for the latter expression. Power-of-two
scaling in the extreme opposite-sign path distinguishes a rounded finite result
from true overflow without changing halting modes. Ordinary finite subtraction,
signed zeros and existing nonfinite semantics are retained. This also corrects
shared reductions and sparse/image/weighted-model consumers of that helper.


## Stochastic multilayer perceptrons

`mlp_classifier` and `mlp_regressor` accept dense finite real64 feature matrices,
integer class labels/indicator matrices or real scalar/matrix responses. Set `hidden_layer_sizes` to a positive
integer array (default `[100]`); an allocated empty array gives no hidden layer.
`activation` is `relu`, `tanh`, `logistic` or `identity`. `solver` is `adam`
(default), `sgd` or `lbfgs`. Binary classifiers use a single logistic output, multiclass
classifiers use softmax, and regression uses an identity output.

`batch_size=0` represents sklearn's `auto` (`min(200,n_samples)`); positive
sizes are clipped to the sample count. `shuffle=.true.` and nonnegative
`random_state` select the NumPy-compatible initialization/permutation stream.
The existing native seed default remains zero. `learning_rate_init=.001`,
`alpha=.0001`, `max_iter=200`, `tol=.0001`, `n_iter_no_change=10` match source
stochastic defaults. Zero tolerance is accepted. Default cold fits are fresh and repeatable.

Adam uses `beta_1=.9`, `beta_2=.999`, `epsilon=1e-8`. SGD uses `momentum=.9`,
`nesterovs_momentum=.true.` and `learning_rate='constant'`, `'invscaling'` or
`'adaptive'`; `power_t=.5` controls inverse scaling. Inverse scaling updates
after each epoch using `(t_+1)**power_t`; adaptive scheduling divides by five
when the strict source patience test fails, stopping when the rate is already
at most 1e-6. Adam ignores the SGD schedule and momentum, as in sklearn.

Inspect `layers_(l)%weights` and `%bias`, `loss_curve_`, `loss_`, `best_loss_`,
`n_iter_`, `t_`, `n_features_in_`, `n_outputs_`, `n_layers_` and
`out_activation_`. `t_` counts samples, while Adam optimizer updates count
minibatches. `converged_` is a native diagnostic for loss/patience stopping.
`predict_proba` returns both binary class probabilities;
`predict_log_proba` preserves negative infinity at exact zero probabilities.
`predict`, `score` and the query shape checks retain their prior signatures.

See [the example](../example/stochastic_mlp.f90). For numerical rounding
sensitivity and unsupported interfaces, see the stochastic MLP section of
[COVERAGE.md](COVERAGE.md).


## L-BFGS multilayer perceptrons

Set `mlp_classifier%solver='lbfgs'` or `mlp_regressor%solver='lbfgs'` for
full-data limited-memory quasi-Newton training. `max_iter=200` controls accepted
optimizer steps, `max_fun=15000` controls function/gradient evaluations, and
`tol=.0001` controls the projected gradient infinity norm. The evaluation limit
is soft: a line search can exceed it before the next accepted step. The solver
also uses SciPy's default relative function-reduction tolerance, 1e7 times
machine epsilon. A fit may stop at initialization with `n_iter_=0`.

The existing hidden-layer, activation, alpha, seed, prediction and score
interfaces apply. Minibatch/shuffle and stochastic optimizer controls are
ignored after parameter validation. L2 regularization divides by the full
sample count. `loss_` is the final full-data objective. A fresh L-BFGS-only fit
has `t_=0` and unallocated `loss_curve_`; warm calls retain any earlier
stochastic history and clock. `best_loss_` is a stochastic-only diagnostic.

Native optimizer diagnostics are `n_function_evaluations_`, `converged_`,
`optimization_message_`, `gradient_`, `previous_parameters_` and
`previous_loss_`. Packed vectors contain every coefficient matrix in row-major
order, then every bias vector. These extra diagnostic attributes support
objective/gradient and termination checks and are not sklearn public fields.
A cold stochastic fit recreates its optimizer and history. L-BFGS retains any existing stochastic optimizer/history, including on cold fits, as detailed below.

Long nonconvex optimization can yield different final parameters, predictions
and work counts from SciPy's optimizer. The reference suite retains those
endpoint differences and independently validates sklearn loss/gradients at the
returned parameters and the solver's stopping criteria. See
[COVERAGE.md](COVERAGE.md) and [the XOR example](../example/lbfgs_mlp.f90).


## Warm-start multilayer perceptrons

Set `warm_start=.true.` on `mlp_classifier` or `mlp_regressor` to reuse fitted
weights and biases in later `fit` calls. The first call initializes normally.
Warm classifiers require the same set of labels, and feature/layer counts
remain fixed. For stochastic solvers, positive hidden-size changes with the
same layer count leave actual widths unchanged; a cold fit applies them.
L-BFGS also requires the declared widths to match the existing parameter shapes.
Published parameter edits and compatible shape replacements are honored.

Each Adam/SGD fit recreates optimizer moments/velocities and its initial rate.
Warm calls retain `loss_curve_`, `best_loss_`, the native patience diagnostic
`no_improvement_count_`, and a 64-bit `t_`. `n_iter_` counts only the latest
call's epochs; `size(loss_curve_)` counts all retained epochs. A fresh shuffle
stream uses the current integer seed without repeating initialization draws.
Setting `warm_start=.false.` requests new parameters and a fresh sample count.
A cold stochastic fit also resets history and optimizer state; L-BFGS preserves
existing stochastic history/cache as described under incremental fitting.

Warm L-BFGS preserves existing stochastic history and `t_`, and resets its own
iteration/evaluation counters. It can be followed by another stochastic warm
fit when stochastic history already exists. A newly fitted L-BFGS-only model
has no such history: use a cold stochastic fit to switch from that state.

Long or sensitive solver handoffs can amplify backend roundoff. The retained
reference reports compare the original trajectories and identify the isolated
checkpoint-response bound; see [COVERAGE.md](COVERAGE.md) and
[the warm-start example](../example/warm_started_mlp.f90).


## MLP matrix targets

`mlp_regressor%fit(x,y)` accepts an n_samples-by-n_responses real matrix for
joint training with shared hidden layers. Use `predict_multioutput(x)` to get
an n_queries-by-n_responses matrix and `score(x,y_matrix)` for uniform-average
per-response R2. A one-column target also permits the original vector predict
method. A model with multiple responses requires the matrix method. Scoring
one sample returns NaN; constant-response scores follow sklearn force_finite
behavior. Reported squared loss averages over both samples and responses;
updates and the L-BFGS supplied Jacobian retain sklearn 1.6.1's sample-only
gradient normalization. The regularization denominator remains n_samples.

`mlp_classifier%fit(x,y_indicator)` accepts integer zero/one matrices with at
least two label columns. The fitted native diagnostic `multilabel_` is true,
`out_activation_='logistic'` and classes_ lists zero-based label-column indices.
Use `predict_indicator(x)` for an integer indicator matrix. Each label is
positive only for probability >0.5. `predict_proba` and `predict_log_proba`
return one positive-event probability/log probability per label; rows need not
sum to one. `score(x,y_indicator)` measures exact-row-match accuracy, rather
than averaging individual label decisions. Vector predict is reserved for
vector/binary/multiclass target models.

An n-by-1 classification matrix follows the existing vector-label contract,
including binary probability expansion. Warm matrix fits require compatible
target kind and output width; cold fits can change them. All supported MLP
solvers and warm-start behavior apply. See
[the example](../example/mlp_matrix_targets.f90) and [coverage details](COVERAGE.md).


## Incremental multilayer perceptrons

`mlp_regressor%partial_fit(x,y)` accepts vector or matrix responses.
`mlp_classifier%partial_fit(x,y,classes=...)` accepts vector labels or indicator
matrices. Adam/SGD perform exactly one epoch per call, retaining moments or
velocities, optimizer step/rate state, loss history, patience state and the
64-bit sample clock. `n_iter_` counts the current call (one epoch); each batch
can still produce multiple optimizer steps.

Declare all possible classifier classes on the first partial call. The array
may be unsorted or contain duplicates; later declarations must identify the
same set. Vector batches may contain only a subset of those classes unless
`warm_start=.true.`, which activates sklearn's strict same-class-set check.
For indicator matrices the normal declaration is `[0,1,...,n_labels-1]`.
Existing fitted classifiers can omit the declaration. A declaration may contain
a single class, as described below. Feature/output
counts and target kind remain compatible across incremental calls.

The cached optimizer retains its type and optimizer-specific settings until a
regular stochastic fit creates a new optimizer. Thus changing public
`learning_rate_init`, momentum/Nesterov, Adam betas/epsilon, inverse exponent or
schedule between partial calls does not update the cache. Even changing the
public stochastic solver leaves an existing cached optimizer in use. Alpha,
activation, batching, shuffling, seed, tolerance and patience controls apply to
the current call. Integer seeds restart the per-call shuffle stream; only the
first call consumes initialization draws. Ordinary warm fits still recreate
optimizer state while retaining weights/history.

Native cached-state diagnostics include `optimizer_ready_`, `optimizer_kind_`,
`optimizer_rate_`, `optimizer_step_` and the `optimizer_*` parameter fields.
They represent sklearn private optimizer state rather than additional sklearn
public parameters. Cached parameter shapes must remain compatible.

L-BFGS classifier partial calls are rejected. Installed sklearn 1.6.1 exposes
regression partial_fit with L-BFGS because of its availability predicate; that
path performs a full bounded-iteration L-BFGS call, rather than one stochastic
epoch, and is retained here. L-BFGS leaves existing stochastic history/cache
intact. A cold L-BFGS fit reinitializes weights and sample count while preserving
that history/cache; a later stochastic partial call can resume it. A newly
created L-BFGS-only model has no stochastic history, so switching it to a
stochastic partial/warm call requires a prior ordinary stochastic fit.

See [the streaming example](../example/incremental_mlp.f90) and
[coverage details](COVERAGE.md). CSR MLP inputs are described below.

## MLP validation-set early stopping

Set `early_stopping=.true.` for Adam/SGD fits and use `validation_fraction`
(default 0.1) to reserve a holdout. Its size is `ceiling(n*validation_fraction)`;
the training partition must remain nonempty. Integer-seeded splitting follows
the initialization RNG draws and precedes epoch shuffling. Binary vector
classification with two classes uses a stratified holdout, requiring at least two observations
per class and at least two observations in each partition. Multiclass,
multilabel and regression targets use an unstratified permutation, as in
sklearn 1.6.1. The fraction must be in [0,1); zero is valid only when no
stochastic validation split is requested.

`validation_scores_` records each epoch's classifier accuracy (exact-row-match
for multilabel) or uniform-average response R2. `best_validation_score_`
tracks strict improvements. A score below `best_validation_score_+tol`
increments patience; stopping occurs when the count exceeds
`n_iter_no_change`, with SGD adaptive rate reductions preceding termination.
The final weights/biases are restored from the best validation checkpoint.
Optimizer buffers, `loss_` and the loss history describe the actual final
training epoch. `best_loss_` is NaN, representing Python's None; validation
stopping does not track a best training loss. The 64-bit `t_` counts only
training-partition samples. A one-row regression holdout yields NaN R2, resets
patience without improving the checkpoint, and restores initialization on a
cold fit.

Warm fits retain validation history, best score and patience, while drawing a
fresh holdout from the per-call integer seed. The restored checkpoint follows
sklearn's array aliasing: warm stochastic updates also modify that checkpoint
until a new strict improvement saves a copy. Cold stochastic fits reset history;
cold L-BFGS resets its initial checkpoint while preserving existing stochastic
history. L-BFGS itself ignores early stopping. Stochastic partial calls reject
early stopping. Toggling validation stopping on/off during a warm fit requires
a cold fit because the corresponding source history is unavailable.

Native diagnostics `training_indices_` and `validation_indices_` contain
one-based positions in the last stochastic holdout split; `best_layers_` stores
the checkpoint. These expose private implementation state, rather than adding
new estimator algorithms. With validation stopping disabled in a stochastic fit, split diagnostics
are unallocated. See [the example](../example/early_stopping_mlp.f90).

## CSR multilayer perceptrons

Both MLP types accept the native `csr_matrix` as `x` in `fit`, `partial_fit`,
prediction and scoring methods. Dense vector/matrix target contracts remain
the same. This includes joint-response regression, vector classifiers,
multilabel indicators, probability/log-probability methods and matrix-returning
prediction adapters. Adam, SGD, L-BFGS, warm starts, cached incremental
optimizers and validation stopping share the dense implementation's controls
and state. A fitted model may switch between dense and CSR inputs provided
feature counts and target layouts remain compatible.

CSR storage uses one-based `indptr` and column indices. Unsorted columns,
duplicate entries, explicit zeros, empty rows and zero-stored-value matrices
are accepted. Duplicate contributions are summed by sparse products without
sorting or modifying the input arrays. Features and stored values must be
nonempty in shape and finite, respectively; a nonempty shape may have no
stored entries. Malformed storage and incompatible feature/sample counts
are rejected before numerical kernels run.

The first affine layer and its coefficient gradient traverse CSR entries
directly. Minibatches and validation partitions select row indices without
forming a dense feature matrix. Network parameters, gradients, subsequent
activations and targets remain dense. Memory therefore still depends on the
input-feature count times the first-layer width; CSR does not make the
parameter arrays sparse. Training and querying leave storage unchanged.
Only the native CSR container is accepted by these overloads. See
[the example](../example/sparse_mlp.f90) and [coverage details](COVERAGE.md).

## Single-class MLP classifiers

`mlp_classifier%fit(x,y)` accepts one unique integer label, including an n-by-1
target matrix. The first `partial_fit` declaration may also contain one class;
later declarations and labels must remain compatible. Dense and CSR inputs,
all regular-fit solvers, stochastic partial fitting, warm starts and validation
stopping retain the same contracts as other MLP classifiers.

The single class is encoded as zero in a one-logit network, matching sklearn's
LabelBinarizer. `predict` always returns that sole label, regardless of the
sigmoid threshold. The source probability convention still returns two columns
from `predict_proba`/`predict_log_proba`, even though `classes_` has one entry;
these columns should not be interpreted as two declared class labels.
Native diagnostic `single_class_` identifies this fitted encoding. Query
accuracy can be below one if true labels differ from the sole fitted label.

Validation stopping stratifies the one-class population, shuffles training and
validation indices separately and permits one observation in either partition.
Its validation accuracy is always one. With positive tolerance, flat scores
consume patience; with zero tolerance they do not, following sklearn's strict
comparison. Warm histories, optimizer recreation and checkpoint alias behavior
are retained. A cold fit can change between single-class, binary, multiclass
and multilabel targets. Warm/incremental fits cannot expand a declared class
set; declare all expected classes up front when expansion is required.

CSR vector prediction validates storage before allocating its result, including
malformed inputs with oversized row counts. See
[the example](../example/single_class_mlp.f90) and [coverage details](COVERAGE.md).

## Frozen estimators

`frozen_estimator` implements a dense subset of sklearn 1.6.1 FrozenEstimator.
Declare the wrapped model `TARGET` and associate `fixed%estimator => model`, or
call `fixed%set_params(model)`. The target must outlive every wrapper and pipeline
copy that references it. The wrapper borrows the model; it does not own a copy.
External refits and parameter changes are visible immediately.

`fit(x,y,sample_weight)` only checks whether the target is fitted. All arguments
are optional and ignored, including their types, ranks, values and shapes.
This requires Fortran 2018 assumed-rank support. Stateless Normalizer, Binarizer
and FunctionTransformer targets are considered fitted without an explicit fit.
`fit_transform` and `fit_predict` are deliberately unavailable.

`has_method(name)` describes the target's supported operations. Dense transforms,
inverse transforms, feature names, classifier probabilities/log probabilities,
decision functions and scores are delegated where supported. Use `predict` for
scalar regression, `predict_class` for integer class labels, `predict_matrix`
for joint regression and `predict_indicator` for MLP multilabel classification.
`get_classes()` returns classifier labels. `bridge_features()` returns zero when
native metadata is unavailable. KNN classifier and regressor wrappers use fitted
feature metadata for dense and CSR fits, including precomputed distances and
joint targets; external refits update the reported count immediately.
The internal bridge methods also let pipelines
forward supported operations; they are not additional algorithms.

`get_params(deep)` returns a `frozen_parameters` helper containing only the
estimator pointer; `deep` has no effect. `get_estimator()` returns that pointer.
On a wrapper declared `TARGET`, `clone()` returns a pointer to the same wrapper,
so rebinding through that alias affects the original. Ordinary Fortran value
assignment copies the wrapper while sharing its estimator target; rebinding
one such copy does not rebind other copies.

Supported targets include the native base-dispatch classifier/regressor families,
MLPs and transformer-protocol implementations, including pipelines. Transformer
adapters cover StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler,
SimpleImputer, KNNImputer, MissingIndicator, OneHotEncoder, OrdinalEncoder,
PowerTransformer, QuantileTransformer, KBinsDiscretizer, SplineTransformer,
FunctionTransformer, PolynomialFeatures, Normalizer, Binarizer, VarianceThreshold,
PCA, TruncatedSVD, ColumnTransformer and FeatureUnion. Other transformer families
have no fitted-state adapter in this initial subset.
Query inputs are dense real64 arrays. This does not add Python-style
general attribute forwarding, global estimator cloning, metadata routing or every
estimator-specific method. Access the target pointer for methods such as PCA
covariance. A wrapped native pipeline retains its explicit outer-fit requirement.
For all-data calibration with a frozen classifier, use the existing calibrated
classifier's `prefit=.true.` control; its logical ensemble API is unchanged.
See [the frozen pipeline example](../example/frozen_pipeline.f90).


## Low-rank matrices and regression generators

`make_low_rank_matrix` and `make_regression` are exported by `sklearn_datasets`
and the `sklearn` facade. Their implementation is in `sklearn_regression_datasets`.
The new function returns an allocated real64 matrix:

```fortran
x = make_low_rank_matrix(n_samples,n_features,effective_rank,tail_strength,random_state)
```

All arguments are optional: dimensions default to 100, effective rank to 10,
tail strength to 0.5 and integer seed to 0. The singular profile is
`(1-tail)*exp(-(i/rank)**2) + tail*exp(-0.1*i/rank)`, with zero-based singular
index `i`. Independent Gaussian economic-QR bases follow sklearn's draw order
and LAPACK's zero-tail/length-one reflector convention. Dimensions and effective
rank must be positive; finite tail strength must lie in `[0,1]`.

The existing regression call remains valid, with new optional arguments appended:

```fortran
call make_regression(n_samples,n_features,x,y,n_informative,noise,bias,random_state,coef, &
  n_targets,effective_rank,tail_strength,shuffle)
```

Declare `y(:)` and optional `coef(:)` for a scalar response, or `y(:,:)` and
`coef(:,:)` for matrix responses. The matrix overload accepts positive
`n_targets` (default 1), returning shapes `(samples,targets)` and
`(features,targets)`. A vector output requires one target. Ranks are preserved
when any dimension is one, rather than using Python's `squeeze` convention.
`n_informative` defaults to 10 and is clamped to the feature count; zero gives
bias-only targets before noise. `effective_rank` absent selects standard-normal
features; present selects the low-rank generator using the same RNG instance.
`tail_strength` defaults to 0.5. Noise defaults to zero, bias to zero and shuffle
to true. Samples and features are permuted independently, with coefficients
permuted to match the returned feature order. No normal draws occur for zero
noise. Coefficient output presence does not alter generated data.

Both generators own isolated NumPy-compatible legacy RNG state; omitted seeds
use zero and calls leave the intrinsic Fortran RNG unchanged. This intentionally
changes the old regression generator's seeded arrays and default RNG behavior
to follow sklearn's integer-seeded algorithm. The original positional argument
order is retained. Finite nonnegative noise, finite bias, nonnegative informative
counts and valid tail strength are checked even when an option has no effect.
Very large finite noise can return source-matched infinities without triggering
floating-point traps. Other existing generators retain their documented RNGs.
See [the example](../example/low_rank_regression.f90).


## Seeded blobs, moons and circles

`make_blobs`, `make_moons` and `make_circles` now use isolated NumPy-compatible
legacy RNG state. Their native default seed is 0. This intentionally changes the
old intrinsic-RNG seeded arrays while retaining the original positional call
forms. Their scalar size arguments require positive sample counts; vector counts
may be zero, including all-empty outputs. Labels remain zero-based integers.

```fortran
call make_blobs(n_samples,n_features,n_centers,x,y,random_state,cluster_std,centers, &
  center_box,shuffle,centers_out)
call make_moons(n_samples,x,y,noise,random_state,shuffle)
call make_circles(n_samples,x,y,noise,factor,random_state,shuffle)
```

For blobs, `n_samples` may be a scalar total or a vector of nonnegative
per-cluster counts. Scalar totals distribute the remainder to the first
clusters. `n_centers` is now optional: absent scalar-count calls use three
random centers or infer the number from an explicit center matrix; vector-count
calls infer it from the count length. A supplied `n_centers` must agree with
explicit center/count dimensions. Use `x=x,y=y` keywords to omit this middle
argument. Explicit centers also determine the output feature width, while the
supplied `n_features` argument must still be positive.

`cluster_std` accepts a nonnegative finite scalar or a vector with one scale
per cluster; default 1. The scalar/vector adapter uses Fortran 2018 assumed rank.
Vector NaNs and positive infinities follow the source's quiet IEEE output
behavior. Higher-rank scale arrays are outside this interface. The optional
`center_box(:)` holds two finite ordered bounds, default `[-10,10]`; equal
bounds are valid. It is ignored when explicit centers are supplied.
`centers_out(:,:)` returns an allocated copy of the center locations without
altering generated samples. Gaussian values are drawn cluster-by-cluster in
row-major order, including zero-scale draws, followed by optional sample
shuffling (default true).

For moons/circles, a two-entry integer vector specifies outer/inner class counts.
A scalar total uses floor(total/2) outer points and the remaining inner points.
Singleton arcs/circles and empty classes follow NumPy linspace conventions;
all-empty results have shape `(0,2)`. Circle factors lie in `[0,1)`, including
zero; default 0.8. Optional finite nonnegative noise is applied after shuffling,
including normal draws for an explicitly provided zero noise. Omitted noise
adds no draws. `shuffle` defaults to true. Large finite scales/noise can return
source-matched infinities without floating-point traps. All calls leave the
intrinsic Fortran RNG unchanged. See [the example](../example/geometric_samples.f90).


## Multilabel classification samples

`make_multilabel_classification` is exported by `sklearn_datasets` and the
`sklearn` facade. It implements sklearn 1.6.1's Poisson document/label generator
using isolated legacy NumPy RNG state:

```fortran
call make_multilabel_classification(n_samples,n_features,x,y,n_classes,n_labels,length, &
  allow_unlabeled,random_state,p_c,p_w_c)
```

Samples/features are positive integers. Optional defaults are five classes,
mean label count two, mean document length 50, `allow_unlabeled=.true.` and
integer seed 0. Classes and length must be positive; mean label count is
nonnegative. Rejection sampling limits label counts to the class population,
requires nonempty labels when requested, and always requires nonempty documents.
The combination zero `n_labels` and false `allow_unlabeled` is rejected as
unsatisfiable; the source rejection loop does not terminate for that combination.

The six output overloads select representation through declared Fortran types:

- `x(:,:)` real64 or `type(csr_matrix)` for features;
- `y(:,:)` integer indicators, `type(csr_matrix)` indicators, or an allocated
  vector of existing `type(label_set)` values for class sets.

This replaces Python's `sparse` and `return_indicator` controls. Indicator
columns retain all declared classes. Label sets are canonical sorted zero-based
class IDs; Python set iteration order is not reproduced as a public ordering
contract. CSR pointers/column indices are one-based and sorted, with duplicates
summed and only positive feature counts stored. CSR indicator data use the
package's real64 storage with values one, while dense indicators are integers.
Feature counts are nonnegative integers represented as real64.

Optional allocated `p_c(:)` and `p_w_c(:,:)` return class priors and conditional
feature probabilities, shapes `(classes)` and `(features,classes)`. Output
representation and probability-output presence do not alter random draws.
Sparse generation uses per-row word counts and dynamically grown CSR buffers;
it does not allocate the dense sample-by-feature matrix. The conditional
probability matrix still requires features-by-classes storage. CSR/document
sizes must fit the package's integer indexing limits. Integer seeds leave the
intrinsic Fortran RNG unchanged. See [the example](../example/multilabel_samples.f90).

## Bicluster sample generators

`call make_biclusters(shape, n_clusters, data, rows, cols, noise, minval,
maxval, shuffle, random_state)` creates a block diagonal matrix.
`make_checkerboard` takes the same arguments and creates every Cartesian block;
its `n_clusters` can be a scalar or a two-element row/column cluster vector.
These routines are exported by `sklearn` and `sklearn_datasets`.

`shape` is an integer vector `[n_samples,n_features]`, including empty axes.
`data` is allocatable real(dp); `rows` and `cols` are allocatable logical
matrices of shape `[n_blocks,n_samples]` and `[n_blocks,n_features]`. Diagonal
data has `n_clusters` blocks, checkerboards have the product of the two
cluster counts. Empty clusters retain their mask rows.

Defaults are noise 0, minval 10, maxval 100, shuffle true and random_state 0.
Cluster amplitudes are uniform, axis populations are multinomial, and positive
noise adds independent Gaussian samples. Integer-seeded output follows sklearn
1.6.1/NumPy RandomState draw ordering, including draws for empty blocks and
shuffle's fresh stream at the original seed. Calls do not alter the Fortran
intrinsic random stream. Python None and RandomState objects are unsupported.

Dimensions must be nonnegative and cluster counts positive. Bounds and noise
must be finite, noise nonnegative and maxval at least minval, with a finite
range. Checkerboard block counts must fit default integer indexing.
Large finite noise may produce quiet IEEE infinities, matching source output.

## Dictionary signal and sparse SPD generators

`call make_sparse_coded_signal(n_samples, n_components, n_features,
n_nonzero_coefs, data, dictionary, code, random_state)` returns allocatable
real(dp) matrices of shape `[n_samples,n_features]`,
`[n_components,n_features]` and `[n_samples,n_components]`. Dictionary rows
have unit norm, each code row has the requested number of nonzero coefficients,
and `data=matmul(code,dictionary)`. All dimensions must be positive, with
`1 <= n_nonzero_coefs <= n_components`. Unlike Python's squeeze return, all
singleton axes retain rank two.

`call make_sparse_spd_matrix(matrix, n_dim, alpha, norm_diag, smallest_coef,
largest_coef, random_state)` accepts an allocatable real(dp) matrix or
`csr_matrix` output. Defaults are n_dim=1, alpha=.95, norm_diag=false,
smallest_coef=.1, largest_coef=.9. Dimensions must be positive and n_dim squared
must fit default integer indexing. Alpha and both coefficients must be finite
and in [0,1]; reversed coefficient bounds follow the source uniform draw.
Alpha controls factor sparsity, not final matrix sparsity. Norm_diag scales
the diagonal to one. Dense workspaces and a full population permutation are
used, including for CSR output. CSR stores numerical nonzeros and omits explicit
zeros; other Python sparse formats are unsupported. Extreme dense factors can
produce matrices too ill-conditioned for numerical positive-definiteness
certificates, as in the source.

Both routines are exported through `sklearn_datasets` and `sklearn`. Integer
random_state defaults to zero and reproduces the sklearn 1.6.1 / NumPy 2.2.6
legacy stream, with SciPy 1.15.3 sparse-random selection for SPD generation.
Python None and RandomState objects are unsupported. The intrinsic Fortran
random stream is untouched.

## Multilabel ranking measures

`coverage_error(y, scores, sample_weight)`,
`label_ranking_average_precision_score(y, scores, sample_weight)` and
`label_ranking_loss(y, scores, sample_weight)` return real(dp) scalar scores.
They are exported through `sklearn_metrics`, `sklearn_multilabel_ranking` and
`sklearn`. Targets can be rank-two integer or logical indicators; integer
indicators may contain at most two distinct values, with nonzero values
relevant as in the source. Scores are finite real(dp) matrices of matching
shape, with larger scores indicating greater relevance.

Coverage gives each relevant label the maximal rank of its tie group, and
returns the maximum relevant-label rank per row. Empty relevant sets contribute
zero. Ranking average precision averages relevant/total label ratios at maximal
tie ranks; empty or full relevant sets contribute one. Ranking loss counts
incorrectly ordered relevant/irrelevant pairs, including all tied pairs, divided
by the number of such pairs. Empty or full relevant sets contribute zero.

Samples must be nonempty. Coverage and loss require at least two labels;
ranking average precision also accepts a single label. Optional finite
sample_weight is a vector of matching sample count. Signed weights are accepted.
Zero total weight is diagnosed consistently, including for average precision,
where Python can instead warn and return NaN. Quiet IEEE accumulation avoids
trapping on overflowing finite weight arithmetic.

Average precision and loss also accept native `csr_matrix` targets. CSR must
be canonical: sorted unique column indices, all stored values one, and no
explicit zeros. Scores remain dense; only one target row is expanded at a time.
Coverage uses dense indicators, matching the source's accepted input. Native
CSR diagnostics are stricter than Python's handling of noncanonical storage.
Private merge sorting takes O(n_labels log(n_labels)) time per nondegenerate
row and O(n_labels) workspace.

## Quantile, deviance and logarithmic regression measures

The legacy `mean_pinball_loss`, `d2_pinball_score`, `d2_absolute_error_score`,
`root_mean_squared_log_error`, `mean_tweedie_deviance` and `d2_tweedie_score`
imports remain available through `sklearn_regression_metrics`, `sklearn_metrics`
and `sklearn`. Existing positional/keyword adapters are retained.
Current contracts are specified in [the logarithmic error section](#weighted-logarithmic-errors-and-poissongamma-deviance),
[the general Tweedie section](#general-weighted-tweedie-deviance-and-d2) and
[the pinball/quantile section](#pinball-loss-and-d2-quantile-scores).

## Classification margins and discounted ranking

`hinge_loss(y, decision, labels, sample_weight)` takes integer class targets
and real(dp) decisions. Binary decisions can be a vector or one-column matrix.
The larger of two observed labels is positive; a single observed class is
encoded negative, including when two labels are supplied, as in the baseline.
Multiclass decisions are `[n_samples,n_classes]` and use the Crammer-Singer
margin against the highest competing score. Optional labels are sorted and
deduplicated before matching score columns. Binary label-binarization follows
the source's observed targets; labels primarily declares missing multiclass
categories.

`top_k_accuracy_score(y, scores, k, normalize, sample_weight, labels)` defaults
to k=2 and normalize=true. Binary scores must be a vector or one-column
matrix. The threshold is .5 when the entire score vector lies in [0,1],
otherwise zero; equality predicts the negative class. Multiclass scores need
at least three columns. Class-score columns correspond to sorted labels,
inferred from targets or supplied explicitly. Explicit labels must be unique
and ordered; every target must be included. Equal multiclass scores favor the
higher class index. k must be positive; k at or above the class count produces
a perfect score. normalize=false returns a real(dp) count or weighted count,
and permits a zero total sample weight. The implementation determines the
true class's rank in linear time per sample without sorting all classes.

`dcg_score(relevance, scores, k, log_base, sample_weight, ignore_ties)` and
`ndcg_score(relevance, scores, k, sample_weight, ignore_ties)` take matching
rank-two relevance/score matrices with at least two document columns. Relevance
can be real(dp), integer or logical. Default k is all documents; explicit k
must be positive. DCG defaults to log_base=2, with any finite positive base
allowed. Base one produces zero discounts; bases below one produce negative
discounts, matching the source. DCG permits signed relevance; NDCG requires
nonnegative relevance and normalizes by ideal DCG at the same cutoff. Rows with
zero ideal gain contribute zero NDCG.

By default, every tied score group receives its mean relevance times the sum
of discounts for its ranks, including when the group straddles k. Private
merge sorting takes O(documents log(documents)) time and linear workspace per
row. ignore_ties=true uses individual ranked gains and assumes distinct
predicted scores. If that assumption is violated, native ties use higher
column indices; NumPy's unspecified quicksort tie order can differ. Use the
default averaged ties for equivalent tied rankings.

All four measures are exported through `sklearn_score_ranking`,
`sklearn_metrics` and `sklearn`. Samples must be nonempty, decisions/relevance
finite, and shapes consistent. Optional finite sample weights may be signed
and must have nonzero total for normalized averages. Quiet IEEE composition
preserves overflowing margin/gain behavior under checked execution. Labels
are native integers; string labels, sparse inputs and Array API backends are
unsupported. Top-k saturation returns the source result without a Python
warning.

## Rand clustering indices

`rand_score(y,p)` and `adjusted_rand_score(y,p)` compare two one-dimensional
label vectors of equal length. Each may independently use default/int64
integers, real32/real64, logical, character or `feature_string` labels. Numeric
labels must be finite. Fractional labels are grouped by exact identity;
Python's continuous-label warning is unexposed. Rank-two columns are rejected,
matching these reference functions. Empty vectors and singleton samples return
1. Noise labels such as -1 are ordinary cluster identities.

```fortran
program rand_scores_example
  use sklearn,only:dp,rand_score,adjusted_rand_score
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  integer(int64) :: y(4)
  real(dp) :: p(4)
  y=[huge(1_int64),huge(1_int64),huge(1_int64)-1,huge(1_int64)-1]
  p=[0._dp,.5_dp,0._dp,.5_dp]
  print *,rand_score(y,p)          ! 1/3
  print *,adjusted_rand_score(y,p) ! -1/2
end program
```

The implementation uses compact int64 ordered-pair counts, avoiding a dense
matrix with one row/column per distinct label. Int64 labels retain their exact
identities. Adjusted Rand evaluates products and differences using portable
integer limbs before converting once to binary64, matching Python's wide
integer formula without overflowing int64 intermediates. The denominator and
numerator conversions use round-to-nearest, ties-to-even. The pair-count engine
limits sample counts to less than the largest default integer, so counts fit
int64. Storage is linear in samples and occupied contingency entries; sorting
costs O(n log n). Inputs are unchanged and successful calls preserve IEEE flags
and halting modes. Object/mixed-element labels and alternate array backends are
outside these typed bindings.

## Dispersion-based clustering scores

`calinski_harabasz_score(x,labels)` and `davies_bouldin_score(x,labels)` accept
dense finite real(dp) X and the same typed vector/single-column labels as
silhouette: default/int64 integers, real32/real64, logical, character and
`feature_string`. Numeric labels must be finite; fractional identities are
valid. Between two and n_samples-1 distinct clusters are required, with -1
and other noise labels treated as ordinary identities. Sparse X is unexposed,
matching the reference algorithms' dense input requirement.

```fortran
program cluster_scores_example
  use sklearn,only:dp,calinski_harabasz_score,davies_bouldin_score
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  real(dp) :: x(4,1)
  integer(int64) :: labels(4)
  x(:,1)=[0._dp,1._dp,3._dp,4._dp]
  labels=[huge(1_int64),huge(1_int64),-huge(1_int64),-huge(1_int64)]
  print *,calinski_harabasz_score(x,labels) ! 18
  print *,davies_bouldin_score(x,labels)    ! 1/3
end program
```

Calinski-Harabasz divides between-cluster dispersion by within-cluster
dispersion with the Source degrees-of-freedom factors. Exactly zero within
dispersion returns 1; mathematical overflow/nonfinite results are retained.
Its scalar row-major reduction follows NumPy without materializing a complete
squared-residual matrix. Davies-Bouldin uses the public Euclidean engine for
within-cluster scatter and centroid distances, retaining Source Gram-product
rounding. If all scatter values or all centroid distances are within 1e-8 of
zero, it returns zero. Other exactly zero centroid distances become infinity
before maximum similarity is averaged. Inputs remain unchanged, and successful
calls preserve IEEE flags and halting modes. Python warnings and nonnumeric
X/backends remain outside these bindings.

## Silhouette coefficients

`silhouette_samples(x,labels,metric='euclidean',...)` returns an owned real(dp)
vector. `silhouette_score` returns its mean and additionally accepts optional
`sample_size` and `random_state`. Dense real(dp) features and native CSR are
supported. Labels may be default/int64 integers, real32/real64, logical,
fixed-length character or `feature_string`, as a vector or single column.
Numeric labels must be finite; fractional labels are valid cluster identities.
Int64 labels are grouped without converting to real64. Use `feature_string`
when variable lengths or significant trailing blanks matter. There must be
between two and n_samples-1 distinct labels after sampling. Noise labels such
as -1 count as ordinary clusters.

```fortran
program silhouette_example
  use sklearn,only:dp,silhouette_samples,silhouette_score,csr_matrix,csr_from_arrays
  implicit none
  type(csr_matrix) :: x
  real(dp),allocatable :: values(:)
  integer :: labels(4)=[0,0,1,1]
  x=csr_from_arrays(4,1,[1,2,3,4,5],[1,1,1,1],[0._dp,1._dp,3._dp,4._dp])
  values=silhouette_samples(x,labels,metric='manhattan',working_memory=0._dp)
  print *,values
  print *,silhouette_score(x,labels,sample_size=4,random_state=0)
end program
```

Named metrics follow the public pairwise-distance subset. Optional `p`, `w`,
`v`, `vi`, `squared`, `missing_values`, norm hints and finite-check keywords
are forwarded with their metric-specific restrictions. Data-derived V/VI are
computed once on the selected full input before distance chunks. Supply a
real(dp) row procedure as `metric` for custom distances; it receives two dense
row vectors, materializing CSR rows when needed. `silhouette_metric` is the
public procedure interface. Carry callback parameters in live host/module
context; arbitrary Python keyword dictionaries are unexposed.

`working_memory` is a per-call MiB target adapting sklearn's global setting
(default 1024). Computed distances use vertical blocks with at least one row;
zero or negative targets use one-row blocks. Other workspaces and callback
allocations are additional. As in Source, a full self block symmetrizes
callables and uses SciPy self diagonals; smaller blocks evaluate cross pairs.
Only Euclidean/l2 diagonals are explicitly zeroed across every chunk. This can
make asymmetric callbacks or nonzero-diagonal dissimilarities budget-dependent.

`metric='precomputed'` accepts square dense or CSR distance matrices. Implicit
CSR entries mean zero distances. Raw duplicates are accumulated in stored
order. Diagonals may differ from zero by at most 100*epsilon(real64); stored
negative distances in the evaluated submatrix are rejected. Sparse precomputed reduction stays sparse.
All original X values must be finite even for nan_euclidean or a disabled
inner finite check. Successful calls preserve input arrays and incoming IEEE
flags/halting modes. Source NaN coefficients become zero and infinities become
signed huge values; overflow in their final score mean is retained.

Sampling permutes rows with NumPy RandomState-compatible scalar seeds and
selects both axes for precomputed matrices. sample_size is a positive default
or int64 integer, clipped to n_samples. random_state accepts uint32-range
default/int64 seeds (and logical seeds); omitted seeds use native deterministic
zero. RandomState objects, global NumPy RNG state, Python warnings, n_jobs and
Array API backends are unexposed. Named metric kwargs are retained unchanged
after slicing, matching Source validation of supplied norm hints.

## Additional pairwise distances and kernels

The public `pairwise_distances` generic accepts dense real(dp), native CSR and
mixed inputs. Omit `y` for self distances; an explicitly associated `x,y` pair
also has self semantics. A distinct equal-valued copy has cross semantics.
Declare arguments `target` when relying on explicit alias detection; omitting
`y` is the portable self form. The result is an owned dense matrix.

```fortran
program distances
  use sklearn
  implicit none
  real(dp), target :: x(3,2)
  real(dp), allocatable :: d(:,:)
  type(csr_matrix) :: sparse_x, sparse_result
  x(1,:)=[0._dp,0._dp]
  x(2,:)=[1._dp,0._dp]
  x(3,:)=[0._dp,2._dp]
  d=pairwise_distances(x,metric='minkowski',p=1._dp,w=[2._dp,3._dp])
  print *,d(2,3) ! 8
  sparse_x=csr_from_dense(x)
  d=pairwise_distances(sparse_x,metric='cosine')
  sparse_x=csr_from_dense(d)
  sparse_result=pairwise_distances_csr(sparse_x,metric='precomputed')
end program
```

Dense/CSR combinations support `euclidean`/`l2`, `manhattan`/`cityblock`/`l1`,
`cosine`, `haversine` and row procedures. Euclidean accepts `squared` and
`x_norm_squared`/`y_norm_squared` hints; `nan_euclidean` is dense only and accepts
`squared` and `missing_values` (default NaN). SciPy metric names are dense only:
`sqeuclidean`, `chebyshev`, `minkowski`, `braycurtis`, `canberra`, `correlation`,
`hamming`/`matching`, `dice`, `jaccard`, `rogerstanimoto`, `russellrao`,
`sokalmichener`, `sokalsneath`, `yule`, `seuclidean` and `mahalanobis`.
Boolean metrics convert nonzero values to true before checking finiteness.
Hamming/matching compare numeric values. Deprecated `wminkowski` is rejected
by the pinned SciPy baseline. Minkowski accepts real `p` and an optional
nonnegative feature vector `w`; other SciPy metric weight options are unexposed.

Standardized Euclidean accepts `v(:)` and Mahalanobis accepts `vi(:,:)`.
Omitted parameters are calculated only for self inputs, as in sklearn 1.6.1;
distinct inputs require explicit parameters. Automatic Mahalanobis requires
multiple features and a covariance accepted by pivoted LU. Ill-conditioned
covariance can yield unstable distances or NaNs, dependent on floating-point
rounding; supply a suitable precision matrix for controlled results. Invalid
VI shapes are rejected before any buffer access. SciPy self diagonals are
zero, while distinct-input diagonals are evaluated.

Pass a real(dp) scalar row procedure as `metric` for callable distances.
It receives two dense real(dp) vectors, including materialized CSR rows with
duplicates summed. Carry parameters in host/module context, which must outlive
the call. Self calls evaluate the upper triangle, mirror it, then evaluate
diagonals; cross calls evaluate every pair. Asymmetric procedures therefore
follow sklearn's self-call symmetrization. Negative and nonfinite callback
results are retained. CSR callbacks can require feature-width scratch space.

`ensure_all_finite` accepts logical values or `'allow-nan'`; the deprecated
`force_all_finite` alias is also accepted. Builtin sklearn distances retain
their own finite-input rules. Dense `metric='precomputed'` checks nonnegativity
and returns an owned copy; its width must equal the reference row count.
For CSR precomputed inputs, use `pairwise_distances_csr` for an owned CSR copy
with raw indices, duplicates and explicit zeros retained. Its metric defaults
to `'precomputed'`. The dense generic rejects this case with a diagnostic,
an explicit Fortran return-type adaptation that avoids accidental quadratic
densification. The CSR helper supports optional CSR references or explicit
dense references. No Python warning emission, kwargs dictionary, object dtype,
Array API backend or `n_jobs` control is exposed. Existing estimators retain
their prior internal distance calculations.

`cosine_distances(x, y)`, `haversine_distances(x, y)` and
`laplacian_kernel(x, y, gamma)` return allocatable real(dp) cross matrices
`[size(x,1),size(y,1)]`. Omit y for self measures. Dense real(dp) and canonical
native CSR inputs can be combined. Explicit y is treated as cross data even
when it aliases x; use omitted y for self-diagonal semantics. Cosine distances
are clipped to [0,2]. Zero cross vectors have cosine distance one, while
omitted-y self diagonals are zero. Haversine takes latitude/longitude in
radians, requires exactly two features and returns angular distances; no Earth
radius scaling or antipodal clipping is applied, as in the source.

Laplacian gamma defaults to 1/n_features and must be finite and strictly
positive. `additive_chi2_kernel(x, y)` and `chi2_kernel(x, y, gamma)` accept dense
nonnegative matrices only. Additive chi-squared returns the negative sum of
squared feature differences divided by feature sums, skipping zero sums.
Chi-squared exponentiates this value with gamma, default 1, finite and strictly
positive. Their y arguments are optional for self kernels.

`paired_euclidean_distances(x,y)`, `paired_manhattan_distances(x,y)` and
`paired_cosine_distances(x,y)` return one distance per aligned row. Both
matrices must have the same shape. Dense/CSR combinations are supported.
Paired cosine is half the squared Euclidean distance between normalized rows,
so a zero row paired with a unit row has distance .5. Dense tiny norms below
10*epsilon are left unscaled, while CSR norms only skip exactly zero, preserving
the source's different normalization paths. The same distinction applies to
cosine_distances for mixed representations.

`paired_distances(x,y,metric)` supports dense arrays and metric names
'euclidean'/'l2', 'manhattan'/'cityblock'/'l1', and 'cosine'; the default is
'euclidean'. A Fortran procedure argument can instead compute a scalar real(dp)
distance from two real(dp) row vectors. The dispatcher is dense-only, matching
the baseline's public parameter validation; use the standalone paired functions
for CSR inputs. The three standalone paired functions accept finite raw CSR,
including unsorted indices, duplicate columns and explicit zeros. Sparse
cosine normalizes each stored entry before duplicate sums, retaining the
source distinction from dense/coalesced norms. Subtraction uses the source's
canonical merge or general reverse-first-touch order, followed by row norms
or L1 reduction. Computed infinities and NaNs remain quiet under checked
execution. Results are always rank-one native vectors, including source
one-row sparse L1 scalars and mixed-input column-matrix results.

CSR/CSR paired operations use row-local storage bounded by row entries and
distinct columns, with no feature-width workspace. Mixed paired inputs use
one dense feature row of scratch storage. Inputs retain their original raw
layout and values. Cross-matrix cosine also accepts raw CSR and uses the
dispatcher's stored-entry normalized products without dense feature copies.
It clips 1-similarity to [0,2], forcing self diagonals to zero only when y is
omitted, under the existing native explicit-y identity convention. Laplacian
and haversine adapters still require sorted, unique CSR indices and currently
use dense workspaces. Array API backends remain outside these interfaces.

`nan_euclidean_distances(x, y, squared, missing_values)` accepts dense arrays.
Squared defaults false and missing_values defaults to quiet NaN. A NaN marker
allows NaN entries but rejects infinities. Other real markers require finite
input, including when the marker itself is infinity. Missing coordinates are
excluded and the squared distance is weighted by n_features/observed_overlap;
no overlap returns quiet NaN, including an entirely missing self row. Inputs
are preserved; Python's mutating copy=false option is not exposed.

NaN-aware distances follow the source's norm/dot-product and missing-mask
correction algebra. Large common offsets can cause cancellation, and different
reduction orders can differ numerically from NumPy/BLAS. Four large-offset
fixtures are separately certified against direct observed-coordinate distances
using explicit floating-point roundoff bounds; they do not claim tight source
value parity. All other reference groups use 3e-12 absolute/relative tolerance.
Quiet IEEE composition preserves source arithmetic NaNs/infinities from finite
extreme values under checked execution.

All functions are exported by `sklearn_pairwise_measures`, `sklearn_metrics`
and `sklearn`. Inputs must be nonempty and feature-compatible, and finite
except for the permitted missing-data entries.

## Weighted classification and multilabel summaries

`precision_score(y,p,average,pos_label,sample_weight,labels,zero_division,raw_values)`,
`recall_score`, `f1_score` and `jaccard_score` retain their original leading
arguments and add weights, label selection and undefined-score controls.
`fbeta_score(y,p,beta,average,pos_label,sample_weight,labels,zero_division,raw_values)`
adds general F-beta scoring. All return real(dp) scalars and are exported
through `sklearn_classification_metrics`, `sklearn_metrics` and `sklearn`.

Targets can be integer/logical vectors, dense integer/logical indicator
matrices, canonical CSR indicators, or mixed dense/CSR indicators. One-column
dense matrices use single-output class-label semantics. CSR targets require
at least two columns, sorted unique indices and stored values exactly one,
with no explicit zeros. Dense indicators accept at most two distinct values
per matrix and treat nonzeros as relevant, following the source. CSR counts
use row intersections and per-label accumulation without densifying targets.

Average defaults to 'binary'. Other choices are 'micro', 'macro', 'weighted'
and, for multilabel targets, 'samples'. 'none' adapts Python average=None:
request optional allocatable real(dp) raw_values(:) for the vector; the fixed
scalar return is its macro aggregate. For other averages, raw_values contains
statistics before the selected reduction: one value for binary/micro,
per-label values for macro/weighted and per-row values for samples.

Pos_label defaults to 1 and is used only by binary averaging. Binary averaging
requires at most two observed classes and validates the positive label when
two classes are present. With zero or one observed class, an absent positive
label yields the configured undefined-score result. This corrects the former
scalar implementation's silent zero for an invalid positive label among two
observed classes. Labels can select/reorder/subset classes, include absent
vector classes and repeat entries. Multilabel labels are zero-based column
identifiers in [0,n_labels), rather than Fortran array subscripts.

Zero_division is a real(dp) value: 0 by default, 1, or quiet NaN. Jaccard only
accepts 0 or 1. Default 0 gives the same result as Python's warning mode,
without emitting Python warnings. Precision/recall/F-beta averages ignore NaN
entries. Weighted reductions fall back to an unweighted mean when their
remaining weights sum to zero, matching sklearn's _nanaverage. Jaccard uses
ordinary averaging: zero-sum sample weights or nonzero class-support weights
that cancel to zero are diagnosed; all-zero class supports use uniform
averaging. Signed weights and source-compatible NaN/infinite weight arithmetic
are supported. Shapes must agree; an empty vector is supported, while empty
multilabel matrices are rejected.

Beta must be nonnegative, including positive infinity. Beta=0 returns
precision and beta=infinity returns recall. A finite beta whose square
overflows is diagnosed, matching the baseline's Python-float overflow.
Quiet IEEE composition and NumPy-compatible pairwise reductions preserve
computed infinities/NaNs under checked execution.

`call precision_recall_fscore_support(y,p,precision,recall,fscore,support, &
 beta,labels,pos_label,average,sample_weight,zero_division)` returns allocatable
real(dp) arrays. Average defaults to 'none', so outputs are per label and
support contains weighted true counts. Averaged outputs have length one and
support is unallocated, adapting the source's None support. Beta defaults to 1.

`multilabel_confusion_matrix(y,p,sample_weight,labels,samplewise)` returns an
allocatable real(dp) tensor `[n_selected_labels,2,2]` by default. Entries are
`(class,actual+1,predicted+1)`: TN, FP, FN and TP. Samplewise=true instead uses
the sample index on the first axis and is available only for multilabel input.
Weighted counts can be fractional or signed. String/real-valued class labels,
noncanonical CSR targets and Array API backends are unsupported.

## Bicluster consensus

`value = consensus_score(a_rows,a_columns,b_rows,b_columns,similarity)`
is exported by `sklearn_bicluster_metrics`, `sklearn_metrics` and `sklearn`.
Each input is a dense two-dimensional membership array: biclusters on the
first axis, original data rows or columns on the second. Logical, default
integer, int64 and real(dp) arrays can be mixed. Each array must be finite
and have nonempty axes; each set's row/column arrays must have equal first
dimensions. Numeric arrays are converted to real(dp) before arithmetic;
integer membership masks should use zeros and ones.

The default similarity is Jaccard overlap on the biclusters' Cartesian
products. Corresponding membership widths must agree or have a singleton
axis, following source broadcasting. Two empty biclusters produce an invalid
Jaccard assignment cost and are rejected. A single empty bicluster compared
with nonempty biclusters has zero similarity.

Optional `similarity` is a procedure with interface `bicluster_similarity`:
four real(dp) input vectors `(a_rows,a_columns,b_rows,b_columns)` and a
real(dp) scalar result. Logical masks reach callbacks as zeros and ones.
Callbacks are invoked in first-set then second-set order, once per pair;
they may handle unequal membership widths. Scores may be negative or exceed
one. NaN and positive-infinity scores are invalid; negative infinity marks a
forbidden match, provided a complete matching of the smaller set remains
possible. The callback replaces the default rather than postprocessing it.

An optimal rectangular assignment minimizes `1-similarity`, matching every
member of the smaller set to a distinct member of the larger set. The result
is the sum of selected similarities divided by the larger number of
biclusters. The native Hungarian solver uses O(min(n,m)**2*max(n,m)) time and
O(n*m) score/cost storage. Input arrays are preserved. SciPy is not a runtime
dependency. Python tuples are represented by the four array arguments;
the optional procedure represents sklearn's callable similarity, and omission
represents its `'jaccard'` default.

## Class and sample weight utilities

`compute_class_weight(classes,y,mode,class_weight)` returns an allocatable
real(dp) vector in the requested class order. Classes and targets are default
integer vectors or both logical vectors. `mode` defaults to `'none'`, meaning
uniform weights, and accepts `'balanced'` for
`n_samples / (n_observed_classes * class_count)`. Requested classes must cover
every target label. Balanced mode also requires every requested class to occur
in the target. Unsorted and repeated class selectors are preserved; the
denominator uses the number of distinct observed classes.

Optional `class_weight` is a `class_weight_map`, a storage helper with
allocatable integer `labels(:)` and real(dp) `weights(:)` components. For
example, `class_weight_map([0,1],[1._dp,4._dp])` represents `{0:1,1:4}`.
Keys must be unique and component lengths must agree. Both unallocated or
both empty components represent an empty dictionary. A map replaces uniform
weights; it cannot accompany balanced mode. Missing map keys receive one.
As in the source, unknown keys are accepted when all requested classes are
mapped; with omitted requested classes, the number of mapped requested
entries must equal the dictionary size. This includes the source's repeated
class-selector behavior. Map weights may be negative, zero, NaN or infinite.

`compute_sample_weight(y,mode,class_weight,indices)` returns a real(dp)
vector over all original samples. Integer or logical target vectors accept
a scalar map; target matrices accept a map array with one entry per output.
A one-column matrix uses a one-element map array, adapting the source's
single dictionary. Multioutput targets require balanced mode or explicit
per-output maps, including empty maps for uniform weights. Per-output
factors are multiplied in column order with quiet IEEE handling. This does
not change estimators' own restrictions on valid fit weights.

Optional `indices(:)` selects the data used to estimate balanced frequencies,
with repetitions allowed for bootstrap samples. Positive indices are
one-based; negative indices count from the end (`-1` is the last sample).
Zero and out-of-range indices are invalid. Only balanced mode accepts
indices. The result still covers every original sample; classes absent from
the subsample get zero weight. Empty balanced targets or subsamples are
rejected, matching the baseline. Empty unweighted vectors return empty
weights. A target with zero output columns returns `[1._dp]`, representing
the source's scalar product identity.

The sample utility also accepts `csr_matrix` targets with the matrix map
interface. Implicit zeros, explicit zeros and unsorted duplicate entries are
supported. Duplicate values are summed before labels are determined;
aggregated labels must be finite, integral and within the default integer
range. Fractional stored fragments are allowed if their sum is integral.
A column index uses O(nnz+n_samples+n_outputs) storage and only one dense
target column at a time. Label counting uses merge-sort unique labels and
binary lookup. All inputs are preserved. String, real-valued dense and
int64 target labels are outside this binding. The utilities and map helper
are exported by `sklearn_class_weight` and the `sklearn` facade.

## Public k-means++ initialization

`call kmeans_plusplus(x,n_clusters,centers,indices,sample_weight, &
x_squared_norms,random_state,n_local_trials)` is exported by
`sklearn_kmeans_seeding`, `sklearn_cluster` and `sklearn`. Input `x` is a
nonempty finite real(dp) matrix or `csr_matrix`. Output `centers(:,:)` and
`indices(:)` are allocatable, with shapes `[n_clusters,n_features]` and
`[n_clusters]`; indices are one-based input-row positions. The number of
clusters must be positive and at most the number of samples.

The first center uses probabilities proportional to `sample_weight(:)`
(uniform by default). Later candidates are drawn from the cumulative
weighted squared distance to the nearest selected center. Each iteration
retains the candidate with lowest weighted potential. Optional
`n_local_trials` is positive and defaults to `2+int(log(n_clusters))`;
one trial gives vanilla k-means++. Zero potential can repeat centers,
including input rows with zero weight, following the source.

Optional `x_squared_norms(:)` supplies one finite value per input row.
As in the baseline, supplied values need not be nonnegative or agree with
the actual row norms. Candidate-side norms are still calculated from the
input. Sample weights must be finite and normalize to a valid first-center
probability vector. All-negative weights can therefore be accepted by the
baseline; mixed signs, all-zero weights and overflowing normalization totals
are rejected. These controls affect initialization and do not set an
estimator's fit weights. Computed overflow/underflow and nonfinite potentials
use quiet IEEE composition consistent with source arithmetic.

`random_state` is a nonnegative default integer, defaulting to zero, and
uses the package's local legacy NumPy-compatible generator. The intrinsic
Fortran random state and all inputs are preserved. This binding accepts
real64 arrays and scalar integer seeds; float32 arrays and Python random-state
objects are outside its interface.

CSR inputs may contain explicit zeros and unsorted duplicates. Selected rows
are summed into dense center vectors. Squared row norms follow the source's
stored-entry arithmetic rather than canonicalizing duplicate entries; the
first selected center is densified before its norm is calculated. Only one
center-sized work vector is needed, plus O(n_samples+n_local_trials) work and
the required dense output centers. Candidate distance matrices are processed
one candidate at a time. Public seeds can be passed directly to
`kmeans%fit(x,init_centers=centers)`.

Native seeded results are reproducible. Exact Python index parity is not
claimed for numerical ties: a BLAS matrix-vector product can round identical
candidate distance vectors differently. Reference validation separates exact
seed sequences from certified alternatives. A certificate replays every
source random draw and admits a different seed only when it is among the
source candidates and its complete finite updated-distance vector is exactly
equal to the source-best vector. No tolerance on distinct objectives is used.

## Probability log loss and D2 scoring

`value = log_loss(y,prob,labels,sample_weight,normalize)` is exported by
`sklearn_probability_metrics`, `sklearn_metrics` and `sklearn`. The existing
leading `(y,prob,labels)` arguments are preserved. Targets may be integer or
logical vectors, or dense integer/logical indicator matrices. Probabilities
are real(dp) vectors or matrices. A probability vector or one-column matrix
represents the positive-class probability and is expanded to `[1-p,p]`.
A one-column target matrix is treated as a class vector.

`labels(:)` is an optional integer class list. Classes are sorted and
deduplicated, matching LabelBinarizer, rather than defining probability-column
order from argument order. Without labels, classes are inferred from targets.
At least two fitted classes are required even for single-class observed data.
Unknown targets follow the baseline's LabelBinarizer behavior: binary queries
map unknown labels to the negative class, while multiclass queries produce
all-zero class rows. Dense indicator targets infer classes from their column
count and do not accept a separate vector of labels. Matrices with more than
two distinct integer values are multiclass multioutput and are rejected.
The baseline's nonbinary two-valued indicator coefficients are retained.

Finite predicted values are clipped to `[epsilon(1._dp),1-epsilon(1._dp)]`.
Rows are not renormalized. This corrects the former native row-normalization
behavior; probabilities outside [0,1] and rows whose sums differ from one
follow baseline clipping. Python warning emission is not reproduced.
Indicator loss sums all coefficient-weighted log probabilities in each row.
All-zero indicator rows contribute zero, including the source's reduction
sign convention. `normalize` defaults to true and returns a weighted or
unweighted mean; false returns the corresponding sum. Normalized zero-total
weights are rejected. Signed, zero and nonfinite sample weights follow
source log-loss arithmetic through quiet IEEE composition.

`value = d2_log_loss_score(y,prob,labels,sample_weight)` returns one minus
the ratio of summed model log loss to summed empirical-frequency null loss.
It supports the same probability shapes and integer/logical vector targets.
The null frequencies use original observed classes and weighted counts.
Scores can be negative; no force-finite replacement is applied. One sample
returns NaN before class validation (after prediction/length checks); an empty
prediction array is rejected. For at least two samples, sample weights must
be finite. Zero null loss is rejected, and absent explicit classes can cause
the baseline's null-probability width mismatch. Constant-class behavior with
explicit binary labels follows the baseline's single-column null expansion.

Installed sklearn 1.6.1 with NumPy 2.2.6 rejects multidimensional D2 targets
in its bincount stage; the native matrix overload reproduces that diagnostic
after model-loss validation, while retaining the one-sample NaN result.
Both public sklearn functions reject sparse targets during parameter
validation. Native CSR overloads reproduce that rejection. String labels,
real-valued targets, alternate probability precisions and Array API backends
are outside this binding. All accepted input arrays are preserved.

## Array bootstrap and shuffle

`sample = resample(x,n_samples,replace,random_state,stratify)` and
`sample = shuffle(x,n_samples,random_state)` are exported by
`sklearn_resampling` and the `sklearn` facade. They return allocatable copies
of selected rows. Supported data include real(dp), default integer, int64,
logical and character vectors/matrices, and real64 `csr_matrix` data.
Character outputs preserve their Fortran element length. Data values,
including nonfinite values, are copied without numerical validation.

The scalar integer overload `ids = resample(n_population,...)` returns
one-based selected indices, adapting `resample(arange(n_population))`.
This population overload additionally accepts `rng_state=` with an initialized
`legacy_random_state`: it uses and advances that state, taking precedence over
`random_state`. This supports the full uint32 seed range and stream continuation.
`shuffle(n_population,...)` provides the same index interface without
replacement. A shared index array resamples multiple associated inputs:

```fortran
ids=resample(size(x,1),n_samples=5,random_state=7,stratify=y)
sample_x=x(ids,:)
sample_y=y(ids)
```

`replace` defaults to true. Optional positive `n_samples` defaults to the
original row count; without replacement it cannot exceed that count.
Default empty inputs produce empty outputs; an explicit zero draw count is
rejected. `random_state` is a nonnegative default integer, defaulting to zero,
and uses a local legacy NumPy-compatible generator. Inputs and the intrinsic
Fortran RNG are preserved. Python random-state objects are outside this binding.

Optional `stratify` accepts integer/int64, real(dp), logical or character
vectors and matrices. Floating strata must be finite. Vector categories use
numeric or character sorting. Matrix rows are joined into text categories,
following the source's lexical ordering, including one-column matrices.
Integer signs, Boolean words, shortest round-trip float64 formatting and
scientific-notation thresholds are preserved. Character strata retain their
Fortran padding. Proportional class allocations use the source approximate
mode and randomized remainder ties, followed by per-class sampling and a
final permutation. Rare and single-member classes are allowed.

The baseline does not check stratification length against input length.
This implementation follows its selected-index behavior: shorter strata can
sample a prefix of the data, while class overdraw and selected indices beyond
the data are rejected. Empty stratification and empty stratified results are
rejected. Sparse stratification is rejected by the baseline's check_array
despite appearing in its parameter annotation; the native guard matches.

CSR outputs preserve selected rows' stored order, explicit zeros and duplicate
entries, without densifying, sorting or combining them. Index and stored-count
limits follow the package CSR type. Dense matrices can have zero columns.
Population sampling uses O(n_samples) workspace with replacement; permutations
use O(n_population), and stratified grouping uses O(n_strata log n_strata)
sorting plus row-key storage for matrix strata. The index overload represents
Python's multiple-array use; data overloads accept one array per call.

Float-key round-trip checks also test adjacent decimal candidates at
asymmetric binary rounding intervals. They use standard C `strtod` through
ISO_C_BINDING in the default C numeric locale, avoiding an extended
intermediate in Fortran formatted input. This adds no package dependency.

## Weighted regression forests

`random_forest_regressor` and `extra_trees_regressor` accept optional
`sample_weight` in `fit` and `score`. Both support `criterion='squared_error'`
(default), `'friedman_mse'`, `'poisson'` and `'absolute_error'`, plus
`min_impurity_decrease`.
`apply(x)` returns one-based leaf indices with shape `(n_queries,n_estimators)`;
`n_features_in_` records the fitted input width. Component trees remain
accessible through `estimators_`.

Regression forests now draw component seeds using NumPy's legacy RandomState
contract. Bootstraps draw row indices with replacement and multiply training
weights by their counts, preserving the full training matrix and counting
unique nonzero-weight rows for leaf-size limits. The intrinsic Fortran RNG
is unchanged. This corrects the former native-RNG/duplicated-row behavior,
and changes seeded regression-forest predictions to their sklearn counterparts.
Random-forest `max_samples=0` means all training rows per bootstrap draw;
a positive integer selects a bootstrap sample count no larger than the input.
Nonzero max_samples requires bootstrap. ExtraTrees defaults to non-bootstrap
fitting; call `set_bootstrap(.true.)` to enable bootstrap explicitly.

Only trees with more than one node contribute to forest impurity importance,
matching sklearn. All-stump forests return zero importances. Signed/zero
weights retain source NaN/Inf prediction behavior; score requires finite
predictions/targets and a nonzero score-weight sum. Fitting weights and their
bootstrap-multiplied values must be finite. Dense training features may contain
NaNs for squared-error, Friedman-MSE and Poisson criteria. Component trees learn
missing-value routing under their bootstrap weights; fitting, OOB prediction,
scalar/multioutput targets and warm growth retain that routing. Absolute-error
models require finite training/query features. No-growth warm fits still
validate current input features and criterion. The component tree's pinned
missing-mask and partition behavior applies to the full training matrix,
including zero-weight rows. Sparse inputs remain outside this interface.
Monotonic controls are described below. Matrix targets and OOB scores are supported
as described under joint regression forests above.

Parameter search accepts regression-forest `criterion`, `max_samples` and
`min_impurity_decrease` alongside existing size/seed controls, and forwards
fit weights. SelectFromModel also forwards regression-forest fit weights.

## Absolute-error regression trees

Set `criterion='absolute_error'` on decision_tree_regressor,
extra_tree_regressor, random_forest_regressor or extra_trees_regressor.
Leaves predict the source weighted-median convention rather than a mean.
The split proxy and node impurity use weighted absolute deviations, with
the existing depth, leaf, split, feature and min_impurity_decrease controls.
Fit weights, search grids and forest bootstrap multiplicities are supported.

The internal median queues follow sklearn 1.6.1's insertion, removal,
forward/reverse updates and reset order. They retain initialized removed
records that the source accesses during subsequent updates. This preserves
source node impurities and importance values in addition to predictions.
Queries containing NaNs are rejected for this criterion, including apply.
Training NaNs remain unsupported. Source median averaging can overflow for
very large finite targets; quiet IEEE composition preserves Inf/NaN results
and normalizes importance without triggering floating-point traps.

When no fitting row has a nonzero effective weight, sklearn's median getter
reads invalid storage. The Fortran implementation instead returns a quiet
NaN leaf, zero active-row count and NaN impurity. A forest containing such
a tree returns NaN predictions; its importance excludes stump trees and is
zero if all trees are stumps. Those outcomes are explicit safety identities,
not claims of equivalence with an invalid source memory read. Accesses
outside initialized median storage also yield quiet NaN.

## Weighted classification forests

`random_forest_classifier` and `extra_trees_classifier` now fit with optional
`sample_weight`. Both accept criterion='gini' (default), 'entropy' or
'log_loss', plus min_impurity_decrease. `predict_proba`, `predict_log_proba`,
`predict`, `apply` and weighted `score` are available. `apply` returns
one-based leaves with shape (n_queries,n_estimators). Learned attributes
include classes_, n_classes_, n_features_in_, estimators_ and
feature_importances_.

Set class_weight='none', 'balanced' or 'balanced_subsample'. Balanced factors
use label frequencies before applying sample weights, following sklearn 1.6.1.
Balanced-subsample factors use each random-forest bootstrap's label counts;
without bootstrap the preset is equivalent to balanced. To supply a dictionary,
allocate class_weight_values and assign a class_weight_map with original
integer label keys and real64 factors. Leave class_weight='none' when using
the map. Missing map labels receive factor one when the source dictionary
contract permits it; an omitted class combined with an unknown key is rejected.

Tree seeds follow the NumPy legacy RandomState contract. Bootstrap row counts
multiply fitting weights while the full training matrix and class space are
preserved. The intrinsic Fortran RNG is unchanged. Random-forest max_samples=0
means all training rows per draw; a positive integer selects a smaller count.
Nonzero max_samples requires bootstrap. ExtraTrees defaults to non-bootstrap
behavior; use `set_bootstrap(.true.)` to enable it explicitly. max_features=0 selects floor(sqrt(n_features)), with
a minimum of one; a positive integer selects an explicit feature count.

Forest classes_ retains the original sorted integer labels. Component tree
classes_ now contains zero-based encoded class indices, matching sklearn
forest storage. This changes the former native component-label representation
and seeded classifier-forest results. Forest probabilities and predictions
map through the original class space even when a bootstrap omits a class.
Signed or zero weights preserve source nonfinite probabilities; prediction
uses NumPy-compatible argmax, including the first NaN. Log probabilities
preserve negative infinities for zero probability and quiet NaNs for negative
probability. All-stump forests have zero importance. Fitting and effective
class/bootstrap-multiplied weights must be finite. Score weights need nonzero
total mass.

Dense training and query features may contain NaNs for all three classifier
criteria, in both random forests and ExtraTrees. Learned component routing
supports scalar/multioutput targets, class and sample weights, bootstrap/OOB,
warm growth and refits. No-growth warm fits validate input features as well.
The pinned tree missing-mask, NaN-threshold and decision-path behavior described
above also applies here. Sparse input remains outside the forest interface.
Joint targets, warm starts and OOB
estimates are described under joint classification forests above.
Parameter search accepts criterion, class_weight,
max_samples and min_impurity_decrease, and forwards fitting weights.
SelectFromModel also forwards classification-forest fitting weights.

### Monotonic random forests and ExtraTrees

All four forest types accept allocated integer `monotonic_cst(:)` with the
standalone tree direction convention: 1 increases, -1 decreases, 0 leaves a
feature unconstrained, and an unallocated vector means source None. Scalar
regression and binary classification support all existing criteria, bootstrap,
OOB, class/sample weights, leaf budgets and pruning. The forest passes controls
to newly fitted components; warm prefixes retain their original controls.
Changing directions affects new trees only. No-growth warm fits do not validate
the constraint shape/values and do not trigger the component's univariate/binary
restrictions on existing multioutput models, matching the reference's
component-fit validation timing. Existing forest shape checks still apply.

The installed sklearn 1.6.1 forest path accepts NaN training features with
constraints for supported criteria, using its outer-computed missing mask;
standalone constrained fitting still rejects NaNs. Absolute-error forests
require finite training data. Source best splitting bypasses its monotonic
candidate check for missing-only splits; source bound-clipping priority is
retained even when such splits create inverted bounds.

Public query validation follows the first fitted component's missing-value
support, including its criterion and allocated constraint state. It therefore
can differ from current forest controls after warm growth. OOB evaluation and
already validated component queries bypass per-tree validation. These rules
apply to predict/probabilities, apply and decision paths, including mixed warm
prefixes and all-zero allocated vectors. The documented single-class and
empty-median tree safety contracts also apply to components.

## Cost-complexity pruning

DecisionTree/ExtraTree classifiers and regressors accept ccp_alpha, a finite
nonnegative real64 value defaulting to zero. Zero preserves the grown tree,
including zero-gain splits. A positive value applies sklearn 1.6.1's minimal
cost-complexity pruning: links with effective alpha at most the requested
value are pruned, preserving source first-node ordering at ties. Remaining
nodes are rebuilt in preorder, leaf indices change accordingly, and feature
importances are recomputed from the pruned tree.

`path = model%cost_complexity_pruning_path(x,y,sample_weight)` returns a
`tree_pruning_path` with allocatable real64 ccp_alphas and impurities arrays.
The first entry has alpha zero and the risk of the fully grown leaves. Later
entries record each weakest-link step through the root-only tree. The method
refits a dynamic clone with alpha zero and preserves both fitted and unfitted
caller state. Classification targets are integer vectors; regression targets
are real64 vectors. The helper type is exported by sklearn_tree and sklearn.

Random-forest and ExtraTrees classifiers/regressors also accept ccp_alpha and
forward it to each component, with existing weights, class weights, bootstraps
and criterion controls. Parameter search accepts ccp_alpha on both standalone
tree and forest families. Forests do not expose a single pruning path.

Risks follow the source operation order (node mass times impurity divided by
root mass), with source ancestor accumulation and incremental updates. Quiet
IEEE operations preserve defined NaN/Inf outcomes. A path with no comparable
weakest link is rejected rather than using the source's uninitialized node
index in that undefined case. Existing criterion and input limits still apply.

## Sparse tree decision paths and minimum weighted leaves

Standalone CART/ExtraTree classifiers/regressors expose decision_path(x),
returning a real64 csr_matrix indicator of shape (n_queries,n_nodes).
Each row stores all visited nodes, including the root and terminal leaf,
in traversal order. indptr and indices follow the package's one-based CSR
convention; stored data are ones. Pruned models use the rebuilt node indices.

Random-forest/ExtraTrees classifiers/regressors expose
`indicator = model%decision_path(x,n_nodes_ptr)`. The optional allocatable
integer output has n_estimators+1 entries and stores zero-based cumulative
column offsets, matching sklearn and the existing tree-embedding convention.
The indicator horizontally concatenates component paths in estimator order.
No dense sample-by-node matrix is constructed. Stored-count and column limits
are checked before allocation using int64 totals.

The installed sklearn 1.6.1 dense decision-path kernel sends NaNs right with
its direct <= comparison. This can differ from apply/predict, which follow
the learned missing-value route. Native indicators preserve that distinction.
Absolute-error query NaNs remain rejected; infinity, feature-count and
float32-range checks are shared with apply.

All eight tree/forest variants accept min_weight_fraction_leaf in [0,0.5],
finite, default zero. Candidate children must each carry at least this
fraction of total effective training weight. Forest totals include bootstrap
counts and applicable class factors. The minimum uses source NumPy pairwise
summation, separately from splitter accumulation, preserving source rounding
at constraints. Pruning paths, component fits and parameter search forward
the control. Existing sparse-input/training-NaN and other estimator limits
are unchanged.

## Best-first trees and leaf budgets

All four standalone CART/ExtraTree models and four random-forest/ExtraTrees
models accept integer `max_leaf_nodes`. Zero (default) represents sklearn's
`None` and retains depth-first growth. Values of at least two enable best-first
growth; one and negative values are rejected. Each tree has at most the
requested number of leaves, subject to its other stopping constraints.

Best-first growth expands the available split with greatest impurity improvement.
The frontier follows sklearn 1.6.1's heap comparison, including tied priorities
and zero-improvement leaf records. Feature-constant discovery restarts for each
candidate node. Child nodes are created together when their parent expands, so
unpruned node indices follow creation order rather than depth-first preorder.
`apply`, CSR `decision_path`, importance and pruning use those indices correctly.
Positive `ccp_alpha` still prunes afterward and rebuilds preorder storage.

Forests forward the budget independently to each component; weighted fits,
class weights, bootstrap multiplicities, supported criteria, feature sampling
and minimum weighted leaf fractions compose with it. Parameter search accepts
`max_leaf_nodes` for tree and forest families. Existing estimator API limits
remain. See [the example](../example/best_first_trees.f90).

## NumPy-compatible seeded random projections

GaussianRandomProjection and SparseRandomProjection now draw their component
matrices with the existing scalar-seeded NumPy RandomState implementation.
Gaussian draws follow row-major normal generation and source scaling. Sparse
projections draw row counts with the shared legacy binomial inversion/BTPE
kernel, select positions with sklearn's tracking/permutation/reservoir rule,
and draw signs after all positions. Density one uses the source dense sign
branch. Finite positive eps and finite density are validated; nonnegative
native integer seeds are supported. These fits preserve Fortran's intrinsic
RNG state. `n_features_in_` records fitted input width.

This changes seeded matrices from earlier native releases to match sklearn
1.6.1. Storage and outputs remain dense real64; inverse components retain the
native SVD backend. Refit clears the inverse cache when caching is disabled.
See [the seeded example](../example/seeded_projections.f90). The binomial
kernel was moved unchanged from bicluster generation into a shared internal
module. No new public type, dependency or extension algorithm was added.

## CSR inputs and sparse projection outputs

Both GaussianRandomProjection and SparseRandomProjection accept csr_matrix
inputs to fit, fit_transform, transform and inverse_transform. Fitting checks
the CSR structure and finite stored values, then uses its shape directly;
training data are never expanded to dense storage. Component matrices and
learned dimensions are identical to a dense fit with the same shape and seed.
Queries and latent inputs multiply stored entries directly against components
or their native SVD pseudoinverse. Duplicate columns, unsorted indices,
explicit zeros and empty rows are supported. Inputs must have nonempty shapes,
finite stored values, and matching feature/latent widths. Inputs are preserved.

Existing transform and fit_transform bindings return dense real64 matrices
for either input representation. For statically typed CSR results, the sparse
projection type additionally provides `transform_sparse(x)` and
`fit_transform_sparse(x)`, both taking CSR input and returning csr_matrix.
These correspond to the sparse-output projection values, with canonical
one-based CSR storage: sorted columns, omitted exact zeros and retained
nonfinite derived values. Density one also permits explicit CSR conversion of
its logically dense projection. Method choice expresses output storage instead
of Python's runtime dense_output switch. Inverse transforms always return dense
matrices. By default, components remain stored densely, including for SparseRandomProjection.
Sparse component generation retains only sampled column indices, rather than a
feature-by-component integer workspace. Its low-density tracking sampler uses
hash-set membership and preserves the seeded scikit-learn draw sequence.

Set `store_sparse_components=.true.` on a sparse_random_projection before
fitting to retain the projection in `components_csr_`, with shape
`n_components_` by `n_features_in_`. This is a native storage adapter, not an
additional algorithm or sklearn constructor parameter. The default preserves
the existing `components_` real-array interface. CSR storage leaves that array
unallocated, retains sampled columns in source order with one-based pointers
and indices, and supports all existing dense/CSR fit, transform, fit_transform
and inverse_transform bindings. Explicit CSR output methods also use it
directly. Changing the storage option takes effect on the next fit; a successful
refit clears the old component representation and inverse cache.

```fortran
type(sparse_random_projection) :: projection
projection%n_components=100
projection%store_sparse_components=.true.
call projection%fit(x)                 ! x may be dense or CSR
z=projection%transform(x)               ! dense projected values
sparse_z=projection%transform_sparse(csr_x) ! CSR input and output
```

Sparse fitting and forward transforms do not materialize the feature-by-component
matrix. CSR forward multiplication uses O(n_features + component_nnz) auxiliary
storage plus its requested output. Dense input products traverse stored component
columns in their original sampled order. Inverse construction, including
`compute_inverse_components=.true.`, materializes dense components and uses the
existing dense SVD backend. Cached inverse application remains dense as in sklearn.
Density one may also be explicitly stored in CSR, though it has no sparsity benefit.

CSR output uses sparse component-column products and a single projected-row
workspace in two passes; it never allocates the full sample-by-component dense
array. Stored-count/index limits follow the package's native integer CSR
contract. The inverse backend and existing parameter/seed contracts remain.
See [the example](../example/csr_projections.f90). No new public algorithm,
project extension or dependency was introduced.

## Source-seeded dense and CSR RBF features

RBFSampler uses the existing scalar-seeded NumPy RandomState stream for its
row-major normal weights and subsequent uniform offsets. Nonnegative native
integer seeds are supported. Fits preserve the intrinsic Fortran RNG and
record n_features_in_. Existing native seeded matrices change to match sklearn
1.6.1. Other kernel-map generators retain their existing random-stream contracts.

fit, fit_transform and transform accept dense real64 matrices or csr_matrix.
CSR arrays are validated, with finite stored values, nonempty shape and matching
query width. Implicit zeros, explicit zeros, empty rows and unsorted duplicates
are supported; no dense training/query copy is made. Outputs are dense Fourier
features. Numeric gamma is finite and nonnegative. gamma_scale=true selects
sklearn's scale rule: centered population variance for dense input, E[X^2]-E[X]^2
for CSR, with the source zero-variance fallback. CSR duplicate coalescing is
used for squared values; the original stored-entry mean is retained. Native
quiet IEEE operations preserve defined derived NaN/Inf behavior.

Changing n_components after fitting changes transform normalization as in the
source, while learned weight/offset arrays retain their fitted shapes. Other
fit controls take effect on refit. Refit repeats the scalar-seeded stream.
The native numerical/CSR index limits remain. See
[the example](../example/seeded_rbf_features.f90). No new dependency or public
extension algorithm was added.

Large finite dense RBF phases use explicit Fortran ieee_fma accumulation to
preserve the reference phase under compiler optimization. Small bounded
phases retain MATMUL; nonfinite phases use the quiet-IEEE path. This requires
a compiler implementing the standard IEEE fused multiply-add intrinsic.

## Source-seeded skewed chi-square features

SkewedChi2Sampler now draws its row-major uniforms and subsequent phase offsets
with the existing NumPy-compatible scalar-seeded stream. The inverse sech CDF
follows sklearn 1.6.1 operation order, including its zero endpoint. Fits validate
finite dense data, positive n_components and nonnegative native integer seeds;
training values need not satisfy the shifted transform domain when calling fit
alone. Fitting preserves the intrinsic Fortran RNG. Earlier native seeded
weights change to match the source.

Transform checks X > -skewedness and uses the source rounded X+skewedness before
log, rather than a stabilized positive log-sum. Finite input additions can thus
produce infinity; quiet logarithm, dot and phase composition preserve the
source's defined NaN/Inf outcomes without checked floating-point traps. The
dense Fourier dot helper is shared with RBFSampler, including its fused finite
large-phase path. No sparse input is added: sklearn's skewed sampler is dense.
Native finite skewedness and positive component controls remain required.

As in source, changing positive n_components after fitting changes feature
normalization while learned array shapes remain fixed; changing finite
skewedness changes the query log shift. Refit repeats the configured seeded
stream. See [the example](../example/seeded_skewed_features.f90). No dependency,
public type or extension algorithm was added.

## Source-seeded Nystroem kernels and full SVD

Nystroem now samples landmark rows with the existing NumPy-compatible scalar
RandomState permutation and records n_features_in_. Requested counts above the
sample count are capped, without a Python warning. Dense real64 and CSR inputs
are supported, as detailed below. Landmark indices are one-based.

Built-in kernels are rbf, linear, poly/polynomial, cosine, laplacian, sigmoid,
chi2 and additive_chi2. Numeric gamma is finite and nonnegative; -1 represents
None and resolves to the kernel default (chi2 uses 1, most others 1/n_features).
coef0 may be any finite real, including negative values; integer degree must be
at least one. Kernel parameters are live at transform time, as in source;
landmarks and normalization retain fitted state until refit.

Normalization follows U*diag(1/sqrt(max(S,1e-12)))*V^T from a complete native
Jacobi SVD, adapted with MIT attribution from SciFort. Indefinite and
nonsymmetric basis matrices are accepted. Null directions are completed rather
than dropped; small nonzero singular values are preserved before the absolute
source floor. Singular SVD null bases can differ from SciPy/LAPACK, so feature
coordinates and normalization need not match elementwise in those cases;
normalization Gram and realized kernel Gram identities are verified explicitly.

For kernel='callable', associate kernel_callback with a real64 function of two
rank-one feature arrays; the nystroem_kernel abstract interface describes it.
Closure state can provide parameters instead of a Python kernel_params dict.
For callable or precomputed kernels, gamma/degree/coef0 must retain the native
unused defaults -1/3/1, corresponding to source None parameters. Callback basis
construction follows source upper-triangle mirroring; queries use the full
ordered Cartesian product. Callbacks must depend only on argument values:
native invocation order is not guaranteed to match Python.

With kernel='precomputed', behavior follows sklearn 1.6.1: source basis selection
permutes rows, not columns, and requires its resulting basis to be square.
Consequently the fit only accepts counts at least n_samples on square input;
smaller landmark counts are rejected as in the source. Query width matches the
original fitted width. No implicit column reordering is introduced.

The old negative-coef0 invalid case was replaced by zero degree in the existing
registry. Source-valid negative offsets now fit. No public estimator type or
extension algorithm was added. SciFort code is included as an attributed native
helper, without adding an fpm dependency. See
[the example](../example/nystroem_kernels.f90).

## Additive chi-square CSR feature maps

AdditiveChi2Sampler accepts dense real64 matrices or csr_matrix in fit,
transform and fit_transform. Dense inputs return dense arrays; CSR inputs
return CSR features. Transform remains stateless when called before fit and
then accepts changing feature widths. After fit, feature width is checked.
The live sample_steps/sample_interval controls determine query maps, with the
same default interval rules and validation as the source.

Output columns concatenate sqrt components, then cosine/sine blocks for each
harmonic. CSR output horizontally stacks the original row segments, preserving
unsorted columns, duplicate entries and explicitly stored zeros. It neither
coalesces duplicates nor removes stored zeros. Each stored input entry produces
2*sample_steps-1 stored output entries. Empty rows and implicit zeros stay empty.
No sample-by-feature dense input or output copy is made.

Source intermediate operation order is now used for both representations.
Quiet products, division, square root, cosh and phase handling preserve defined
NaN/Inf results without checked traps. In particular, explicitly stored CSR
zeros have NaN harmonic entries because log(0) enters the phase; dense zeros
are masked by the source and remain zero. Zero interval and extreme finite
inputs can also have nonfinite source intermediates. This corrects the earlier
native stabilized dense formula and early zero-interval shortcut.

Input data and controls remain finite/nonnegative within the documented
sentinel convention (-1 interval represents None). CSR structural and native
integer width/stored-count bounds are checked before allocation. Native output
limits are identified separately from source validation in the reference
registry. See [the example](../example/additive_csr_features.f90). No public
estimator type, dependency or extension algorithm was added.

## Nystroem CSR inputs

All three methods accept csr_matrix, and transform accepts either query
representation regardless of fitted representation. Outputs are dense real64.
CSR fits allocate components_csr_ and deallocate components_; dense fits do
the reverse. The owned CSR basis preserves raw selected rows except that
Laplacian evaluation canonicalizes it. Transform has intent(inout) so live
kernel changes retain that fitted state. Caller inputs remain unchanged.

```fortran
use sklearn, only: dp, nystroem
use sklearn_sparse, only: csr_matrix, csr_from_dense
type(nystroem) :: model
type(csr_matrix) :: sparse_x
real(dp), allocatable :: x(:,:), z(:,:)
! Populate x, or construct sparse_x directly from one-based CSR arrays.
sparse_x = csr_from_dense(x)
model%n_components = 3
z = model%fit_transform(sparse_x)
z = model%transform(x)  ! Dense query against CSR landmarks.
```

The supported sparse kernels are rbf, linear, poly/polynomial, cosine,
laplacian, sigmoid and typed callbacks. Callbacks receive temporary dense
feature rows. chi2/additive_chi2 require dense inputs as in sklearn. CSR
precomputed fit/query is explicitly rejected: source fitting rejects sparse
SVD input, while source sparse queries after a dense precomputed fit return
object arrays outside this numeric API. Canonicalization and duplicate/tiny
norm details are documented in COVERAGE.md.

## PolynomialCountSketch CSR inputs

fit, transform and fit_transform now overload dense real64 arrays and
csr_matrix. Transform returns dense arrays for either representation. Fitting
only records feature width and seeded hashes; neither fit nor transform makes
a dense copy of the full CSR input. A stable CSR copy preserves source feature
order while grouping duplicates. Scaling and sign multiplication precede
duplicate summation, which can differ from scaling a pre-densified row.

```fortran
use sklearn, only: dp, polynomial_count_sketch
use sklearn_sparse, only: csr_matrix, csr_from_arrays
type(polynomial_count_sketch) :: model
type(csr_matrix) :: x
real(dp), allocatable :: z(:,:)
x=csr_from_arrays(2,3,[1,3,4],[1,3,2],[1._dp,2._dp,-1._dp])
model%degree=3;model%n_components=17;model%random_state=42
z=model%fit_transform(x)
```

The existing positive integer controls, finite nonnegative gamma and finite
coef0 guards apply to both representations. Transform uses live controls with
fitted hashes: degree cannot exceed fitted rows, constant-column presence must
match the fitted hash width, and hash buckets must fit the current component
count. n_features_out_ remains the fitted count. Negative coef0 maps to NaNs as
in source. Overflowing finite input maps can contain NaNs or signed infinities;
the Fourier boundary restores invalid/divide-by-zero/overflow exception flags
and halting modes. Source nonfinite results depend on NumPy/SciPy arithmetic
and FFT dispatch; tested lengths and the installed reference versions are
recorded in COVERAGE.md. See [the CSR example](../example/polynomial_csr_features.f90).

## MaxAbsScaler streaming and sparse inputs

maxabs_scaler retains its preprocessing/facade imports and is also available
from sklearn_maxabs_scaling. fit, partial_fit, fit_transform, transform and
inverse_transform accept dense real64 matrices or native csr_matrix. CSR maps
return CSR; dense maps return dense arrays. The learned max_abs_ and scale_
vectors, n_features_in_ and int64 n_samples_seen_ are public. fit resets state;
partial_fit combines batch maxima and sample counts, enforcing feature width.
NaNs are allowed, infinities rejected, and source all-NaN streaming propagation
is preserved. A full fit clears that history.

```fortran
use sklearn, only: dp, maxabs_scaler, maxabs_scale
use sklearn_sparse, only: csr_matrix, csr_from_arrays
type(maxabs_scaler) :: scaler
type(csr_matrix) :: x, z
x=csr_from_arrays(2,3,[1,3,4],[1,3,2],[2._dp,-4._dp,1._dp])
call scaler%partial_fit(x)
z=scaler%transform(x)
z=maxabs_scale(x,axis=1)
```

The free function also accepts dense matrices and rank-one vectors; axis
is zero by default and accepts zero or one. Scalar seeds are irrelevant;
the intrinsic RNG is unchanged. Caller inputs are preserved. Sparse fitting
coalesces an owned copy; ordinary maps preserve raw storage, while free row
scaling returns canonical CSR storage. Dense inverse supports a length-one
learned scale against wider input, as source in-place broadcasting permits;
sparse inverse requires equal width. Empty shapes, infinite input and invalid
axis/width/CSR structures fail explicitly. See [the example](../example/maxabs_streaming.f90).

## MinMaxScaler streaming and free maps

minmax_scaler remains available from preprocessing/the main facade and is also
exported by sklearn_minmax_scaling. Dense fit, partial_fit, fit_transform,
transform and inverse_transform accept NaNs and reject infinite input. The
public data_min_, data_max_, data_range_, scale_, min_, n_features_in_ and int64
n_samples_seen_ describe fitted state. Full fit resets state; partial_fit checks
width and combines extrema/counts. Source all-NaN incremental propagation is
retained. Sparse input is unsupported by both the source class and this API.

```fortran
use sklearn, only: dp, minmax_scaler, minmax_scale
type(minmax_scaler) :: model
real(dp), allocatable :: x(:,:), batch(:,:), z(:,:)
! Populate nonempty x and batch with equal feature widths.
call model%partial_fit(x)
call model%partial_fit(batch)
model%clip=.true.
z=model%transform(x)
z=minmax_scale(x,feature_min=-1._dp,feature_max=1._dp,axis=1)
```

The free function also accepts rank-one vectors; its default axis is zero and
default endpoints are zero and one. Fit endpoints must be ordered unless NaN,
matching source acceptance of NaN/infinite endpoints. Floating overflow results
are preserved quietly. Transform uses cached scale/offset and live clip and
feature_min/feature_max controls, including source post-fit reversed bounds.
Inverse applies source in-place broadcasting rules: a scalar learned scale can
act on wider data; a one-column input cannot expand to multiple fitted columns.
Inputs and intrinsic RNG are unchanged. See
[the streaming example](../example/minmax_streaming.f90).

## RobustScaler sparse inputs and optional statistics

robust_scaler remains available through preprocessing/the facade, with its
focused implementation in sklearn_robust_scaling. Dense/CSR fit, fit_transform,
transform and inverse_transform support NaNs and reject infinite input. Public
n_features_in_ records fitted width. center_ is unallocated when with_centering
is false, and scale_ is unallocated when with_scaling is false, matching None.
Fit quantiles satisfy 0 <= quantile_low <= quantile_high <= 100; equal endpoints
are accepted. unit_variance defaults false and applies the source normal-IQR
adjustment. Query flags are live; enabling a statistic absent at fit fails
explicitly on paths that require it. No partial_fit exists in the source class.

```fortran
use sklearn, only: dp, robust_scaler, robust_scale
use sklearn_sparse, only: csr_matrix, csr_from_arrays
type(robust_scaler) :: model
type(csr_matrix) :: x, z
x=csr_from_arrays(5,3,[1,3,4,5,5,5],[1,3,2,1],[1._dp,10._dp,2._dp,3._dp])
model%with_centering=.false.
model%unit_variance=.true.
z=model%fit_transform(x)
z=robust_scale(x,with_centering=.false.,axis=1)
```

The free function supports vectors/matrices/CSR, axis zero by default, and the
same centering/scaling, quantile_low/quantile_high and unit_variance controls.
Sparse fit requires centering false. Sparse queries ignore centering as source
while scaling raw stored entries by reciprocal scale. Sparse quantiles retain
source raw stored-entry counts and implicit-zero padding; excess raw counts
raise an explicit error. Inputs and the intrinsic RNG are unchanged, and no
full sparse-input densification occurs. Nullable fitted metadata is supported
through Pipeline/FrozenEstimator adapters. Inverse broadcast and numeric/median
dispatch details are recorded in COVERAGE.md. See
[the example](../example/robust_kernel_inputs.f90).

## StandardScaler weighted streaming and CSR inputs

`standard_scaler` remains re-exported by `sklearn_preprocessing` and `sklearn`.
Dense and CSR `fit`, `partial_fit`, and `fit_transform` accept optional real64
`sample_weight` vectors or scalar weights. Negative and zero weights follow
source behavior. Vector weights must be finite; scalar weights retain source
IEEE behavior; the CSR branch with `with_std=.false.` revalidates the expanded
scalar and rejects nonfinite values. NaNs are missing observations; infinite
input values are rejected.
CSR fitting requires `with_mean=.false.` and processes stored entries directly,
including duplicates, explicit zeros and missing entries, without densification.
Transforms and inverse transforms return owned dense/CSR results.

`mean_`, `var_`, and `scale_` are unallocated when the corresponding source
attribute is None. `n_features_in_` records fitted width. `n_samples_seen_` is
always a real64 vector of per-feature counts or weight sums. The logical fields
`sample_count_scalar_` and `sample_count_real_` describe the source count's
scalar/vector shape and integer/float dtype. Integer counts above 2**53 cannot
be represented exactly by this real64 adaptation. Refit resets all learned state.
The source cast of a previous scalar weighted count on an unweighted update is
retained, including fractional truncation. Dense no-op counts ignore weights;
CSR no-op counts use them. All-missing and zero-mass batches retain source
NaN behavior rather than substituting repaired statistics.

Dense query methods honor live `with_mean`/`with_std`. CSR methods always
reject centering and use the cached scale whenever it exists, including after
`with_std` is disabled. Dense inverse supports the source's width-one learned
statistic broadcasting. Frozen fitted-state detection uses fitted width so a
scaler with both operations disabled remains usable. Existing dense composition
adapters continue to dispatch this type; CSR composition and metadata routing
are outside this change. See [the example](../example/standard_streaming.f90).

## Free standard scaling on matrices, vectors and CSR

`scale(x, axis=0, with_mean=.true., with_std=.true.)` is exported by
`sklearn_standard_scaling`, `sklearn_preprocessing` and `sklearn`. It translates
`sklearn.preprocessing.scale`, independently of StandardScaler fitting. Dense
matrices accept axis 0 (columns) or 1 (rows); vectors accept only axis 0, matching
the source's rank-one restriction. NaNs are missing observations and are retained
in mapped data. Empty inputs and infinity are rejected even when both operations
are disabled. Every overload returns an owned result and preserves its caller.
Python's optional in-place `copy=False` behavior is not exposed. If a caller
uses a local variable named `scale`, it can import the function under another
name, for example `use sklearn, only: standardize => scale`.

Dense maps use NumPy-style population nanstd and the source's two global
centering corrections. Optional logical outputs `centering_corrected` and
`scaling_corrected` report whether each correction was applied; these correspond
to the source's two numerical-issue UserWarnings. Native code does not emit
Python warnings. A missing feature can trigger a correction for the entire
matrix, including its finite features. Matrix near-zero handling replaces a
standard deviation below 10*epsilon with one, whereas vector scalar statistics
replace only exact zero.

CSR input requires `with_mean=.false.` and axis 0, including no-op calls. Source
Python converts to CSC; the native overload retains owned CSR storage, raw
entry order, duplicate entries and explicit zeros. Statistics follow the source's
raw stored-entry/implicit-zero computation. Its near-zero rule thresholds the
variance before taking a square root, intentionally differing from both dense
free scaling and StandardScaler. Sparse maps do not materialize dense matrices.
See [the example](../example/scale_axes.f90).

## Source-seeded quantile transforms and CSR inputs

`quantile_transformer` accepts dense and CSR `fit`, `fit_transform`, `transform`
and `inverse_transform`. `ignore_implicit_zeros` defaults to false. Sparse fits
and forward queries must then have nonnegative stored values; setting it true
permits signed stored data and excludes implicit zeros from fitted percentiles.
Sparse inverse queries permit negative data regardless of that flag. Dense
input ignores the flag. All inputs permit NaNs and reject infinity/empty shapes.
Source Python uses CSC; native results retain owned CSR storage, including entry
order, duplicates, explicit zeros and implicit-zero locations. Only stored
values are mapped, so a stored zero can map to a nonzero normal score while an
implicit zero stays implicit. Oversized raw columns and impossible sample draws
are rejected where the source rejects them.

Scalar integer seeds use NumPy RandomState-compatible MT19937/Fisher-Yates
sampling. Dense fits select shared rows; sparse fits sample stored columns with
the source's per-column counts and RNG consumption, including zero-length draws.
Native seed values are nonnegative default integers and default to zero.
`subsample=0` represents Python None; class default is 10000 and the free-function
default is 100000. Fits preserve Fortran's global RNG. NumPy random-state objects
and the Python global/None stream are outside this typed seed interface.

Percentiles follow NumPy linear interpolation, reference-grid rounding and
monotone accumulation. Sparse padding uses compact zero multiplicities rather
than allocating one sample-length array per feature. Query interpolation retains
NumPy's search guesses and nonfinite fallbacks, including overflow-produced knot
tables. A single all-missing fitted quantile maps finite uniform queries to zero,
matching source behavior. Normal output retains source tail clipping. Queries
honor live output_distribution and sparse ignore_implicit_zeros; fit-only count,
subsample and seed controls do not invalidate an already fitted query.

`quantile_transform(x, axis=0, n_quantiles=1000, output_distribution='uniform',
ignore_implicit_zeros=.false., subsample=100000, random_state=0)` is re-exported by
`sklearn_preprocessing` and `sklearn`. It supports both axes for dense matrices
and CSR. Sparse row-wise sampling preserves the original row storage order.
Rank-one inputs are outside the source estimator/free-function interface.
All outputs are owned; Python copy=False and Python warning emissions are not
exposed. Capped quantile counts remain visible in fitted metadata. See the
[example](../example/quantile_sparse.f90).

## SimpleImputer numeric missing values, CSR and indicators

`simple_imputer` remains exported by `sklearn_preprocessing` and `sklearn`,
with implementation in `sklearn_simple_impute`. Existing strategy, fill_value
and statistics_ components retain their order. Dense/CSR fit, fit_transform and
transform accept real64 arrays. `missing_values` defaults to NaN and may be a
numeric marker; finite markers reject NaNs in the input. Input infinity is
always rejected. Sparse missing_values=0 is rejected to avoid densification.
Every transform returns an owned result. Python object/string data and
copy=False are outside this interface.

`keep_empty_features` controls dropping NaN statistics for mean/median/mode;
retained empty built-in features receive zero. In sklearn 1.6.1 constant
imputation retains all features even with keep_empty_features false. Learned
statistics can contain NaN/Inf from callbacks, fill values or source arithmetic.
Dense masked means retain NumPy's masked-division safety domain; sparse means
use plain stored-column sums and implicit zeros. Dense medians use the masked
matrix two-middle-value path even for odd counts; sparse medians use the source
compact-zero rule. Most-frequent ties choose the smallest value.

Set `strategy='callable'` and associate `statistic` with a function matching the
public `imputer_statistic` interface: real(dp) function of an intent(in) real(dp)
vector. Dense calls pass every nonmissing observed value, including zeros;
sparse calls exclude explicit and implicit zeros. Dense empty columns still
invoke the callback. Sparse columns with no observed nonzero values use zero
without invoking it when keep_empty_features is true, following source behavior.

`add_indicator` appends indicators learned at fit time; new query-only missing
features do not gain indicator columns. Native indicator_ is a metadata holder:
its features_ indices are one-based and unallocated when no indicator was fitted.
CSR maps retain original retained slots, duplicates and explicit zeros, then
append raw missing-indicator slots per row. Source CSC output is adapted to CSR
without coalescing. Sparse fitting uses per-column compact statistics rather
than dense sample-by-feature buffers.

Dense `inverse_transform` requires add_indicator true. It follows the source's
indicator-based column mapping, including source failures when all query rows
mark a retained feature as missing. It accepts dense transformed data; convert
CSR output explicitly before inversion. Query strategy, missing_values,
keep_empty_features and add_indicator remain live; statistics and indicator
feature selections remain fitted. Enabling an unfitted indicator produces a
controlled diagnostic.

Optional feature_names on fit/transform use feature_string arrays. Fitted names
are checked when supplied; get_feature_names_out filters NaN statistics and
appends missingindicator_ names. That source naming rule is retained even when
constant/keep-empty query behavior yields a different output width. Pipeline,
column/union naming and FrozenEstimator inverse delegation recognize the new
methods. Method presence makes pipeline/frozen inverse capability available;
calling inverse still requires the add_indicator option. Python warning emissions
are not exposed. See [the example](../example/simple_imputer.f90).

## Numeric OneHotEncoder

`one_hot_encoder` accepts dense real64 matrices, including NaN categories.
`fit(x,feature_names)` and `fit_transform(x,feature_names)` accept optional
`feature_string` names. `transform` returns a dense matrix; `transform_csr` and
`fit_transform_csr` return owned `csr_matrix` objects with sorted column indices.
Use [onehot_categories.f90](../example/onehot_categories.f90) for a complete example.

`categories` is an optional allocated array of `onehot_category` wrappers, each
with sorted, unique numeric `values`, with NaN last. Unallocated `categories`
selects automatic discovery. Infinity is rejected in observations, but retained
in explicitly supplied categories as in the reference. `categories_` retains the
fitted raw categories. Numeric source names use Python real64 formatting, so
integer-valued categories have a `.0` suffix.

Set `min_frequency_count` or `min_frequency_fraction` to group rare categories;
zero disables each option and the two positive options are mutually exclusive.
`max_categories=0` means no cap; a positive cap includes the infrequent bucket.
`infrequent_categories_` exists only when grouping is enabled; an unallocated
per-feature `values` means that feature has no rare categories. Grouping and
drop maps are fitted state and require refitting after parameter changes.

`drop='none'`, `'first'` or `'if_binary'` operates after grouping. Allocated
`drop_values(:)` instead specifies one raw numeric category per feature;
explicitly dropping an infrequent category is rejected. `drop_idx_` is absent
for no drop, otherwise uses 1-based raw category indices with zero for a
per-feature absent drop. `n_features_in_` and `n_features_out_` retain dimensions.

`handle_unknown` accepts `'error'`, `'ignore'`, `'infrequent_if_exist'` and
`'warn'` and is consulted at query time. The retained legacy
`handle_unknown_ignore=.true.` overrides it with `'ignore'`. Unknowns map to
zero blocks for ignore; infrequent_if_exist maps to the rare bucket when present.
The sklearn 1.6.1 warn behavior also leaves unknown blocks zero even when a rare
bucket exists. Python warning emission is outside this API.

`inverse_transform(encoded)` accepts dense real64 or CSR input and returns
`onehot_inverse_result` with numeric `values` and logical `is_none` and
`is_infrequent` matrices. Numeric NaN has both flags false; source `None` and
`'infrequent_sklearn'` have their respective flag true and a NaN numeric value.
`result%as_numeric()` returns the values only if neither object marker occurs.
Soft, signed, tied and zero-sum blocks follow the reference, including its
drop-index and if_binary broadcasting quirks. Nonfinite encoded input, empty
rows and globally zero-width inverse input are rejected. CSR duplicates and
implicit zeros are interpreted without modifying caller storage.

`get_feature_names_out(input_features)` accepts optional validated names and
uses fitted names or defaults x0, x1, etc. An unnamed refit clears old names.
The optional procedure pointer `feature_name_combiner` implements
`onehot_name_combiner(feature,category) result(text)`: feature is character,
category is `onehot_name_value`, and the result is `feature_string` with allocated
text. Numeric categories use `category%number`; string categories set
`category%is_string` and allocate `category%text`. The callback receives the
reference validation call ('feature','category') before actual output names.
The infrequent bucket is passed as the string 'infrequent_sklearn'.

String/mixed input categories, dtype selection and Python object arrays are
outside the current interface. Feature composition delegates fit and naming
to this encoder; its graph inverse adapters do not yet expose the typed inverse
result. Original native integration is MIT; translated sklearn behavior retains
the BSD attribution in THIRD_PARTY_NOTICES.md.

## Free label binarization

`label_binarize(y,classes,neg_label,pos_label)` encodes a dense default-integer
target vector or indicator matrix and returns an integer matrix. The last two
arguments are optional, defaulting to 0 and 1. `label_binarize_csr` has the same
arguments and returns an owned real64 `csr_matrix`; it requires zero neg_label
and strictly positive pos_label. Both functions are exported by `sklearn` and
`sklearn_preprocessing`. See [label_codes.f90](../example/label_codes.f90).

The explicit `classes` array determines output column order. For a target with
at most two labels and at most two classes, output has one column for the last
class. A single class produces only negative codes. Three or more target labels
or classes retain multiclass width. Unknown labels produce negative blocks.
Empty targets are rejected; an empty class array is accepted for multiclass
targets with zero output columns, while binary targets reject it as in sklearn.
Repeated classes follow the source search/slice semantics rather than being
deduplicated. A one-column matrix uses the vector rules.

Multi-column input must have at most two distinct integer values and a matching
class count. Source indicator behavior permits values other than 0/1. With
pos_label=1, existing nonzero integers are retained; otherwise nonzero entries
are replaced by pos_label. Zeros become neg_label. Reordering classes permutes
indicator columns according to sorted-class positions, including repeated
classes. Sparse output preserves the source CSR traversal order, so its column
indices need not be sorted after reordering. Its arrays own their storage.

The vector CSR path stores only selected labels and handles large class sets
without a dense output allocation. String/object and real-valued dense targets
are not currently exposed by this free-function interface. CSR targets are
described below. Native
integer kinds determine the representable label/code range; extreme default
integer codes are handled without negating the minimum integer.

## CSR targets for label_binarize

Both free functions accept `csr_matrix` targets with the same default-integer
classes and optional code arguments. `label_binarize(target,classes,...)` returns
an **integer(int64)** matrix for this input type, matching the installed NumPy
integer result. `label_binarize_csr` returns the package's owned real64 CSR type.
See [label_codes_sparse_targets.f90](../example/label_codes_sparse_targets.f90).

Source indicator recognition examines stored values, including duplicates and
explicit zeros. With more than one column, stored data must be integral int64
values with at most one distinct value, or two distinct values including zero.
The class count must match target width. Reordered/repeated classes follow the
same source column-slicing rules as dense indicators. Input arrays remain
unchanged and returned CSR arrays own their storage.

At pos_label=1, raw stored values and explicit zeros survive. Other positive
codes replace every stored entry, including stored zeros; implicit zeros remain
absent. Duplicate slots and original row traversal order survive sparse output.
Dense output coalesces duplicates in real64 before converting to int64 and
applying negative/zero-positive substitutions. Thus duplicate blocks with
pos_label=0 can retain a positive multiple after the source's equality-based
substitution. Out-of-int64-range sums map to the reference minimum-int64 result
without a floating trap. Individual input values outside integral int64 range
are rejected, as are nonfinite targets.

The CSR container's real64 dtype is an explicit adapter boundary. Raw output
slots match source integer slots converted to real64, while CSR operations
such as to_dense use floating arithmetic rather than NumPy integer overflow.
Use the dense overload when the source integer conversion result is required.

Source non-indicator CSR targets retain its sparse-length/flattening boundaries.
Dense output rejects them. Sparse output permits its binary/single-class
shortcut when the first row has at most one stored entry, yielding an all-zero
one-column result; other such targets are rejected. No warning interface or
string/object category support is added.

## Sparse MultiLabelBinarizer

`multi_label_binarizer%transform_csr(samples)` and
`%fit_transform_csr(samples)` return owned real64 `csr_matrix` objects for the
same ragged default-integer `label_set` inputs as the dense methods. Choose
these explicit return methods in place of Python's sparse_output option.
Empty datasets and empty/unallocated per-row values are supported. Explicit
constructor `classes` preserve their unique requested order; unallocated classes
select sorted discovery. Automatic discovery uses native index sorting and
does not allocate a dense indicator matrix.

Raw CSR indices follow the installed sklearn 1.6.1 / CPython 3.13.3 protocol.
Each row is deduplicated through the integer-index set insertion/iteration order.
Automatic fit_transform first assigns class indices in encounter order and
then reindexes them to sorted classes, whereas transform uses fitted class
indices directly. These methods can therefore have different raw slot orders
with identical dense values. Constructor classes make fit_transform follow
fit plus transform. Unknown query labels are ignored without Python warnings.

`inverse_transform(csr)` returns allocated label_set rows in stored column
order, retaining duplicate indices and **including explicitly stored zeros**,
as in sklearn's sparse inverse. This differs from dense inverse, which selects
only one-valued entries in fitted class order. All stored values must be finite
0 or 1 and the width must match fitted classes. The method preserves caller
arrays; returned rows own their data. The CSR storage dtype is real64, but all
forward values are exactly 1, so there is no integer arithmetic adapter gap.

See [multilabel_sparse.f90](../example/multilabel_sparse.f90). The internal
sklearn_integer_sets module is a nonnegative integer-only reconstruction of
CPython 3.13.3 set.add probing, resizing and iteration. It includes no Python
objects, deletion support or runtime linkage. Its PSF license and change summary
are retained alongside the project's MIT integration. Other Python versions
or implementations need not use the same internal set order. Manually editing
fitted classes_ is outside the supported estimator contract; refit using classes.
## Accuracy and zero-one subset metrics

`accuracy_score(y,p,normalize,sample_weight)` and
`zero_one_loss(y,p,normalize,sample_weight)` are exported by `sklearn_metrics`
and `sklearn`. Normalization defaults to true; sample_weight is an optional
real64 vector with one value per sample. False normalization returns the
weighted correct/incorrect count. Results are real64 in every mode.
See [subset_accuracy.f90](../example/subset_accuracy.f90).

Targets can be default-integer, real64 or logical vectors/matrices, or scalar
`csr_matrix` containers, in mixed combinations. Explicit typed rank interfaces
support array expressions and predictor function results. Other intrinsic kinds,
scalar labels and tensors are rejected at compile time. Internal target helpers
use Fortran 2018. Real-valued targets must contain finite integral int64 values;
continuous labels are rejected. Nonempty single-column matrices are squeezed
to vectors. Other dense matrices require at most two distinct integer values.
Values are preserved rather than converted to nonzero/zero presence.

For multilabel targets, a sample is correct only if its entire row matches.
CSR targets require at least two columns and integral stored values: one distinct
value, or two values including zero. Stored zeros, duplicates and unsorted
indices are supported. Duplicates coalesce independently in each input before
row comparison, without mutating caller storage. Canonical CSR pairs use a
merge path with no column-sized scratch arrays; noncanonical pairs use the
source's O(n_columns) accumulation buffers. No full dense indicator is allocated
for CSR inputs. Vector/indicator mixtures and unequal shapes are rejected.

Empty vectors and zero-row indicators have NaN normalized scores/losses and
zero unnormalized counts. Zero-width matrices and empty single-column matrices
are rejected. Signed and nonfinite weights follow source arithmetic; there is
no clipping or nonnegative-weight guard. A zero weight sum rejects normalized
scores, while unnormalized counts remain valid. Python warning emission is not
exposed. Quiet IEEE composition avoids trapping on source NaN/infinity results.

Normalized weights use the installed NumPy 2.2.6 pairwise/buffered reduction
order (8192-element buffers). Unnormalized weights follow the serial OpenBLAS
0.3.29 SkylakeX masked-dot order, including its one-element fast path, positive
nonunit strides and contiguous copies of negative-stride views. This is scalar
Fortran; no BLAS/SIMD runtime is linked. Different NumPy buffer settings, BLAS
architectures or thread counts can use different floating summation orders.
The reference suite records the actual one-thread backend. Original integration
remains MIT with retained sklearn, NumPy, SciPy and OpenBLAS BSD notices.

## Binary class likelihood ratios

`ratios=class_likelihood_ratios(y,p,labels,sample_weight)` returns a real64
two-element array `[positive_likelihood_ratio,negative_likelihood_ratio]`.
It is exported by `sklearn_likelihood_ratios`, `sklearn_metrics` and `sklearn`.
See [likelihood_ratios.f90](../example/likelihood_ratios.f90).

Targets may be default-integer, logical or real64 vectors or nonempty
single-column matrices, in mixed combinations. Real targets must be finite
integral values within int64 range. The combined target vocabulary must contain
at most two classes even when explicit labels select a subset. Scalar targets,
other intrinsic target kinds and ranks are rejected at compile time; multilabel
and multiclass targets are unsupported.

Without `labels`, classes are sorted, with the lower class negative and the
higher class positive. Optional `labels` is a vector of default integers,
logical values or real64 values ordered `[negative_class,positive_class]`.
One selected class returns two NaNs. Empty selections, more than two selections
and selections having no intersection with nonempty `y` are rejected. Samples
outside the selected classes are dropped. Duplicate labels retain source
last-index mapping. Real64 selections may contain fractional/nonfinite values;
these do not match integral finite targets. Empty target vectors require
explicit labels and return two NaNs, retaining sklearn's shortcut before weight
length validation. Empty single-column matrices are rejected.

Optional `sample_weight` is a real64 vector with one element per sample.
Signed, zero and nonfinite weights follow sklearn's confusion-matrix semantics:
cells accumulate in input order, then NaNs become zero and signed infinities
become signed maximum finite real64 values. The ratios use the source product
and quotient order, with quiet NaN/infinity results on undefined divisions or
overflow. There is no positivity guard or clipping. In particular, perfect
classification has an undefined positive likelihood ratio, rather than an
infinite reported score. Python's `raise_warning` switch and warning emission
are not exposed; numerical results retain the source behavior. Caller targets,
labels, weights and random-number state are preserved.

The native implementation adds no dependency or public extension algorithm.
Original integration remains MIT with retained sklearn/SciPy BSD attribution.

## Weighted categorical classification scores

The existing `balanced_accuracy_score`, `matthews_corrcoef` and
`cohen_kappa_score` functions now use `sklearn_categorical_scores`, re-exported
by `sklearn_metrics` and `sklearn`. Their legacy `y,p` calls remain valid.
All results are real64. See [categorical_scores.f90](../example/categorical_scores.f90).

```fortran
score=balanced_accuracy_score(y,p,sample_weight,adjusted)
score=matthews_corrcoef(y,p,sample_weight)
score=cohen_kappa_score(y,p,labels,weights,sample_weight)
```

Targets can be default-integer, logical or real64 vectors or nonempty
single-column matrices, in mixed combinations. Real targets must be finite,
integral and within int64 range. Binary and multiclass classification are
supported. Scalar targets, other intrinsic target kinds and ranks above two
are rejected at compile time. Multilabel matrices, zero-width/empty-column
matrices, CSR and string/object labels are outside this interface.

Optional `sample_weight` is a real64 vector with one value per sample. Signed,
zero and nonfinite values follow sklearn: confusion cells accumulate in sample
order, then NaNs become zero and infinities become signed maximum finite values.
Scores are not clipped. Confusion storage is dense in the number of classes,
as in the source. Sorting and binary lookup avoid quadratic class discovery.
Matrices exceeding default-integer indexing capacity reject before allocation.

`adjusted` defaults to false. Balanced accuracy removes NaN class recalls,
including zero-support classes, before averaging. Chance adjustment uses
`1/number_of_retained_recalls`. With no retained recalls, unadjusted accuracy
is NaN and adjusted accuracy rejects. A single retained class can produce
NaN or infinity after adjustment, retaining the source arithmetic.

Matthews correlation retains the source zero-covariance-product shortcut to
zero. Otherwise it uses the original covariance product and square root;
negative or nonfinite values can yield NaN rather than being clamped.

Kappa's optional `weights` is `'none'` (default), `'linear'` or `'quadratic'`.
The latter two use ordinal distance in the selected label order. Optional
`labels` accepts a default-integer/logical/real64 vector, including reordered,
repeated and unknown classes. It must be nonempty and intersect nonempty `y`.
Samples outside the selection are dropped; duplicate labels use the last
index. NaN selectors do not match finite targets. Without explicit labels,
classes are sorted. Constant-class kappa returns NaN, replacing the former
native rejection with source behavior.

Empty vectors return NaN for unadjusted balanced accuracy and kappa, and zero
for Matthews correlation. Adjusted balanced accuracy rejects empty vectors.
Weight lengths are validated for automatic classes; kappa with empty vectors
and explicit labels retains the source shortcut before weight validation.

NumPy 2.2.6 pairwise reductions use 8192-element buffers. Matthews dot products
reconstruct serial OpenBLAS 0.3.29 SkylakeX accumulation with scalar IEEE fused
multiply-add. Other backends or buffer settings can round differently. No BLAS,
SIMD or Python runtime is linked. Caller data, RNG state, IEEE flags and halting
modes are preserved. Python warning emission is not exposed. Original integration
remains MIT with retained sklearn/NumPy/SciPy/OpenBLAS BSD attribution.

## Weighted and normalized confusion matrices

`confusion_matrix` is exported by `sklearn_confusion_matrix`, `sklearn_metrics`
and `sklearn`. Existing `confusion_matrix(y,p,labels)` calls return an owned
default-integer matrix. Supplying `sample_weight` or `normalize` selects an
owned real64 matrix. See [confusion_matrix.f90](../example/confusion_matrix.f90).

```fortran
integer, allocatable :: counts(:,:)
real(dp), allocatable :: weighted(:,:), normalized(:,:)
counts=confusion_matrix(y,p)
weighted=confusion_matrix(y,p,sample_weight=w)
normalized=confusion_matrix(y,p,labels=[2,0,1],normalize='true')
normalized=confusion_matrix(y,p,sample_weight=w,normalize='pred')
```

Targets can be mixed default-integer/logical/real64 vectors or nonempty
single-column matrices. Real targets must be finite integral values within
int64 range. Other intrinsic target kinds, scalar inputs and tensors reject
at compile time; multioutput/multilabel matrices and CSR targets are outside
this interface. Rows denote true classes, columns predicted classes.

Without explicit labels, the combined target vocabulary is sorted. Optional
`labels` accepts default-integer, logical or real64 vectors, including subsets,
reordered/repeated/unknown classes and fractional/nonfinite selectors. Duplicate
classes map to their last supplied index. Samples outside the selection are
dropped. A nonempty selection must intersect nonempty `y`; empty selections
reject. NaN selectors never match finite targets.

`sample_weight` is a required real64 vector in the weighted overload and must
be allocated/associated. Omit its keyword for no weights. Use its keyword
when omitting labels; the third positional argument remains `labels`. Signed,
zero and nonfinite weights are supported. Normalization is `'true'` for rows,
`'pred'` for columns, `'all'` for the whole matrix or `'none'` for raw counts.
Explicit `'none'` also selects a real64 result without changing count values.
Normalization happens before NaNs/infinities are replaced with zero/signed
maximum finite values. Consequently, nonfinite raw cells can erase other cells
in their normalized row/column; they are not clipped before division.

Empty target vectors without labels return a 0-by-0 matrix. Explicit labels
return the corresponding zero matrix before checking weight length, retaining
the source shortcut. Empty single-column matrices reject. Native result kinds
are fixed by the selected overload, including shortcuts; Python's int64 counts
and occasional integer shortcut dtype are represented by the native result
contract above. Counts fit the package's default-integer sample indexing range.

Class discovery uses merge sorting and binary lookup. Storage is dense in the
class count, as in sklearn; native indexing-capacity guards reject oversized
matrices before allocation. NumPy 2.2.6's 8192-element buffered reductions are
retained. Caller targets, labels, weights, RNG state, IEEE flags and halting
modes are preserved. Python warning emission is not exposed. The shared
categorical-score backend keeps its existing default sanitization path; the
matrix API requests raw accumulation before normalization. Its internal bridge
is not re-exported through `sklearn`. Original integration remains MIT with
retained sklearn/NumPy/SciPy BSD attribution and no additional dependency.

## Weighted dense and sparse Hamming loss

`hamming_loss(y,p,sample_weight)` is exported by `sklearn_subset_metrics`,
`sklearn_metrics` and `sklearn`. It returns real64 and retains existing default-
integer vector calls. See [hamming_loss.f90](../example/hamming_loss.f90).

Targets may be mixed default-integer, logical or real64 vectors/matrices, or
scalar `csr_matrix` containers. Target recognition follows accuracy_score's
numeric contract: real values are finite integral int64 values; nonempty
single-column dense matrices become vectors; other dense indicator matrices
have at most two distinct integral values. CSR indicators require at least
two columns and one distinct stored value, or two including zero. Scalar
labels, tensors and other intrinsic target kinds reject at compile time.

For categorical vectors, loss is the weighted/unweighted mean of mismatches,
computed directly rather than subtracting accuracy from one. For multilabel
targets, each unequal column contributes separately. Values are compared as
stored numbers, without Booleanizing nonbinary indicators. Duplicates coalesce
independently in each sparse input before unequal columns are counted. Explicit
zeros and unsorted indices are supported, without changing caller storage.
Vector/multilabel mixtures and unequal sample/column shapes reject.

Optional `sample_weight` is a real64 vector with one value per sample. Signed,
zero, NaN and infinite weights follow sklearn's arithmetic without clipping.
Categorical weights summing to zero reject, including an empty supplied vector.
Multilabel weights summing to zero remain valid and can produce NaN/infinity.
The multilabel denominator retains the source order
`n_samples*n_labels*mean(sample_weight)` rather than an algebraic rewrite.

An empty categorical vector without weights returns NaN. Empty multilabel
targets without weights reject, as in sklearn 1.6.1; supplying empty weights
returns NaN. Empty single-column matrices and zero-width targets reject.
Other source warnings are not emitted by the Fortran API.

Canonical CSR pairs use an O(nnz+samples) merge with no column-sized scratch.
Noncanonical pairs use O(columns) accumulation buffers; neither path creates
a sample-by-column dense matrix. Shape products use int64 before conversion
to real64, supporting compact very large sparse shapes. Caller data, RNG,
IEEE flags and halting masks are preserved, including during coalescing.

Vector averages and weight means follow NumPy 2.2.6 buffered pairwise sums.
Multilabel dot products reconstruct serial OpenBLAS 0.3.29 SkylakeX fused
accumulation, including positive nonunit strides, negative-stride copies and
the singleton product path. The implementation is scalar Fortran without a
BLAS/SIMD/Python runtime dependency. Other backends, thread counts or buffer
settings can round differently. Original integration remains MIT with retained
sklearn/SciPy/NumPy/OpenBLAS BSD attribution.


## Weighted multioutput R2 and explained variance

`r2_score(y,p[,sample_weight,multioutput,force_finite,raw_values])` and
`explained_variance_score` accept real64 vectors or sample-by-output matrices,
including vector/one-column matrix pairs. Existing vector calls retain their
argument names. Optional sample weights may be signed or nonfinite, following
sklearn 1.6.1. Targets must be finite, nonempty and have matching shapes after
vector-to-column conversion. Zero sample-weight sums reject, except that
one-sample R2 returns NaN before reduction.

`multioutput` accepts `'uniform_average'` (default), `'variance_weighted'`, or
a real64 vector of custom output weights. Custom weights require multiple
outputs, a matching length and finite values; signed weights are allowed.
A zero output-weight sum rejects when aggregation is reached. If all target
variances are zero, variance weighting falls back to uniform averaging.
`force_finite` defaults to true: zero numerator yields 1, and a nonzero numerator
with zero denominator yields 0. Setting it false retains NaN/negative infinity
from constant targets. Other NaN/infinity results remain visible in either mode.

Fortran has a static return rank. Use `r2_score_raw(y,p[,sample_weight,force_finite])`
or `explained_variance_score_raw` for an owned vector corresponding to Python's
`multioutput='raw_values'`. The scalar APIs reject that string. They also offer
optional allocatable `raw_values` output alongside a scalar aggregate; this
still performs aggregation and therefore checks its output-weight sum. Raw
helpers bypass aggregation. For one-sample R2 the raw helper returns `[NaN]`,
adapting sklearn's early scalar NaN result. These are native API adapters for
existing sklearn metrics, not additional algorithms.

Input data, RNG state, IEEE flags and halting modes are preserved. Python
warning emission is omitted. Reductions reproduce NumPy 2.2.6's buffered
pairwise vector sums and C-contiguous matrix slow-axis sums; other Python
memory layouts or reduction buffer settings can round differently. The
implementation has no Python/BLAS runtime dependency. See
[`example/variance_scores.f90`](../example/variance_scores.f90).


## Weighted multioutput regression errors

`mean_squared_error`, `root_mean_squared_error`, `mean_absolute_error` and
`mean_absolute_percentage_error` accept real64 vector/matrix target pairs,
including vector/one-column matrix combinations. Existing `(y,p)` calls retain
their names and result rank. Optional `sample_weight` is a real64 vector;
signed and nonfinite weights follow sklearn 1.6.1. Targets must be finite,
nonempty and have matching shapes after vector-to-column conversion. Sample
weight lengths must match and zero weight sums reject, including singleton
inputs. Overflow/invalid intermediate results propagate quietly as NaN/infinity.

`multioutput` may be `'uniform_average'` (default) or a real64 vector of output
weights. MSE/MAE/MAPE require multiple outputs and finite custom weights. RMSE
follows sklearn's wrapper: it accepts custom weights for a single output and
allows nonfinite output weights. All four reject length mismatches and zero
output-weight sums. Signed output weights are allowed. RMSE takes each output's
square root before aggregation; it is not generally the square root of the
aggregate MSE. MAPE uses max(abs(y),epsilon(real64)) in its denominator and
returns a relative error, so 1 means 100 percent.

Use `mean_squared_error_raw`, `root_mean_squared_error_raw`,
`mean_absolute_error_raw` or `mean_absolute_percentage_error_raw` for owned
per-output vectors corresponding to Python's `multioutput='raw_values'`.
Scalar calls reject that string with a diagnostic naming the raw helper.
The scalar APIs also accept optional allocatable `raw_values` output alongside
an aggregate, with aggregation checks still active. These helpers adapt static
Fortran return ranks and do not introduce extension algorithms.

Inputs, RNG state, IEEE flags and halting modes are preserved. Native reductions
match NumPy 2.2.6 C-contiguous target matrices and default 8192-element buffered
vector sums; other source array layouts/buffer settings can round differently.
No Python/BLAS runtime dependency is needed. Original integration remains MIT
with retained sklearn/NumPy BSD notices. See the
[`example/error_metrics.f90`](../example/error_metrics.f90) demonstration.


## Weighted median absolute error and column max error

`median_absolute_error(y,p[,sample_weight,multioutput,raw_values])` accepts
real64 vectors or sample-by-output matrices, including vector/one-column pairs.
Targets must be finite, nonempty and shape-compatible. Optional sample weights
must be finite and match the number of samples. Signed, zero and zero-total
weights follow sklearn 1.6.1; their total is not required to be positive.

Without weights the ordinary median uses the middle observation for odd
lengths and the mean of the two central observations for even lengths. With
weights sklearn selects the lower weighted median: sorted weights form a
serial cumulative sum, the search threshold is half its final value, and a
zero threshold advances to the smallest positive subnormal. A binary lower
bound selects/clips the index even for signed/nonmonotone CDFs. Consequently,
equal weights can differ from an unweighted even-length median; all-zero
weights select the largest absolute error. Intermediate overflow and source
NaN/infinity behavior are preserved. Python stability warnings are omitted.

`multioutput` is `'uniform_average'` or a real64 vector of finite custom weights
matching multiple outputs. Signed output weights are allowed; zero totals
reject when aggregation is reached. Use `median_absolute_error_raw(y,p[,sample_weight])`
for an owned vector corresponding to Python's `'raw_values'`. The scalar API
rejects that string and also offers optional allocatable `raw_values` alongside
an aggregate. That optional output still performs aggregation and its checks.

`max_error(y,p)` accepts vector or one-column matrix pairs. It rejects multiple
outputs, matching sklearn, and has no weighting arguments. Both metrics
preserve inputs, RNG, IEEE flags and halting masks. Residual overflow returns
infinity quietly under checked builds. The median of an odd number of huge
equal errors avoids the old duplicated-middle addition; even midpoint overflow
retains the source result.

Weighted sorting reuses the existing scalar Intel x86-simd-sort index-order
adaptation pinned to NumPy 2.2.6's reference backend. Other sort backends can
change tied ordering and cancellation in signed-weight CDFs. Output aggregation
uses NumPy's default 8192-element buffered sums. Original integration remains
MIT with retained sklearn/NumPy/Intel BSD notices; no dependency or ML extension
is introduced. See [`example/order_errors.f90`](../example/order_errors.f90).


## Weighted logarithmic errors and Poisson/Gamma deviance

`mean_squared_log_error(y,p[,sample_weight,multioutput,raw_values])` and
`root_mean_squared_log_error(y,predicted[,sample_weight,multioutput,raw_values])`
accept real64 vector/matrix pairs, including vector/one-column combinations.
Targets must be finite, nonempty, shape-compatible and strictly greater than
-1. Values between -1 and zero are valid. Logarithms use the compiler runtime's
C `log1p` function to preserve tiny differences; the previous MSLE used log(1+x)
and incorrectly required nonnegative targets. RMSLE roots each output before
aggregation. Signed/nonfinite sample weights follow sklearn 1.6.1; zero sums
and length mismatches reject, including one-sample inputs.

`multioutput` is `'uniform_average'` or a finite real64 vector matching multiple
outputs. Both logarithmic metrics reject custom weights for a single output
and reject nonfinite custom weights. RMSLE validates these before delegating
to root-MSE, so its rules differ from the standalone RMSE metric. Signed output
weights are allowed; zero sums reject when aggregation is reached. Use
`mean_squared_log_error_raw` or `root_mean_squared_log_error_raw` for owned
vectors corresponding to Python's `'raw_values'`. Scalar calls reject that
string and also offer optional allocatable `raw_values` alongside an aggregate.
Those optional outputs retain aggregation checks.

RMSLE retains the old `predicted` and `output_weights` keywords, its fourth-
position real-vector weights/fifth-position raw-result form, and import through
`sklearn_regression_metrics`. `output_weights` is an alias for custom aggregation;
combining it with `multioutput` rejects. Its validation now follows sklearn,
including the single-output custom-weight rejection. The alias/raw helpers
are native API adaptations, not ML extensions.

`mean_poisson_deviance(y,p[,sample_weight])` and `mean_gamma_deviance` accept
vector or one-column matrix pairs and reject multiple outputs. Poisson requires
y >= 0 and p > 0, with xlogy(0,0) interpreted as zero. Gamma requires y > 0 and
p > 0. Signed/nonfinite sample weights follow sklearn; zero sums reject. These
direct APIs and the general Tweedie/D2 family support these source-compatible
weight/rank contracts. No output-aggregation argument is
offered for the direct deviance metrics.

Valid intermediate overflow/invalid arithmetic propagates quietly as NaN or
signed infinity. Inputs, RNG state, IEEE flags and halting modes are preserved.
Reductions match NumPy 2.2.6's C-contiguous target matrices and default 8192-
element buffered sums. Other math runtimes, layouts or buffer settings can
round differently. The C math functions are already part of the compiler
runtime; no Python/BLAS or new package dependency is introduced. See
[`example/distribution_errors.f90`](../example/distribution_errors.f90).


## General weighted Tweedie deviance and D2

`mean_tweedie_deviance(y,predicted[,sample_weight,power])` and
`d2_tweedie_score` accept real64 vectors or one-column matrices, including mixed
rank pairs. Existing keywords and positional calls/imports remain supported.
Targets must be finite, nonempty and shape-compatible; multiple outputs reject.
`power` defaults to zero and must be finite and <= 0 or >= 1. For power < 0,
predictions must be positive and truth can be any finite real. Power zero permits
arbitrary finite truth/predictions. Powers in [1,2) require nonnegative truth
and positive predictions; powers >= 2 require positive truth and predictions.

Optional sample weights must match sample count. Signed/nonfinite weights
propagate through the source arithmetic; zero totals reject when reduction is
reached. D2 validates target shapes/finite values and power, then returns NaN
for one sample before weight-length/sum or domain checks, matching sklearn
1.6.1. Empty targets and multioutput shapes still reject before this shortcut.

The kernels preserve sklearn's power-specific formulas, including clamping
negative truth only in the first power < 0 term, squared error for power zero,
the xlogy Poisson convention and the Gamma log/ratio kernel. Arithmetic is
evaluated in source order under temporary IEEE masks. NaN/infinity results from
overflow, underflow and invalid ratios propagate without triggering caller
traps; IEEE flags/modes, input arrays and RNG state are preserved.

D2 divides the prediction deviance by a null-model deviance at the weighted
truth mean. The null prediction is not revalidated: signed/nonfinite weights
can make it nonpositive or nonfinite, and the source kernel determines the
result. A zero null deviance rejects (Python scalar zero division); NaN null
deviance propagates. Poisson xlogy(0,NaN) remains NaN, including a zero truth/zero
null prediction. Warning emission is omitted. Vector reductions match NumPy
2.2.6's default 8192-element buffered pairwise sums; math runtimes and buffer
settings may round differently. Original integration remains MIT with retained
sklearn/NumPy BSD notices. See [`example/tweedie_scores.f90`](../example/tweedie_scores.f90).


## Pinball loss and D2 quantile scores

`mean_pinball_loss(y,predicted[,sample_weight,alpha,output_weights,raw_values])`
and `d2_pinball_score` retain their legacy positional layout. D2 absolute error
has the same layout without alpha, using alpha=.5. All accept real64 vector/
matrix pairs, including mixed vector/one-column targets. Existing imports via
`sklearn_regression_metrics` remain. Targets must be finite, nonempty and
shape-compatible. Alpha defaults to .5 and must be finite in [0,1].

The `multioutput` keyword accepts `'uniform_average'` or a finite real64 vector
matching multiple outputs. The legacy `output_weights` alias remains optional
(including unallocated arrays) and cannot be combined with `multioutput`.
Signed output weights are allowed; zero totals reject at aggregation. Custom
weights for a single output reject, following sklearn's target validator.
The loss supports signed/nonfinite sample weights with matching lengths and
nonzero totals. For D2, nonfinite sample weights reject when quantile estimation
is reached; signed finite weights follow source CDF rules.

D2 checks target/output-weight validation and sample-weight length before its
one-sample early scalar NaN, then skips sample mass, finite-CDF-weight and output
aggregation checks. The explicit `mean_pinball_loss_raw`, `d2_pinball_score_raw`
and `d2_absolute_error_score_raw` return owned vectors. One-sample D2 raw helpers
return `[NaN]`, adapting Python's scalar result. For compatibility the optional
legacy `raw_values` output on scalar calls retains one NaN per response column.
The scalar APIs reject `multioutput='raw_values'` in favor of these helpers.

Pinball loss retains sklearn's sign-product expression, including NaN from
zero times an infinite residual. D2 uses a linearly interpolated unweighted
percentile or lower weighted percentile; the latter reuses the pinned Intel
NumPy index ordering, serial CDF, zero-threshold nextafter and binary search.
Nonfinite interpolation baselines reject as source denominator validation does.
The score is 1 for zero numerator and 0 for nonzero numerator/zero denominator;
NaN comparisons follow the same masks, including NaN numerator/zero denominator.

Input arrays, RNG, IEEE flags and halting modes are preserved. Output/sample
averages reproduce NumPy 2.2.6 C-order matrix and default 8192-element buffered
reductions. Other sort/math backends or buffer settings can round differently.
Warnings are omitted. The regression module is now a compatibility facade over
the translated logarithmic, Tweedie and quantile kernels. Original integration
remains MIT with retained BSD attribution; adapters add no ML extension.
See [`example/quantile_losses.f90`](../example/quantile_losses.f90).


## Streaming nearest-pair reductions

`pairwise_distances_argmin` and `pairwise_distances_argmin_min` are available
from `sklearn_metrics`, the `sklearn` facade and `sklearn_pairwise_reductions`.
Rows are samples; returned indices are **1-based**. The function returns an
owned allocatable integer vector. The subroutine additionally returns an owned
allocatable real64 distance vector:

```fortran
indices = pairwise_distances_argmin(x, y, metric='manhattan', axis=1)
call pairwise_distances_argmin_min(x, y, indices, distances, &
    metric='minkowski', p=3._dp, axis=0)
```

Both inputs are required. Each can be a dense real64 matrix or `csr_matrix`,
independently. The default metric is `euclidean`. `axis=1` finds Y rows for each
X row; `axis=0` swaps the query/candidate roles and finds X rows for each Y row.
The latter also swaps callable arguments, following sklearn. The workspace uses
feature-row scratch and result vectors, without a pairwise matrix or full dense
CSR conversion. Ordinary metrics cost O(samples_X * samples_Y * features).
Mahalanobis adds quadratic feature storage/work, as described below.

Named metrics: `euclidean`, `sqeuclidean`, `l2`, `manhattan`, `cityblock`, `l1`,
`chebyshev`, `minkowski`, `cosine`, `nan_euclidean`, and `haversine`.
`p` is a positive real (including +infinity) for Minkowski, default 2;
`squared` is supported for Euclidean and NaN-Euclidean. A required third/fifth
`metric` procedure can replace the name; its signature is a real64 scalar
function of two real64 row vectors. Callbacks should be deterministic. They
receive dense row scratch even for CSR inputs. For identical input objects,
asymmetric callbacks use the upper triangle symmetrically, as sklearn does.
CSR arrays and all input values are preserved; IEEE flags and halting modes
are restored after numerical work.

Targets must be nonempty matrices with matching feature counts. Nonfinite
inputs reject except NaN coordinates for dense `nan_euclidean`; no overlapping
coordinates yields a NaN minimum with the first NaN candidate. Haversine
requires two radian columns. `nan_euclidean` rejects CSR; `sqeuclidean` rejects
two CSR inputs. The pinned source also rejects zero-stored-entry CSR inputs
for sqeuclidean, Chebyshev and Minkowski; these guards are retained.

Numerical conventions follow sklearn 1.6.1 with C-contiguous float64 data and
the default optimized reduction backend: Euclidean/Squared-Euclidean use an
ordered Gram expression, while `l2` uses coordinate differences. Reduced
metrics select before the final square root/power/angular conversion and
retain the finite heap sentinel on overflow. Optimized Gram NaNs clip to zero;
the CSR/CSR Euclidean fallback preserves NaNs. Cosine retains dense versus
sparse normalization cutoffs. The pinned Haversine CSR implementation maps
coordinates modulo the zero-based CSR row start; this source behavior is
preserved even where its answer differs from the dense Haversine calculation.
Use dense inputs for ordinary geographic coordinate semantics.

This port does not yet expose distance objects, Python keyword dictionaries,
joblib controls or alternative reduction backends. Parameterized distances are
described below. The native adapter explicitly rejects NaN Minkowski powers (the
source optimized backend can accept them). Named metrics reject inapplicable
native keywords. These interfaces add no algorithm beyond sklearn.
See [`example/nearest_pairs.f90`](../example/nearest_pairs.f90).


### Additional nearest-pair dissimilarities

The same nearest-pair APIs also accept `braycurtis`, `canberra`, `correlation`,
`hamming`, `matching`, `dice`, `jaccard`, `rogerstanimoto`, `russellrao`,
`sokalmichener`, `sokalsneath`, and `yule`. These are algorithms exposed by the
pinned sklearn 1.6.1 API; several names are deprecated in that source stack.
Per-feature weights for these additional dissimilarities are not exposed.
Weighted Minkowski is described below.

Correlation centers each row using NumPy-compatible sums, then applies the
SciPy centered-cosine calculation. Constant rows give NaN. Hamming compares
numeric coordinates; matching and the Boolean dissimilarities compare zero
versus nonzero, so negative values are true. All-false pairs give NaN for Dice
and Sokal-Sneath, zero for Jaccard/Yule/matching, and one for Russell-Rao.
Fallback reductions retain the first NaN minimum and otherwise the first tie.

Bray-Curtis, Canberra and matching accept all dense/CSR combinations when CSR
storage is nonempty, following the source backend restrictions. The other
new names reject CSR, as sklearn's SciPy fallback does. Canberra preserves the
source distinction between implicit sparse zeros and stored positions, including
mixed dense/CSR zeros. Bray-Curtis uses the optimized sklearn denominator
sum(abs(u)+abs(v)), including for signed vectors, and zero for two zero rows.

**Identified native adaptation:** sparse Bray-Curtis uses the sklearn dense
numerical contract on logical row values. The pinned `_dist_metrics.pyx.tp`
CSR tail loops access the exhausted opposite buffer instead of the remaining
row. This can read unrelated or out-of-bounds storage. The native routine
streams rows and never makes those accesses. For incomplete CSR rows, validation
uses sklearn's dense Bray-Curtis reference and identifies the comparison method
explicitly; those configurations are not counted as strict sparse-source
comparisons. This is an implementation adaptation of an existing sklearn
metric, with no new machine-learning algorithm.

The implementation remains serial, real64 and linear in row workspace. Arrays
and IEEE state are preserved. See [example/extra_dissimilarities.f90](../example/extra_dissimilarities.f90).


### Parameterized distances and aliased input semantics

The nearest-pair APIs additionally support `seuclidean` and `mahalanobis`,
Minkowski feature weights `w(:)`, and the existing sklearn aliases `p` and
`infinity` for Minkowski and Chebyshev. Optional real64 keywords `w`, `v`, and
`vi` follow all earlier arguments, preserving existing calls:

```fortran
call pairwise_distances_argmin_min(x, y, indices, distances, &
    metric='minkowski', p=3._dp, w=feature_weights)
call pairwise_distances_argmin_min(x, y, indices, distances, &
    metric='seuclidean', v=feature_variances)
call pairwise_distances_argmin_min(x, y, indices, distances, &
    metric='mahalanobis', vi=inverse_covariance)
```

Minkowski weights must be finite, nonnegative and match the feature count;
weighted powers must be positive and finite. Zero weights do not suppress
source overflow products such as 0*infinity. All four dense/CSR combinations
retain source nonempty-CSR restrictions. Unallocated optional arrays are
forwarded as absent, including previously supported positional arguments.

Standardized Euclidean requires `v` even for identical input objects under the
pinned optimized backend. Its length matches features; zero, negative and
nonfinite variances follow the source arithmetic. Reduced distances are
selected before the final nonnegative clip and square root. Two CSR inputs
are rejected; mixed inputs require nonempty CSR storage.

Mahalanobis accepts a real64 `vi(features,features)` matrix for distinct dense
inputs. Symmetry, positive definiteness and finite coefficients are not forced:
the source quadratic form and its NaNs are retained. CSR is rejected. When
both arguments alias the same dense matrix and `vi` is absent, a streamed
sample covariance (ddof=1) and pivoted inverse supply the source default.
Singular covariance fails; the source scalar-covariance inverse failure is
retained for one feature. Matrix storage is O(features**2), and pair evaluation
costs O(features**2), without a complete pairwise matrix.

Equal-shape arguments sharing the same Fortran storage represent the source's
same-object case. Fallback metrics apply their zero diagonal before reduction;
this matters for constant-row correlation, all-false Dice/Sokal-Sneath,
Russell-Rao, cosine zero rows and overflowing sparse Euclidean distances.
NaN-Euclidean preserves NaN for a fully missing row while setting an observed
self diagonal to zero. Off-diagonal NaNs still win a fallback minimum. Row
callbacks retain their own diagonal values and upper-triangle self symmetry.
Equal-valued arrays with separate storage retain ordinary cross-distance rules.

Optimized heap behavior follows the pinned one-thread, 256-row default auto
strategy. Candidate heaps are merged when candidates >= queries and queries
<=1024. A local +infinity heap after a NaN is then discarded in favor of the
finite initial sentinel; query-parallel reductions retain it. The validation
suite covers both sides of this threshold. Nondefault sklearn chunk sizes,
thread counts or strategies can change exceptional/tied results.

**Native adapters:** `vi` must have the exact feature-square shape; six shape
guards avoid unchecked source buffer accesses. NaN Minkowski powers continue
to reject, including with weights, although the optimized source can accept
them. Inapplicable parameter keywords reject. These are identified interface
constraints, not new machine-learning algorithms. Inputs, parameter arrays,
IEEE flags and halting modes are preserved. See
[example/parameter_distances.f90](../example/parameter_distances.f90).


## Pairwise kernel dispatch

`pairwise_kernels` is exported by `sklearn_metrics`, `sklearn` and
`sklearn_kernel_dispatch`. It returns an owned real64 matrix. Named kernels
accept dense/CSR inputs independently, with omitted Y and explicit same-storage
forms:

```fortran
k = pairwise_kernels(x, y) ! linear by default
k = pairwise_kernels(x, metric='rbf', gamma=.2_dp)
k = pairwise_kernels(sparse_x, y, metric='polynomial', degree=2)
k = pairwise_kernels(x, y, metric='linear', gamma=99._dp, filter_params=.true.)
```

Supported names are `linear`, `poly`/`polynomial`, `rbf`, `sigmoid`, `cosine`,
`laplacian`, `additive_chi2`, `chi2` and `precomputed`. Optional real64 `gamma`,
`degree` and `coef0` follow the metric; an integer-degree overload is also
provided. Defaults and `filter_params` use sklearn's KERNEL_PARAMS table.
Inapplicable parameters reject when filtering is false, and are discarded when
true. Precomputed kernels ignore these parameters regardless of the flag.

The dispatcher retains the pinned wrapper's nested-validation behavior:
applicable negative/nonfinite gamma or degree values are evaluated, unlike
some standalone kernel entry points. Fractional powers of negative bases and
0*infinity can return NaN; zero powers of NaN bases return one. RBF uses the
source Gram expression and self-diagonal before scaling. Cosine uses the
source dense/sparse normalization cutoffs. Chi-squared kernels require dense,
nonnegative inputs. Other kernels accept signed finite feature arrays.

A row function can be supplied as `metric=my_kernel`; it receives two real64
vectors and returns a real64 scalar. Same-storage inputs evaluate the upper
triangle once and then the diagonal, preserving callback diagonal values.
Callback parameters can be captured through host/module association; dynamic
keyword dictionaries are not exposed. A dense `gp_kernel` object is also
accepted as `metric`. It delegates to the existing native GP matrix API.
Following sklearn's dispatcher, omitted Y is supplied as Y=X to GP objects;
WhiteKernel therefore returns zeros here, while a direct GP `%matrix(x)` call
can include its noise diagonal. The GP overload inherits that native API's
finite, nonempty, matching-feature input requirements.

Precomputed input columns must match reference-row count, or X must be square
when Y is omitted. Reference values are validated but its feature count is
ignored. **Storage adapters:** precomputed CSR results are materialized as owned
dense matrices; precomputed dense results are copied rather than aliased.
CSR callbacks receive dense logical rows. These typed representation choices
add no ML algorithm. Whenever either operand is CSR, linear, polynomial, RBF,
sigmoid and cosine products follow stored-entry order, including duplicate
columns, unsorted indices and explicit zeros. Cosine normalizes individual
stored entries before multiplying. Duplicate features are not coalesced first:
doing so changes rounding and can substantially change cancellation results.
CSR-to-CSR multiplication uses a hash-indexed sparse column transpose with
O(nnz(Y)) temporary storage, including a table bounded by stored entries and
feature count. No feature-width arrays are allocated. Original right-row and
duplicate-entry traversal order is retained within each active column.
Mixed dense/CSR multiplication traverses the sparse operand
in either orientation and does not construct dense feature rows or a transpose
index. RBF/cosine norms scan each input row once; the product avoids feature-wide
scans for every sample pair. Both routes return an owned dense result matrix.
Laplacian, precomputed and callback routes retain their existing logical-row
adapters, which sum duplicate entries. Complete CSR inputs are not densified.

Input arrays, IEEE flags and halting modes are preserved. Calculation is serial;
n_jobs, dense_output return-type switching, arbitrary Python objects and
array-valued kernel parameters are unexposed. Dense scalar accumulation follows
the pinned NumPy 2.2.6 / OpenBLAS 0.3.29 SkylakeX dot, GEMV and small-TN paths,
including normalized cosine products. Named same-storage dense inputs use the
existing blocked SYRK reconstruction. Dense kernel row norms follow NumPy's
C-row einsum reduction, with the existing dense/sparse zero-norm cutoffs.
Distinct dense copies can retain Source Gram-cancellation effects in RBF;
only same-storage inputs receive its self-diagonal shortcut. Other math backends
and layouts can round or propagate nonfinite values differently. Applicable BSD notices remain with the
MIT integration. See [example/kernel_dispatch.f90](../example/kernel_dispatch.f90).

## Gram least-angle paths

```fortran
use sklearn, only: dp,lars_path_gram,lars_path_result
type(lars_path_result) :: path
! gram = transpose(X) X; xy = transpose(X) y
path=lars_path_gram(xy,gram,n_samples,method='lasso',alpha_min=.01_dp)
```

`xy(:)` and `gram(:,:)` are finite real64 arrays, with a nonempty
correlation vector and matching square Gram matrix. `n_samples` is a positive
integer used to scale the alpha knots. Inputs are retained unchanged.
The controls and result record match `lars_path`; the full path, active
indices (1-based) and n_iter are returned. `positive=.true.` requires
`method='lasso'`. Defaults are method='lar', max_iter=500, alpha_min=0,
eps=epsilon(real64), positive=false. An optional native logical `success`
output reports numerical path failure without error stop; invalid input
still stops with a diagnostic.

Set `graphical_lasso%mode='lars'` or `graphical_lasso_cv%mode='lars'`
to use these paths in sparse inverse-covariance block updates. Each block
uses alpha_min=alpha/(n_features-1) and 500 inner steps; outer max_iter and
tol retain their existing meanings. enet_tol applies to CD only.

The Gram interface shares the existing native Cholesky homotopy backend.
At machine epsilon, rank-deficient full paths can differ from sklearn's
incremental BLAS/LAPACK factorization, including knot counts; increase eps
for poorly conditioned problems. Reference checks use eps=0.1 for full
underdetermined paths and machine epsilon for their early knots. Exactly
duplicate columns can select interchangeable active representatives: the
validation checks merged coefficients and every prediction knot in these
cases rather than claiming identical coefficient allocation.


## Direct and Gram orthogonal matching pursuit

`orthogonal_mp` and `orthogonal_mp_gram` are exported by `sklearn_omp_paths`,
`sklearn_linear_model` and `sklearn`. The existing OMP estimator and its CV
estimator keep their separate interfaces/backends. These functions implement
sklearn 1.6.1's Cholesky pursuit algorithms, including atom permutations,
dependent-atom stopping and residual-tolerance solves.

```fortran
use sklearn, only: dp,orthogonal_mp,orthogonal_mp_gram,omp_result
type(omp_result) :: fit
! X is (samples,features); y may be a vector or a target-column matrix.
fit=orthogonal_mp(x,y,n_nonzero_coefs=3,return_path=.true.)
fit=orthogonal_mp(x,y,tol=.01_dp,precompute='auto')
! For vector Xy, norms_squared is scalar; for a matrix it is a vector.
fit=orthogonal_mp_gram(gram,xy,tol=.01_dp,norms_squared=target_norms)
```

`orthogonal_mp` defaults to precompute=false and max(floor(n_features/10),1)
atoms. `precompute` accepts a logical or the string 'auto', which selects
Gram mode when n_samples > n_features. `orthogonal_mp_gram` defaults to
floor(n_features/10) atoms, retaining source's zero-count diagnostic for
fewer than ten features. Specify n_nonzero_coefs or tol in that case.

`tol` is an optional finite nonnegative squared residual tolerance; it
overrides the sparsity count and permits up to n_features active atoms.
A supplied count must be positive; without tol it cannot exceed n_features.
Gram tolerance solves require norms_squared for each target. Target norms
are checked for length and finiteness only when tol uses them. Inputs are
finite real64 arrays; Gram must be feature-square with matching correlations.
The algorithm assumes a Gram matrix from the intended dictionary; it does
not run a separate global PSD/symmetry test. A selected nonpositive first
Gram diagonal is diagnosed instead of attempting an invalid factorization.
No centering or column normalization is performed. All inputs are retained.

The owned `omp_result` has coefficients(features,targets), n_iter(targets),
premature(targets) and gram_used. Results retain a target dimension even
for a vector response or one feature. Request return_path=true to allocate
path(features,targets,max(n_iter)); otherwise path is unallocated. Target k
uses path(:,k,:n_iter(k)); later columns are zero padding. Zero targets can
return zero iterations and empty paths. Premature flags replace warning
objects and describe native dependent/repeated/weak-atom termination.
They can differ from source warning emission at exact-zero tolerance because
residual roundoff determines whether the tolerance is met first.

The result record intentionally retains independent full target paths and
iteration counts: source 1.6.1 can truncate/fail for ragged multi-target
paths and omits requested iteration counts in orthogonal_mp's precomputed
route. Reference checks use separate source target solves and record these
storage/wrapper adaptations. Finite correlations/norms, dimension checks and
nonpositive first-pivot diagnostics are explicit native guard contracts.

At rank deficiency, native and BLAS/LAPACK full paths can differ in their
last steps or nonunique coefficients. Reference certificates compare the
common path prefix and verify reconstruction to backward error for extra
steps after spanning a wide dictionary. Exactly duplicate atoms use merged
coefficients and prediction-path certificates. These limitations do not
claim identical source coefficient allocation, stopping flags or final knot
counts on numerically degenerate data. See example/omp_paths.f90.


## Elastic-net and Lasso coordinate paths

`enet_path` and `lasso_path` are exported by `sklearn_coordinate_paths`,
`sklearn_linear_model` and `sklearn`. The dense forms take finite real64 arrays.
Vector y selects scalar elastic net; matrix y selects the coupled multi-task
L2,1 penalty, including for a one-column matrix. No centering or intercept
fitting is performed. Prepare X/y before calling when an intercept is needed.
CSR vector path solves, sample weights and implicit centering are described
in the sparse-path section below.

```fortran
use sklearn, only: dp,enet_path,lasso_path,coordinate_path_options,coordinate_path_result
type(coordinate_path_options) :: options
type(coordinate_path_result) :: path
options%l1_ratio=.5_dp
options%selection='random'; options%random_state=42
path=enet_path(x,y,options)
path=lasso_path(x,y,options,alphas=[.1_dp,.03_dp,.01_dp])
! Vector coefficient slice: path%coefficients(1,:,alpha_index)
```

Options default to l1_ratio=.5, eps=.001, n_alphas=100, tol=1e-4,
max_iter=1000, random_state=0, selection='cyclic', precompute='auto' and
positive=false. Selection is cyclic or random. Each alpha advances the shared
NumPy-compatible legacy RNG and initializes a fresh source-style xorshift
coordinate state; coefficients warm-start from the preceding alpha. The
integer seed is local and deterministic; Python global/object RNGs are not
exposed. Lasso fixes l1_ratio=1 regardless of the options field.

The scalar objective is ||y-Xw||^2/(2*n) + alpha*l1_ratio*||w||_1 +
alpha*(1-l1_ratio)*||w||^2/2. For matrix targets, replace ||w||_1 by the sum
of coefficient-vector L2 norms across features and use Frobenius norms.
Positive coefficients are supported only for vector targets, following source.
Zero-norm columns retain supplied initial coefficients because the source
coordinate kernels skip those columns, including with positivity requested.

Explicit alphas are finite, nonnegative and sorted descending; duplicates and
an empty array are retained. Without alphas, n_alphas>=1 geometrically spaced
values run from max_j ||Xy(j,:)||_2/(n*l1_ratio) to that maximum times eps.
The grid is constant 1e-15 if the maximum is at most float64 resolution.
A positive finite eps may exceed one, retaining source's increasing automatic
grid. l1_ratio=0 requires explicit alphas. Mixing is in [0,1], max_iter is
nonnegative and tol is finite/nonnegative. Source's zero-sweep convention is
retained: max_iter=0 returns unchanged initial coefficients, n_iter=1,
unconverged state and the initialized (1+tol)/n gap for each alpha.

precompute is 'auto', 'true' or 'false' in the options record. Auto selects
Gram setup for n_samples>n_features. Optional gram(:,:) overrides that mode;
it must be feature-square, finite and pass source's sampled entry check
(atol=1e-5, rtol=1e-7). Optional xy is a feature vector for vector y and a
(features,targets) matrix for matrix y. It is validated for finite/nonempty
values even when unused, but its shape is checked only when Gram setup uses
it. Without Gram setup, caller xy is dropped, matching _pre_fit. Matrix
targets always use the grouped solver, even if Gram setup supplies their
automatic grid. No separate global Gram PSD/symmetry test is imposed.

Optional coef_init is a feature vector or a (targets,features) matrix.
All inputs, including initial coefficients and explicit alphas, are read-only
and copied as needed. Copy/check-input/verbosity flags and arbitrary kwargs
are represented by this checked owned interface. Native finite/shape/convex
penalty and coordinate-denominator guards are identified in validation.

`coordinate_path_result` holds alphas(:), coefficients(target,feature,alpha),
dual_gaps(:), n_iter(:), converged(:), dual_tolerance and backend
('direct', 'gram' or 'multitask'). A vector response retains one target axis.
Dual gaps and dual_tolerance are normalized by n_samples. Scalar kernels use
strict gap<tol*||y||^2; the grouped kernel uses <=. Thus an exactly zero target
can exhaust scalar iterations while the corresponding one-column grouped
problem stops immediately. Converged flags replace warning objects.

Floating-point stopping metadata is not always portable between the native
and BLAS/LAPACK implementations. At the zero-model threshold, a coefficient
near machine zero can add a source/native sweep. With zero L1 penalty, a
zero-versus-near-zero gradient can change the dual scaling discontinuously,
so raw gap values, warnings and iteration counts can differ substantially.
The reference suite keeps all coefficient and alpha comparisons direct.
It separately certifies differing stopping metadata using zero-model KKT
conditions or independent ridge/least-squares optimality gaps within the
requested tolerance, retaining both source and native values in its report.
These cases do not claim identical raw dual gaps or stopping counts.
See example/coordinate_paths.f90.


## Sparse elastic-net and Lasso paths

`enet_path` and `lasso_path` accept native csr_matrix X with a real64 target
vector. They retain coordinate_path_options and coordinate_path_result from
the dense interface; result.backend is 'sparse'. CSR is transposed once to
private compressed-column storage. Training uses stored entries and O(n+p)
work vectors; it never expands the design or precomputes a dense Gram matrix.
Requested coefficient-path storage remains O(p*n_alphas). Grouped matrix
targets require the dense path API, matching source's sparse limitation.

```fortran
use sklearn, only: dp,enet_path,coordinate_path_options,coordinate_path_result
use sklearn_sparse, only: csr_matrix
type(csr_matrix) :: x
type(coordinate_path_options) :: options
type(coordinate_path_result) :: path
! x is a validated CSR design; y and sample_weights have n_rows entries.
path=enet_path(x,y,options,alphas=[.1_dp,.03_dp],sample_weight=sample_weights)
path=enet_path(x,y,options,x_offset=offsets,x_scale=scales)
```

Optional sample_weight(:), x_offset(:) and x_scale(:) expose the source
sparse coordinate kernel's weighting and implicit-centering parameters.
Weights are passed through without normalization. With weights s and
m=x_offset/x_scale, the canonical-data objective is
sum(s*(y-(X-m)w)^2)/(2*n) + alpha*l1_ratio*||w||_1 +
alpha*(1-l1_ratio)*||w||^2/2. Default weights are one and default m is zero.
These are caller-supplied parameters; y is not centered automatically and X
is not divided by x_scale. Offsets require finite, nonzero scales of the
feature length. A scale argument without offsets is ignored, as in source.
Finite signed weights are retained for source compatibility; conventional
convex regression uses nonnegative weights and canonical CSR storage. Zero
weights use source's guarded weighted residual-norm calculation.

Sparse _pre_fit forces precomputation off. gram and xy are discarded even
when options.precompute='true'; xy still receives the source's initial
finite/nonempty check. An ignored Gram need not be square or finite. Sparse
automatic alpha grids use the raw, unweighted, uncentered X.T*y, retaining
sklearn 1.6.1's public-path behavior even when weights or offsets are present.
Explicit alpha paths do not compute unused raw correlations. All original
control/default/warm-start/positivity/random-coordinate/zero-sweep semantics
are retained. Inputs and all CSR storage arrays are preserved bit for bit,
including ignored arrays containing NaNs.

CSR conversion preserves unsorted input entries, explicit zeros and duplicate
storage. This deliberately reproduces the pinned source's raw CSC behavior:
column norms sum stored-entry squares rather than the square of a duplicate
sum. For unweighted centered columns, the source's uint32 implicit-zero count
wraps if a column stores more entries than n_rows. Weighted normalization
uses a different accumulation, so all-one weights can differ from omitted
weights for noncanonical input. These are source storage quirks, not new ML
algorithms or a claim of the conventional logical-matrix objective for raw
duplicates. Supply canonical CSR for ordinary sparse regression.

Native CSR structure/integer-capacity checks, finite data/weights/means,
weight/offset/scale lengths, nonzero scales and nonzero coordinate denominators
provide controlled diagnostics where source kernels can access invalid buffers
or produce undefined arithmetic. These constraints are identified separately
in the reference record. See example/sparse_coordinate_paths.f90.


## Public ridge regression solvers

`ridge_regression(x, y, alpha, options, sample_weight)` returns an owned
`ridge_solution`. Import it and `ridge_solver_options` from `sklearn` or
`sklearn_linear_model`. Dense real64 and CSR designs support vector or matrix
responses and scalar or per-target penalty vectors (length one broadcasts).
Coefficients always have shape `(n_targets,n_features)`, including one target.
By default it fits no intercept; SAG supports direct intercept fitting through
`options%return_intercept`, with results in `fit%intercept`. Other solver
choices reject that option.

Options: `solver='auto'`, `tol=1e-4`, `max_iter=-1` (source default),
`positive=.false.`, `random_state=0`, `return_intercept=.false.`. Supported
solvers are dense `svd`, dense/CSR `cholesky`, `sparse_cg`, `lsqr`, `sag`,
`saga`, and positive `lbfgs`. Auto selects Cholesky for dense, CG for CSR,
SAG for direct intercept fitting, and L-BFGS-B for positive fitting. L-BFGS-B requires positivity;
other solvers reject it. Finite nonnegative sample weights of length n rescale
rows by their square roots, without normalization, for deterministic solvers.
SAG/SAGA instead multiply sample gradients directly, including finite signed
weights as source behavior; no convexity claim is made for signed weights. Penalties must be finite
and nonnegative. Input arrays and sparse storage are copied.

`n_iter` matches source LSQR/SAG/SAGA counts; other solvers use -1 for source None.
`native_iterations` additionally records CG/L-BFGS-B iterations. `stop_code`
records LSQR's 0-7 status or 1 for a dense primal Cholesky fallback to SVD.
`converged` is a native diagnostic: LSQR codes 1,2,4,5 indicate convergence;
LSQR zero targets also converge without iteration. LSQR code 0 otherwise reports no
iteration/stopping certificate. Direct solvers report successful completion.
Cholesky selects the smaller primal/dual Gram matrix; CG and LSQR use
matrix-vector products without a dense design or Gram for CSR. Requested
coefficient arrays still require O(n_targets*n_features) storage.

The pinned sklearn dual-CG route ignores a supplied iteration cap; this
behavior is retained. SVD uses its absolute 1e-15 singular-value cutoff.
Cholesky preserves the source's dense primal SVD fallback and common-penalty
dual least-squares fallback. Floating-point singularity decisions and iterative
stopping near a tolerance boundary can vary between numerical backends.
Scalar weight broadcasting, estimator integration and general sparse formats
remain unimplemented. This is a subset
of sklearn's public function, not an additional extension algorithm.
See `example/ridge_solvers.f90`.


SAG/SAGA ridge details: the native implementation retains sklearn 1.6.1's
sample-with-replacement xorshift draws seeded from legacy NumPy RandomState,
per-sample gradient memory, number-seen denominators, automatic Lipschitz
steps, coefficient scale factors and just-in-time sparse updates. Scale resets
occur below 1e-9 and at each epoch boundary. CSR input is never densified;
working storage is O(nnz+n_samples+n_features), plus owned target and
coefficient matrices that scale with the number of targets.
The default stochastic epoch cap is 1000. Integer random seeds must fit a
nonnegative native integer. Integer seeds restart identically for each target,
as in the source public ridge function.

Direct intercept fitting requires SAG. Sparse intercept updates use the source
0.01 decay; dense updates use 1. `intercept` is an owned per-target vector,
zero when direct fitting is not requested. Stochastic `converged` follows the
source coefficient-only relative-change test; it does not certify intercept
optimality. In particular a zero design can stop after one epoch while the
intercept is still changing. A zero epoch cap retains zero coefficients and
source's reported count of one, with native convergence false. `stop_code`
remains zero for these solvers; use `converged` and `n_iter`. Python warning
emission is not reproduced. Zero Lipschitz constants and SAG's unit
step-times-scaled-penalty case are rejected explicitly. These cases also fail
in the pinned source. See `example/ridge_stochastic.f90`.


## Public streamed OPTICS graphs

`compute_optics_graph(x,min_samples,max_eps,metric,p,distance)` returns an
owned `optics_graph_result`. Import it from `sklearn` or `sklearn_cluster`.
`x` is a finite dense or CSR real64 feature matrix, or a square nonnegative finite
matrix with `metric='precomputed'`. The low-level function permits asymmetric
precomputed matrices and nonzero diagonals, following sklearn. Dense estimator
inputs retain the existing symmetry/zero-diagonal validation.

Integer `min_samples` must be between 2 and n_samples. A real64 fraction in
[0,1] resolves to max(2,floor(fraction*n_samples)). `max_eps` defaults to
positive infinity. Named metrics are Minkowski (default), Euclidean/l2,
squared Euclidean, Manhattan/cityblock/l1, Chebyshev and cosine. Minkowski p
(default 2) must be positive; infinity is supported. A supplied `distance`
procedure is dense-only; it overrides the metric name and accepts two real64 row vectors,
returning a finite nonnegative distance. It can capture metric parameters.
General metric_params mappings, tree/index search backends and
parallel execution remain untranslated. The function uses brute neighbors;
the estimator retains its previous supported distance conventions.

Results contain `ordering`, `core_distances`, `reachability`, `predecessor`,
resolved `min_samples` and `all_unreachable`. Indices are one-based;
predecessor -1 denotes no predecessor. Infinite core/reachability values
are retained. The boolean replaces the source's all-unreachable warning.
The graph can be passed directly to `cluster_optics_dbscan` or
`cluster_optics_xi`, allowing repeated extraction without rebuilding distances.

Dense graph computation uses row providers and a bounded max heap for the
k-th neighbor. Additional dense graph/distance working storage is O(n_samples),
without an n-by-n distance allocation. Caller-provided
precomputed matrices already require quadratic storage. Brute computation
still requires quadratic distance work and neighbor selection; no approximate
neighbor search is used. Decimal-rounding overflow becomes infinity without
triggering floating-point traps, matching the pinned source result.

Graph order and predecessor ties can be sensitive to numerical backends.
Brute Euclidean operations reuse the attributed native BLAS accumulation
helpers. Scalar Minkowski distances use native arithmetic; last-bit differences
between sklearn's core-distance backend and SciPy's update backend can change
an ordering tie and subsequently a reachability value. The validation defaults
to strict source output comparison. Its explicit `--allow-rounding-certificates`
option retains four reference configurations whose native permutation,
predecessor edges and all selection/update states are replayed using sklearn's
own radius queries and reachability updater within recorded roundoff bounds.
Core distances always remain direct source comparisons. Reachability in those
cases is checked against source replay along the native permutation, and the
report retains the difference from the original source result. These cases
are not counted as exact source ordering matches; downstream extraction near
such boundaries can differ. Precomputed graph comparisons never use this
exception. See `example/optics_graph.f90`.


## Blocked Ledoit-Wolf shrinkage

`ledoit_wolf_shrinkage(x,assume_centered,block_size)` returns a real64 scalar.
Import it from `sklearn` or `sklearn_covariance`. Input is a nonempty finite
real64 matrix. `assume_centered` defaults to false and `block_size` to 1000;
block sizes must be positive. A single feature returns zero without unused
moment arithmetic. One sample is accepted; Python warning emission is not
reproduced.

The implementation follows sklearn 1.6.1's full/remainder block traversal,
centered second/fourth moments, beta/delta clipping and zero-beta shortcut.
It copies input and needs O(n_samples*n_features + min(block_size,n_features)^2)
working storage, without a full feature cross-moment matrix when blocks are
smaller than the feature count. Computation still scales quadratically with
features. Large finite data can yield a quiet NaN, following source overflow
behavior. The function temporarily disables IEEE halting and restores every
original flag and mode, including preexisting state.

`ledoit_wolf` now has a `block_size=1000` component and uses this coefficient.
It computes precision once, after shrinkage. The estimator still materializes
its covariance and precision matrices. As in source, it applies the computed
coefficient without an additional range clamp: roundoff can produce a tiny
negative value for one-sample rank-one data. Estimator fitting requires finite
computed shrinkage and remains subject to the existing covariance/pseudoinverse
working range. See `example/blocked_shrinkage.f90`.


## Public Ward trees

`ward_tree(x,connectivity,n_clusters,return_distance)` returns an owned
`hierarchy_result`. Import it from `sklearn` or `sklearn_cluster`. `x` is a
finite real64 matrix with samples in rows, or a real64 vector interpreted as
one feature. Optional connectivity accepts a square real64 matrix, a logical
matrix or `csr_matrix`. Sparse connectivity is processed without dense
conversion; duplicates, unsorted entries and explicit zeros are supported.
Numeric entries are added to their transpose before nonzero topology is used,
so opposite weights can cancel. Native connectivity entries must be finite.

Without connectivity, at least two samples are required and the full tree is
built using the source nearest-neighbor chain, Ward distance updates, stable
height sorting and union-find relabeling. As in source, n_clusters is ignored
in this mode. With connectivity, symmetrized connected components are counted;
one closest Euclidean edge is added between every pair of original components.
Moment-based Ward inertias and lexicographic heap entries then build a full
tree or a partial forest. n_clusters defaults to one; zero is the native
sentinel for source None, and positive values must not exceed sample count.
A structured single sample is supported.

The result contains `children`, `parents`, `distances`, `n_leaves`,
`n_connected_components`, `structured` and `connectivity_completed`. Child and
parent node IDs are one-based: leaves are 1 through n, and merge k creates
node n+k. Unstructured parents are an empty vector representing source None.
Structured parents include all retained nodes and each forest root is its own
parent. Empty children retain shape (0,2). Distances are populated only with
return_distance=true; otherwise their vector is empty. Metadata records the
original component count, with a boolean replacing source completion warnings.
Warnings for ignored unstructured cluster counts are not emitted.

Unstructured distance storage is condensed and quadratic in sample count.
Structured storage uses adjacency lists, moments and a dynamically growing
candidate heap; dense fill can still require quadratic space. CSR setup uses
linear work in stored entries plus sample count, and lists grow amortized.
The public function restores all IEEE flags and halting modes. Generated
nonfinite distances/inertias are rejected with controlled diagnostics. Ward
estimator fitting reuses this builder as described below. See
`example/ward_trees.f90`.


## Connectivity and threshold controls for fitted hierarchical clustering

`agglomerative_clustering` and `feature_agglomeration` reuse `ward_tree` when
linkage='ward' and `linkage_tree` for single, complete or average linkage. Assign
exactly one optional connectivity component:
`connectivity` (dense real64), `connectivity_mask` (dense logical) or
`connectivity_csr` (allocatable `csr_matrix`). The matrix is indexed by samples
for clustering and by input features for feature agglomeration. Deallocate it
to return to unstructured fitting. Sparse connectivity remains sparse during
fitting; disconnected graphs are completed as described above.

```fortran
type(agglomerative_clustering) :: model
model%connectivity_csr=csr_from_dense(graph)
model%compute_full_tree='false'
model%n_clusters=3
model%compute_distances=.false.
call model%fit(x) ! retains n_samples-3 merges
model%n_clusters=0
model%distance_threshold=2._dp
model%compute_full_tree='auto'
call model%fit(x) ! complete tree, cut at height 2
```

`compute_full_tree` accepts 'auto' (default), 'true' or 'false'. With connectivity,
auto builds the full tree when a distance threshold is supplied or n_clusters
is less than max(100,0.02*n_samples); otherwise it stops early. Without
connectivity the full tree is always built. For feature agglomeration this
heuristic uses the number of features as the tree's sample count.

`distance_threshold` is an optional allocatable scalar, initially absent.
Assign a finite nonnegative value and set n_clusters=0 to select it; otherwise
leave it unallocated and select a positive cluster count. Threshold mode
requires compute_full_tree='auto' or 'true'. Merges at heights equal to the
threshold remain split: n_clusters_ is count(distances_ >= threshold)+1.
The subsequent cut follows merge-node order, as in source.
Deallocate distance_threshold before returning to cluster-count mode.

`compute_distances` defaults to true to retain the earlier native API; sklearn's
estimator default is false. Setting it false returns an empty distances_
vector unless threshold mode requires distances. Refit clears stale distance
storage. These controls also apply to feature fit_transform; mean, median and
max pooling and inverse maps use the fitted n_clusters_.

Both estimators report n_clusters_, n_leaves_, n_connected_components_ and
n_features_in_. Native compute_full_tree_ records the chosen build mode and
connectivity_completed_ replaces a Python completion warning. Estimator labels
remain zero-based in first-sample/feature order. Estimator children_ remain
zero-based (unlike the public ward_tree result); source merge order is retained.
Successful hierarchical fitting restores IEEE flags and halting modes. Cutting the
hierarchy uses path-compressed parent links with linear working storage.
Unstructured fitting uses condensed quadratic distances; structured graph fill
can still become quadratic. At least two samples/features are required.

Connectivity and distance_threshold controls support all four linkages.
Single linkage preserves the source's full-child-tree/partial-parent contract
when compute_full_tree selects early stopping, as described below.
Callable connectivity, caching and non-real64 feature arrays are not implemented.
See `example/structured_ward.f90` and `example/connected_linkage.f90`.


## Single, complete and average linkage trees

`linkage_tree(x,connectivity,n_clusters,return_distance,linkage,affinity)` returns
`hierarchy_result` through `sklearn` or `sklearn_cluster`. Its counterpart is
sklearn 1.6.1's `cluster._agglomerative.linkage_tree`; this native interface
implements its single, complete and average algorithms. `linkage` defaults
to 'complete'. Matrices/vectors and dense real/logical/CSR connectivity use the
same eight typed forms as ward_tree. Tree child/parent IDs are 1-based, while
fitted estimator children remain 0-based. Both input arrays are unchanged.

Without connectivity, complete/average trees use condensed distances and
nearest-neighbor chains; single linkage streams a distance frontier with linear
working storage. Stable height ordering and union-find relabel the tree.
n_clusters is ignored, as in source. With connectivity, sparse neighbor maps
and a distance-only heap build complete/average hierarchies; single linkage
uses a sparse Kruskal spanning tree. Complete linkage takes the
maximum for shared neighbors. Average linkage weights shared distances by
cluster sizes; a distance present in only one map is copied unchanged. Stale
edges are discarded, and original component pairs receive their closest
connection before merging. Cost-only heap ties follow the tested CPython
3.13.3 source ordering, including heaps larger than 2,500 entries.

`affinity` defaults to 'euclidean'. Without connectivity, supported names are
'euclidean'/'l2', 'manhattan'/'cityblock'/'l1', 'cosine', 'chebyshev',
'sqeuclidean', 'minkowski' (source default p=2) and 'precomputed'. With
connectivity, source paired_distances permits only the Euclidean/Manhattan
aliases, cosine and precomputed routes. Other connected names are rejected.
The estimators select these through `metric` (default 'euclidean'); Ward
requires that exact metric name, as in source. Unstructured single linkage also
accepts 'p' (default p=2) and 'infinity' through linkage_tree only; sklearn's
fitted estimators reject those two aliases, and the native types do likewise.

Precomputed input must be square and finite. Without connectivity only the
upper triangle is consumed. With connectivity, original directed row entries
are consumed; symmetry, a zero diagonal and nonnegative entries are not imposed.
Cosine input cannot contain zero vectors. Callback affinities and other SciPy
metric names are not implemented. NumPy's paired row-norm and pairwise sum
orders are retained, including the rounding used by threshold comparisons.
Unstructured cosine uses the SciPy scalar convention; structured paired cosine
uses half the squared distance between normalized rows.

With connectivity, complete/average n_clusters must be less than sample count;
single linkage also accepts one cluster per sample. Zero/omission requests the
full tree. sklearn 1.6.1 fails for empty structured complete/average trees, and
the native function gives a controlled diagnostic. A fitted estimator can
still select one cluster per sample when it builds a full tree and cuts it.
At least two samples are required except for single linkage with explicit
connectivity and a one-by-one precomputed matrix, which source supports.
Fitted estimators still require two samples/features. Distances are empty
unless requested, with the metadata/IEEE-state contract of ward_tree. Generated
values outside finite working range are rejected. Graph fill can still require
quadratic storage.

## Single-linkage spanning trees

For Euclidean/Manhattan/Chebyshev named metrics (and applicable aliases),
unstructured single linkage follows sklearn's mst_linkage_core and preserves
oriented child roots. Cosine, squared Euclidean and precomputed inputs follow
the SciPy fallback convention, which sorts the two child roots. The native
fallback also streams distances rather than allocating a condensed matrix;
precomputed input still requires its supplied dense matrix. All routes retain
source merge ordering, not a forced ascending child convention.

Connected single linkage completes components using the selected metric,
creates sorted sparse rows, then runs stable Kruskal union-find over all
directed stored edges. The chosen MST edges return to CSR row/column order,
then stable height order, before hierarchical labeling. Working storage is
O(n_samples + stored_edges), excluding the supplied feature/distance matrix;
component completion can add dense graph fill. Stable sorting reuses an
internal native merge-sort helper, without a new runtime dependency.

As in source, stored zero distances are temporarily replaced by real64 epsilon
before spanning-tree selection. Selected values exactly equal to epsilon are
then reset to zero, including genuine positive epsilon distances. Values
smaller than epsilon and asymmetric/signed precomputed entries retain source
selection behavior. This rule is specific to connected single linkage.

A connected n_clusters request truncates parents to
n_samples+(n_samples-n_clusters) nodes, but children still contains all
n_samples-1 merges and requested distances still contains all merge heights.
Later children can therefore refer to node IDs beyond the partial parent
array. Fitted labels use only the retained parent forest. compute_full_tree_
records the source's requested/auto selection even when single linkage builds
the entire MST and child tree. See `example/single_linkage_trees.f90`.

## Weighted multioutput KernelRidge

`kernel_ridge%fit(X,y[,sample_weight])` accepts dense or CSR features,
vector or matrix targets, and scalar or vector training weights. Weights must
be finite and nonnegative; zero is supported. `alpha` is finite and nonnegative.
Allocated `alpha_values` overrides it and must contain one value or one per
target. `predict` returns a vector for single-target fits; `predict_multi`
returns a matrix for either target rank. Both accept dense or CSR queries.
`score` supports vector/matrix targets and optional vector sample weights.
`dual_coef_multi_` stores every target; `dual_coef_` mirrors its first column.
Fitted inputs and coefficients are owned copies. Metadata includes
`n_samples_fit_`, `n_features_in_`, `n_targets_`, `sparse_fit_` and `used_lstsq_`.

Kernels are linear, rbf, poly/polynomial, sigmoid, cosine, laplacian,
additive_chi2, chi2, precomputed, callable and gp. Set `kernel_function` for a
row callback or `kernel_object` for a GP kernel. `gamma=-1` represents None;
chi2 requires an explicit nonnegative gamma, matching the working sklearn
1.6.1 path. CSR precomputed, GP and chi-square inputs are rejected. CSR named
and callback kernels retain sparse training storage with dense row scratch;
the Gram matrix and solve still require quadratic sample storage. There is
no sparse-time performance guarantee.

Training callback kernels use the shared pairwise dispatch's symmetric
identical-input contract. Predicting on the model's own stored `x_fit_` or
`x_fit_csr_` preserves that identity; an independent query uses cross-kernel
evaluation. This matters for asymmetric callbacks. Owned storage does not
provide Python's borrowed-input mutation behavior.

Equal penalties share a positive-definite solve with a minimum-norm SVD
fallback when factorization fails. Unequal penalties solve each target
separately and reject failed positive-definite systems, following sklearn's
separate-target branch. Positive solves consume the upper triangle, including
asymmetric precomputed kernels; predictions consume the full query matrix.
Successful fit/predict preserve IEEE flags and halting modes and reject
nonfinite working matrices/solutions. Weighted KernelRidge is also supported
by the existing ensemble base-estimator dispatch.

Exactly singular zero-penalty systems can select different factorization
paths across native arithmetic and SciPy. Material coefficient, prediction
and score differences are possible. `used_lstsq_` reports the native path.
The reference validator is strict by default. Its explicit
`--allow-singular-certificates` mode checks singularity, backward error or
minimum-norm solutions, kernel multiplication and score consistency for
these cases; those certificates do not establish sklearn output equality.

## Weighted multioutput Dummy baselines

`dummy_classifier` and `dummy_regressor` accept dense or CSR feature inputs and
vector or matrix targets through `fit`. Features are ignored: zero columns,
nonfinite feature values and a different query feature count are permitted,
as in sklearn. CSR feature adapters validate their storage without densifying.
Regressor targets are dense. Classifier `fit` also accepts CSR targets with
finite integral stored labels in default-integer range, for either feature
representation and scalar/vector fit weights. Raw entries are converted to
column storage without coalescing: duplicate entries and explicit zeros affect
class counts. Implicit zero is inserted before other classes, including negative
labels. The empty-column weighted bincount path retains source integer
truncation of the implicit-zero mass, including resulting NaN priors.

`sparse_output_` is true after CSR classification fits except `uniform`, which
follows source's dense fallback and sums duplicate target entries. Dense refits
reset the flag. `predict_csr(x)` returns owned CSR predictions; this adapts the
source's CSC result to the package's CSR container. Existing `predict` and
`predict_multi` return dense views of the same predictions. `score` also accepts
CSR targets and uses the shared subset-accuracy contracts and diagnostics.

Sparse `prior`/`most_frequent` predictions retain source's winning **class index**
rather than the corresponding label. Sparse `stratified` fixes each column's
nonzero count to the truncated query count times nonzero probability, samples
row positions without replacement, and uses a separate reset integer-seeded
uniform stream for nonzero labels. It differs from dense multinomial sampling.
Each column resets its streams, retaining source cross-column correlations.
Probability methods continue to use the ordinary fitted class distributions.

Prediction keeps fitted classes unchanged. The source sparse stratified helper
can mutate a multioutput model's class arrays by inserting zero, without updating
its priors; later predictions can fail. The native immutable-query interface
explicitly replaces that side effect with owned sampling storage. Numerical
comparisons use fresh fitted source copies per operation, and separate probes
record the source mutation and subsequent failure. This is a storage/state
adaptation; no additional learning strategy is introduced.

Both fits accept optional finite vector `sample_weight`, including signed and
zero weights. Classifier fits also accept scalar weights. Regressor scalar
weights are rejected, matching sklearn 1.6.1's initial length check. Weighted
means reject zero total weight. Weighted median/quantile use the lower weighted
percentile, skipping leading zero weights at quantile zero; all-zero weights
select the largest observation. Unweighted percentiles use linear
interpolation. Signed percentile weights retain the source cumulative-sum and
binary-search behavior, even when the cumulative weights are nonmonotone.
Percentile sorting reuses the package's NumPy-compatible index-ordering helper;
tie order is observable when signed weights make that cumulative vector
nonmonotone.

Quantiles preserve sklearn's conversion to a percentage and back to a fraction
before interpolation or cumulative-weight search. Its rounding can select a
different observation exactly at a weighted boundary, even with positive
weights.

Use `predict` for one output and `predict_multi` for any fitted output count.
Regressor `constants_` stores all fitted constants; `constant_` mirrors the
first. Allocated `constant_values` supplies per-output constants for the
constant strategy. Otherwise scalar `constant` applies to one output only.
Regressor prediction uses fitted constants, independent of later configuration
changes. Classifier `distributions_(:)` holds owned `classes` and `prior`
vectors per output; legacy `classes_`, `class_prior_` and `n_classes_` mirror
the first output, and `n_classes_multi_` records all sizes. `n_outputs_` and
`n_features_in_` are available on both types.

`predict_proba` returns one matrix for a single-output classifier.
`predict_proba_multi` returns owned `dummy_probability(:)` objects, each with
a `values(:,:)` matrix; `dummy_class_distribution` and `dummy_probability` are
storage helpers, not additional estimators. The classifier freezes its strategy
at fit. Zero-total-weight class priors can be NaN or infinite, matching source
normalization; deterministic prediction uses NumPy's first-NaN argmax rule.
Stratified prediction rejects invalid probability vectors.

Integer `random_state` uses the shared private NumPy RandomState-compatible
generator: uniform labels use bounded integer draws, and stratified labels use
sequential binomial multinomial draws. Each prediction call recreates that
integer-seeded state, including across multiple outputs, without changing the
Fortran global RNG. The existing typed defaults remain `random_state=0`,
`quantile=0.5` and scalar `constant=0`; Python's None/global-RNG defaults are
not represented. Seeds fit a nonnegative default Fortran integer.

`score` accepts optional vector score weights, regression vectors/matrices,
classification vectors/one-column matrices, and binary indicator matrices
with subset accuracy. Multiclass multioutput accuracy remains unsupported,
matching sklearn. Weighted Dummy fits are supported by ensemble base dispatch;
the containing ensemble retains its own input and target restrictions.

## BernoulliNB raw feature mode

`bernoulli_nb%binarize=.false.` represents sklearn's `binarize=None`. Dense
and CSR `fit`, `partial_fit`, likelihood and prediction methods then use raw
feature values, including fractional and signed values. The default remains
`.true.`, applying the existing finite nonnegative `binarize_threshold`.
The installed sklearn 1.6.1 estimator rejects negative thresholds for both
dense and CSR training inputs; this restriction is retained. A disabled
threshold is ignored, including a stale nonfinite threshold value.

Raw CSR input preserves duplicate entries and explicit zeros. Enabled
binarization retains the existing per-stored-entry thresholding followed by
zero elimination. Therefore dense structural zeros and explicitly stored CSR
zeros can have different IEEE likelihood behavior when smoothing is zero.
Raw negative query values also preserve the signs of products with infinite
log odds. Negative smoothed feature counts yield NaN logs, as in source;
outputs are not clipped to a probability model's usual binary domain.

Streaming discrete NB counts now sum each batch before adding it to stored
counts. Dense feature counts use scalar reconstructions of the pinned
OpenBLAS counting order; singleton-class count reduction follows NumPy's
pairwise sum. These shared counting changes also apply to MultinomialNB and
ComplementNB. They add no BLAS/NumPy runtime dependency. Existing finite
finite signed sample weights, scalar Bernoulli alpha, priors, force_alpha and
typed error/range controls remain applicable. See
[the example](../example/raw_bernoulli.f90).

## Covariance functions

Import these names from `sklearn_covariance` or `sklearn`. An array first
argument selects a function; calls without that argument retain the existing
estimator constructor, for example `model=oas()` followed by `call model%fit(x)`.

```fortran
real(dp), allocatable :: covariance(:,:)
type(covariance_estimate) :: estimate
covariance = empirical_covariance(x, assume_centered=.false.)
covariance = shrunk_covariance(covariance, shrinkage=0.1_dp)
estimate = ledoit_wolf(x, assume_centered=.false., block_size=1000)
estimate = oas(x, assume_centered=.false.)
! estimate%covariance and estimate%shrinkage own the Python tuple results.
```

Rows of `x` are samples and columns are features. Empirical covariance uses
biased normalization by sample count. Its vector overload treats the vector
as one sample with multiple features, as sklearn does. Nonempty input is
required. This functional API permits NaN/Inf input and propagates source
nonfinite arithmetic; the existing estimator fit contracts are unchanged.

Ledoit-Wolf and OAS accept nonempty finite matrices, return the owned
`covariance_estimate` helper and do not compute precision. The block size must
be positive. One feature returns zero shrinkage and mean squared centered
values. Results exceeding finite working range are rejected. These functions
preserve caller IEEE flags and halting modes on successful return.

`shrunk_covariance(a, shrinkage)` accepts rank 2 through 15. The last two axes
must be square matrices; preceding axes select independent batches. Every
extent must be positive. Input must be finite, and shrinkage must be finite
and in [0,1], default 0.1. Matrices need not be symmetric or positive definite.
The result has the input shape and follows `(1-s)*a + s*trace(a)/p*identity`,
including source NaN/Inf outcomes when finite trace accumulation overflows.
Python's incidental nonsquare broadcasting and empty intermediate batch axes
are outside this typed interface. This batch API follows sklearn's existing
function and is not an algorithm extension.

## One-way ANOVA

Import `f_oneway`, `anova_sample` and `anova_result` from `sklearn`,
`sklearn_feature_selection` or `sklearn_univariate_selection`.

```fortran
type(anova_sample) :: groups(3)
type(anova_result) :: test
groups(1)=anova_sample(first_group)
groups(2)=anova_sample(second_group)
groups(3)=anova_sample(third_group)
test=f_oneway(groups)
! test%statistic and test%pvalue are owned per-feature vectors.
```

Each group is a finite nonempty real64 matrix or CSR matrix, with samples in
rows. Group sizes may differ; feature counts must match. Constructors own
copies of their inputs. CSR groups stay sparse during the calculation.
Two-group convenience calls `f_oneway(a,b)` accept two dense matrices or two
CSR matrices. The sample array permits arbitrary group counts and CSR-first
mixtures of dense/CSR groups. As in sklearn 1.6.1, a dense first group followed
by a CSR group is rejected because source intermediate arrays cannot broadcast
in place. Native vectors should be reshaped to one-column matrices; the pinned
sklearn/NumPy combination raises on its scalar intermediate for vector groups.

The implementation follows sklearn's sums-of-squares ANOVA, with no centering
rewrite, variance floor or replacement for undefined statistics. A single group
or insufficient residual degrees of freedom may return NaN. Constant groups
with different means can return infinite F and zero p-value. Finite input whose
arithmetic overflows propagates source nonfinite outcomes. Successful calls
preserve caller IEEE flags and halting modes. Python warning objects are not
returned. Use matrix inputs with matching feature counts; Python's incidental
cross-feature broadcasting is outside this typed contract.

Noncanonical CSR duplicates are retained: sklearn's `safe_sqr` squares each
stored value before reduction, so duplicate entries can give a different
statistic from a canonicalized or dense equivalent. Explicit zeros remain
valid. No source input is changed.

## Dictionary-learning functions and callbacks

Import `dict_learning`, `dict_learning_online`, `dictionary_learning_result` and
`online_dictionary_result` from `sklearn`, `sklearn_decomposition` or
`sklearn_dictionary`.

```fortran
type(dictionary_learning_result) :: batch
type(online_dictionary_result) :: online
batch=dict_learning(x, n_components=4, alpha=0.1_dp, method='cd')
online=dict_learning_online(x, n_components=4, alpha=0.1_dp, &
    method='cd', batch_size=3, random_state=7)
! Both own code and dictionary. batch also owns errors and n_iter.
! online additionally records n_iter and n_steps from the native estimator.
```

The batch function requires `x`, `n_components` and `alpha`. Optional arguments
are `max_iter` (100), `tol` (1e-8), `method` ('lars'), `dict_init`, `code_init`,
`callback`, `random_state` (native deterministic zero), `positive_dict` (false),
`positive_code` (false) and `method_max_iter` (1000). Online defaults are two
components, alpha=1, max_iter=100, return_code=true, batch_size=256,
shuffle=true, method='lars', tol=.001 and max_no_improvement=10. Its optional
initializer is `dict_init`. Set max_no_improvement=-1 for Python None; zero
components represents Python None (automatic feature count), not Python's
invalid integer zero. Python's global RNG, joblib parallelism and verbosity
controls are outside this typed serial interface.

`return_code=.false.` leaves `online%code` unallocated. When true, online codes
use `lasso_cd` or `lasso_lars` with the fitting penalty, as the source function
does; the estimator's independent default OMP transform is unchanged.
Initializers and returned arrays use owned copies. sklearn can alias and mutate
some supplied initializer arrays; that aliasing is not reproduced. Existing
initializer-pair, shape, nonnegative-control and positivity/solver restrictions
remain applicable. See the estimator contracts above.

The public abstract interfaces are:

```fortran
subroutine dictionary_callback(iteration,code,dictionary,errors)
  integer, intent(in) :: iteration
  real(dp), intent(inout) :: code(:,:),dictionary(:,:),errors(:)
end subroutine
subroutine online_dictionary_callback(step,cost,dictionary,a,b)
  integer(int64), intent(in) :: step
  real(dp), intent(in) :: cost
  real(dp), intent(inout) :: dictionary(:,:),a(:,:),b(:,:)
end subroutine
```

Pass a procedure with `callback=my_callback`, or associate the estimator's new
`callback` procedure-pointer field before `fit`. The caller must keep any
associated procedure and its host state alive. Offline indices are zero-based
and callbacks occur at iterations 0,5,10,... after the convergence test. Online
callbacks occur after each nonconverged full-fit minibatch, with a zero-based
int64 step. Partial fitting does not invoke them. The arrays are mutable live
views of current solver state; changes affect later steps. Shapes cannot be
changed and references must not be retained beyond the call. Online `a` and `b`
are sufficient statistics with shapes (k,k) and (p,k). These views replace
Python's arbitrary locals dictionary; callback return values and early-stop
requests are not part of the source callback contract.

Two numerical limits are explicit. At zero stopping tolerance, a roundoff-size
objective increase can change the final iteration, callback count and resampled
unused atoms across native/source backends. Such dictionary differences can
also change subsequent coding of new samples. At zero iterations, rank-deficient
SVD initialization can expose different null-space code columns. These are not
claimed as source output parity. The validation script is strict by default;
`--allow-roundoff-certificates` separately records independently checked
objective/reconstruction equivalence, null-code products and inactive-atom
limits. It does not widen comparison tolerances. Normal positive-tolerance
cases in the retained grid compare directly. Exact zero-input CD initialization
retains source identity warm codes and the corresponding L1 objective, even
when the initialized dictionary is zero.

## Dummy-feature and covariance-likelihood functions

`add_dummy_feature(x, value=1._dp)` is exported by `sklearn_preprocessing`,
`sklearn_stateless_preprocessing` and `sklearn`. It returns an owned dense
matrix or CSR matrix matching the input representation, with the constant as
its first column. Inputs must be finite, nonempty real64 matrices or valid
nonempty finite CSR storage. The scalar value must be finite; negative values
and signed zero are allowed. Native CSR indices and stored-entry counts must
remain within the package's default-integer capacity.

CSR output has sorted unique column indices. Duplicates are summed and
explicit zeros, including a zero-valued dummy in every row, are retained.
The input storage is unchanged. Canonicalization follows the pinned SciPy
conversion: it skips sorting if all rows were already ordered; otherwise
all rows are sorted before summing duplicates. An original index introsort
matches the observed SciPy/libstdc++ ordering of tied columns. This order is
observable with cancellation and overflow; other source backend versions may
choose a different tied-entry order. Finite duplicate entries may overflow to
Inf or NaN on coalescing, as in the source function. The operation preserves
caller IEEE flags and halting modes. CSC/COO storage classes are outside this
native CSR interface.

`log_likelihood(emp_cov, precision)` is exported by `sklearn_covariance` and
`sklearn`. Both arguments are real64 matrices of equal square shape. It returns
`(-sum(emp_cov*precision) + logdet(precision) - p*log(2*pi))/2`, using pivoted LU
for the determinant sign and logarithm. No symmetry or positive-definiteness
restriction is added: a positive determinant can give a finite result even for
a nonsymmetric or indefinite precision. A nonpositive determinant gives
negative-infinite logdet. NaN/Inf arithmetic propagates, and zero-by-zero inputs
return zero. Successful calls preserve caller IEEE flags and halting modes.
Python's incidental cross-shape broadcasting is outside this typed interface.

```fortran
real(dp), allocatable :: design(:,:)
real(dp) :: mean_log_likelihood
design=add_dummy_feature(x, value=1._dp)
mean_log_likelihood=log_likelihood(empirical_covariance(x), precision)
```

## Weighted Lloyd and Elkan KMeans

`kmeans`, `k_means` and the owned `kmeans_result` helper are exported by
`sklearn_cluster` and `sklearn`. The shared native Lloyd and Elkan solvers replace the
original unweighted, process-global-RNG KMeans implementation.

```fortran
type(kmeans) :: model
type(kmeans_result) :: result
model%n_clusters=3
model%n_init=0                  ! Python n_init='auto'
model%init='k-means++'          ! or 'random'
model%random_state=7
model%algorithm='elkan'         ! or the default 'lloyd'
call model%fit(x, sample_weight=weights)
result=k_means(x, 3, sample_weight=weights, random_state=7, algorithm='elkan')
! result%centers, labels, inertia, n_iter, n_init and converged own the result.
```

Dense real64 matrices and CSR matrices are accepted for fitting, prediction,
transformation and scoring. CSR training remains sparse; centers and query
distance outputs are dense. `predict` returns zero-based labels; `transform`
returns sample-by-cluster Euclidean distances; `score` is negative weighted
inertia. `fit_predict` and `fit_transform` accept optional sample weights.
The weight vector must be finite and match the number of samples. It is not
used to filter rows during assignment. Signed and zero weights follow the
source arithmetic when valid for the requested initialization: stochastic
initializers require finite nonnegative normalized probabilities, and random
initialization without replacement needs enough positive-probability rows.
Explicit initial centers permit all-zero weights and finite signed weights.

The class retains its legacy default n_init=10. Zero selects Python 'auto':
one run for k-means++ or explicit centers and ten for random initialization.
The free function defaults to auto, max_iter=300, tol=1e-4, init='k-means++',
algorithm='lloyd' and native deterministic random_state=0. Numeric restart
counts must be positive. An explicit center matrix always selects one run.
Use `model%initial_centers=centers` for persistent initialization or
`init_centers=centers` in the function. The legacy second positional matrix
argument to `model%fit(x,centers)` remains a per-call initializer; pass sample
weights by keyword to fit. Initializers must have shape (n_clusters,n_features).

The solver centers dense inputs internally, scales stopping tolerance by the
unweighted feature variance, relocates empty clusters using farthest rows,
checks strict label convergence before tolerance, and performs a final
assignment when needed. Restarts replace the best solution only for a lower
inertia and a different partition. It uses a private NumPy-compatible legacy
RNG advanced across restarts and never changes Fortran's process-global RNG.
The learned fields n_features_in_ and n_init_effective_ expose feature count
and effective restart count; converged_ retains the native stopping diagnostic.
Successful fitting preserves caller IEEE flags and halting modes. Nonfinite
input/controls and results outside finite working range are rejected.

Raw CSR duplicates and explicit zeros are retained, including the source's
representation-dependent norm and relocation arithmetic. The class does not
canonicalize input storage. The interfaces use owned copies; Python's copy_x
in-place roundtrip, scalar-weight broadcasting, named dataframe features,
callable initialization, verbosity and parallel execution are outside this
interface. Both algorithm='lloyd' and algorithm='elkan' are supported. Elkan
uses triangle-inequality pruning with per-sample upper bounds, a dense
(n_samples,n_clusters) lower-bound array and pairwise center bounds. It uses
Lloyd for one cluster, following sklearn's fallback. No Python warning object
is emitted by the Fortran interface. Prediction uses the ordinary nearest-center
assignment for either algorithm. At ties, Elkan's stored fit labels can therefore
differ from predict(x), as in sklearn; the bounds are retained through center
relocation and final assignment. BisectingKMeans now shares these kernels,
passing its absolute tolerance and retaining hierarchical prediction.

## Classification reports

`classification_report(y,p,labels,target_names,sample_weight,digits,output_dict,
zero_division)` returns an owned `classification_report_result`, exported by
`sklearn_metrics` and `sklearn`. Integer/logical label vectors and one-column
matrices support ordinary classification. Integer/logical indicator matrices,
CSR indicators and mixed dense/CSR indicator pairs support multilabel reports,
using the existing classification-metric storage contracts.

The result owns `labels`, `rows`, `n_class_rows`, `micro_is_accuracy`,
`target_names_mismatch` and `text`. Each `classification_report_row` owns its
name and contains precision, recall, f1_score, support and is_accuracy. Class
rows precede micro/accuracy, macro and weighted averages; multilabel reports
also include the samples average. Selected labels retain order and duplicates.
A micro row is shown as accuracy when all observed single-target classes are
included. The accuracy row's precision is sklearn's scalar output_dict value;
its f1_score is the value used by the text report. These can differ for repeated
selected labels. The row table preserves repeated names instead of Python dict
key replacement.

Default digits=2 controls fixed-point text only. `output_dict=.true.` suppresses
text generation and retains full-precision numeric rows; this is an owned row
table, not a Python dictionary. Digits must be nonnegative for either mode.
`zero_division` accepts 0 (default numeric behavior of Python 'warn'), 1 or quiet
NaN. Averages retain sklearn's NaN exclusion, support weighting and signed-zero
arithmetic. The text retains sklearn's support-type distinction: even without
weights, single-target problems with no matching true/predicted labels print
floating support. Weighted support uses shortest round-trip decimal text.

`target_names` is an optional character array; trailing Fortran padding is
trimmed. Without explicit labels its length must match the observed classes.
With explicit labels, a mismatch sets target_names_mismatch and class rows
follow sklearn's zip truncation, while averages still include all selected
labels. An empty target-name list or absent class names cannot render text;
output_dict mode supports empty labels/names and empty vectors. Logical labels
use False/True default names, while integer labels use their decimal values.

CSR indicators must have sorted unique column indices and stored ones, as in
the existing classification metrics. Raw duplicate CSR storage, string/object
class labels and Python warning objects are outside this native binding.
Successful calls preserve caller IEEE flags and halting modes. See
`example/classification_report.f90`.

## DistanceMetric factory

`distance_metric` and `get_metric` correspond to sklearn 1.6.1
`metrics.DistanceMetric.get_metric` and its float64 pairwise/conversion methods.
They are exported by `sklearn_metrics` and `sklearn`.

```fortran
type(distance_metric) :: metric
real(dp), allocatable :: d(:,:)
metric=get_metric('minkowski',p=2._dp,w=[1._dp,2._dp])
d=metric%pairwise(x,y)
metric=get_metric('seuclidean',v=[1._dp,4._dp])
d=metric%pairwise(x) ! upper triangle including the diagonal, then mirrored
```

Names are `euclidean`/`l2`, `minkowski`/`p`, `manhattan`/`cityblock`/`l1`,
`chebyshev`/`infinity`, `seuclidean`, `mahalanobis`, `hamming`, `canberra`,
`braycurtis`, `matching`, `jaccard`, `dice`, `kulsinski`, `rogerstanimoto`,
`russellrao`, `sokalmichener`, `sokalsneath`, `haversine` and `pyfunc`.
Minkowski accepts optional positive `p` and nonnegative finite `w(:)`; its
unweighted powers one, two and either infinity canonicalize as in Source.
Fractional positive powers and Source's NaN-power behavior are retained.
SEuclidean requires rank-one `v`; Mahalanobis accepts square `vi` or rank-two
`v`, with `vi` taking precedence. Covariance inversion uses partial-pivoted LU
and triangular solves, rejecting an exact zero pivot without an epsilon cutoff.
Variance/precision signs and nonfinite values follow Source rather
than imposing positive-definiteness checks.

`pairwise` accepts dense real64 and `csr_matrix` inputs in all four storage
combinations. Omit Y or pass the same target for self comparisons. CSR entries
are processed in their stored order, including explicit zeros, duplicates and
unsorted indices. This preserves Source behavior rather than merging entries.
Factory weights and covariance parameters are owned copies. Input matrices are
borrowed during each call and the result is owned. `get_metric(func)` or
`get_metric('pyfunc',func=func)` accepts a two-vector real64 function; host
association can supply additional callback context.

Source quirks are retained: CSR Mahalanobis leaves missing coordinates in its
work buffer unchanged, including across successive calls; mixed Canberra uses
the Cython sparse path; sparse Haversine follows its coordinate conventions;
CSR `pyfunc` returns the Source base-class sentinel -999 without invoking the
callback. Dense callbacks run on the upper triangle including the diagonal
for self data. A distance or intermediate reduced distance equal to the reserved
Cython error value -1 produces a controlled native error instead of the observed
Source access violation. Other negative reduced distances retain Source's quiet
NaN behavior; standalone conversion methods retain their IEEE behavior at -1.

CSR Bray-Curtis reproduces the Source cursor algorithm when accesses stay
within the complete input allocation, including reads into the next row.
Where Source accesses beyond that allocation, the native result is NaN and
`metric%undefined_pairs()` marks the affected cells. This diagnostic is a
Fortran adaptation, resets on each call and returns a 0-by-0 mask before the
first call. Those cells do not establish scikit-learn numerical parity.

`dist_to_rdist(d)` and `rdist_to_dist(d)` accept scalar or array real64 data,
preserving shape and quiet IEEE behavior. They use Source's squared, powered,
haversine or identity conversions, including NumPy's half-power sqrt rule.
`type_name()` is a native diagnostic for canonical factory selection. Float32,
Python class/instance factory arguments, arbitrary keyword dictionaries and
Python object persistence are outside this interface.

## Chunked pairwise distances

`pairwise_distances_chunked` returns an owned `pairwise_distance_iterator`,
exported by `sklearn_metrics` and `sklearn`. Dense real64 and CSR inputs support
dense/dense, CSR/CSR and mixed input pairs. Omit Y or pass the same Fortran target
for self comparisons. Construction copies feature storage and precomputes any
data-derived parameters; it does not allocate the full distance matrix.

```fortran
type(pairwise_distance_iterator) :: stream
type(distance_chunk) :: chunk
stream=pairwise_distances_chunked(x, working_memory=0._dp)
do while(stream%next(chunk))
  ! chunk%distance%start is zero-based.
  ! chunk%distance%values holds this vertical distance block.
end do
```

Working memory is in MiB, default 1024. Rows follow sklearn's float floor
calculation for 8*n_samples_Y bytes per row, capped by n_samples_X, with at
least one row even when the budget is too small. `chunk_rows()` exposes the
selected height; `exceeds_working_memory()` reports the source warning case.
The budget bounds the output block rather than all intermediate storage.
The internal dense-cosine adapter `set_reference_memory(mib)` selects numerical
chunks independently of storage buffers; NearestNeighbors uses it to preserve
Source's default numerical order while keeping its 8 MiB output buffers.
Iteration is single-pass; next returns false after exhaustion. Each chunk owns
its output. CSR feature matrices remain sparse, with dense distance blocks.
Precomputed input yields one complete block regardless of the budget, and CSR
precomputed input retains CSR storage in `chunk%distance%sparse`, with
is_sparse=true. Precomputed values must be finite and nonnegative and columns
must match the reference sample count.

Named metrics include euclidean/l2, sqeuclidean, manhattan/cityblock/l1,
chebyshev, minkowski, cosine, nan_euclidean, haversine, braycurtis, canberra,
correlation, hamming, dice, jaccard, rogerstanimoto, russellrao, sokalmichener,
sokalsneath, yule, seuclidean, mahalanobis and precomputed. SciPy-routed metrics
require dense inputs, while the sklearn Euclidean, Manhattan, cosine and
Haversine routes accept CSR. Haversine requires two columns. NaN Euclidean
accepts NaNs or optional missing_values and supports squared output, as do
Euclidean/l2. Other feature inputs must be finite. Constant/zero rows retain
the source NaN and diagonal behavior, including different cosine/SciPy
self-distances when computed in partial versus full chunks.

Minkowski accepts p (default 2), finite nonnegative per-feature w, and the source
infinite-p behavior. Seuclidean uses V; Mahalanobis uses VI. With self input,
omitted V/VI are estimated once from all input rows, not separately per chunk.
Distinct input objects require explicit V/VI. Automatic Mahalanobis requires
multiple features and an invertible covariance; floating-point singularity
decisions can differ between numerical backends. This typed binding exposes w
for Minkowski; weights for other SciPy metrics, higher-rank Python callback
objects, Python warning objects, n_jobs and ensure_all_finite overrides are
outside this interface. NaN p and nonfinite weights are diagnosed.

Alternatively, pass a metric procedure with signature
`real(dp) function metric(x,y)` for two real64 row vectors. CSR rows are provided
as dense logical row contents. The procedure must remain valid throughout
iteration. For a full self block, calls follow sklearn's upper-triangle order
followed by diagonal calls; partial blocks use row-major Cartesian order.
Self Euclidean chunks have their diagonal explicitly zeroed.

For reductions, extend `pairwise_chunk_reducer` and implement
`apply(self,block,reduced)`, with class(self) inout, type(distance_block) inout
and type(distance_reduction) out. Pass the reducer to `stream%next(chunk,reducer)`.
The block provides start, n_rows and either dense values or CSR sparse storage.
An empty reduced payload represents Source None and permits side effects.
Otherwise allocate exactly one of real_vector, real_matrix, integer_vector,
integer_matrix, sparse or tuple. Arrays and CSR outputs must have block%n_rows
rows; tuples contain flat sequences with the same row count. Empty tuples are
accepted; nested tuples and None tuple members are rejected. The chunk then has
is_reduced=true and owns reduced; its temporary raw distance payload is released.
The callback can retain arbitrary additional native data in its own fields.

Successful construction and iteration preserve caller IEEE flags and halting
modes. Inputs and prior chunks are owned copies; Python aliasing and in-place
mutation of caller arrays are outside this binding. See
`example/pairwise_chunks.f90`.

## Ridge estimator solvers and sparse inputs

`ridge` exposes `solver` (`auto`, `svd`, `cholesky`, `sparse_cg`, `lsqr`,
`sag`, `saga`, `lbfgs`), `tol`, `max_iter` (-1 means Source None),
`random_state` and `positive`. The existing scalar `alpha` defaults to 1;
an allocated `alpha_per_target` overrides it with one penalty per target.
Fits accept dense or CSR features, vector or matrix targets and optional
scalar or vector sample weights. Matrix targets are (samples, targets).
CSR centering uses an implicit operator rather than a dense design matrix.

For vector targets, use `predict` and the existing `coef_`/`intercept_`.
For matrix targets, use `predict_matrix`; `coef_matrix_` has shape
(targets, features), and `intercepts_` has one entry per target. Both target
ranks support dense/CSR queries and weighted `score`. Matrix result fields
are also populated after vector fits. Refitting resets the target-rank state.
`n_features_in_`, `n_targets_`, `solver_`, `n_iter_`, `native_iterations_`,
`stop_code_` and convergence fields expose fitted metadata. `n_iter_=-1`
represents sklearn's None. `rank_=0` is a sentinel: Ridge has no Source rank
attribute. See `example/ridge_estimator_solvers.f90`.

Positive fits require auto or lbfgs. Sparse fits with an intercept accept
auto, sparse_cg, lsqr, sag or positive lbfgs. As in sklearn 1.6.1, sparse
intercept SAG routes to sparse_cg unless max_iter=-1 and tol>1e-4.
New weighted, CSR and matrix fit overloads require a direct `ridge`, and
reject inherited use on `ridge_cv`; its established vector CV API remains.
Weighted composition dispatch honors the Ridge solver controls.

For external Fortran subclasses of `linear_regression`, dense overrides now
bind `fit_dense`, `predict_dense` and `score_dense`. The public call names
`fit`, `predict` and `score` are generics. Existing callers retain those call
names; custom subclasses must update their overriding binding names.

This is algorithm support, with known numerical differences from SciPy's
optimizer. The full diagnostic reference suite retains nine configurations
with failed comparisons: eight L-BFGS-B fits (seven at tol=0, one at 1e-6)
and one tol=0 SAGA iteration count. Finite-iteration coefficients and early
stopping can differ between the Fortran and SciPy optimizer backends.
Strict validation remains the default; `--record-differences` saves the
failures for diagnosis without claiming parity. Source CG tol=0 NaNs are
preserved in fitted coefficients/predictions, and scoring rejects them.

## Functional graphical lasso

`fit=graphical_lasso(emp_cov,alpha,...)` is exported by `sklearn_covariance`
and `sklearn`. It returns an owned `graphical_lasso_result` with covariance,
precision, costs(iterations,2), n_iter and a native converged flag. The two
cost columns are objective and dual gap. The existing `graphical_lasso`
estimator type and its constructor remain available under the same generic
name. See `example/graphical_function.f90`.

Keywords are mode='cd' or 'lars', tol=1e-4, enet_tol=1e-4, max_iter=100 and
eps=machine epsilon. Covariances are finite square real64 matrices with at
least two features. Unlike the existing estimator's precomputed adapter,
the function accepts asymmetric and indefinite matrices as Source permits.
Initial pseudo-inversion uses the lower triangle; inner regressions use the
empirical covariance row. Alpha and eps are nonnegative, tolerances positive,
and max_iter may be zero. With positive alpha and max_iter=0, costs has zero
rows and n_iter=1, following sklearn 1.6.1. Alpha=0 returns an ordinary inverse,
one diagnostic cost row and n_iter=0. Successful calls preserve IEEE state.
Verbosity and conditional Python tuple lengths are replaced by owned fields.

There is no complete numerical parity for singular unregularized matrices:
rank decisions, precision and costs can differ substantially from SciPy LU.
Infinite LARS eps is diagnosed when a positive finite penalty and iterations
would use it. Infinite CD eps and infinite tolerances are supported; infinite
alpha retains Source zero-iteration, NaN-cost and subsequent error behavior.
The default full reference suite remains strict. Its optional diagnostic mode
records every failed comparison and fit-status difference. The separate
`--regularized` grid checks finite positive penalties and finite eps, without
replacing or deleting cases from the full grid. See COVERAGE.md for evidence
and the retained limitations.


## Weighted, sparse and multiple-target LinearRegression

`linear_regression%fit(x,y[,sample_weight])` accepts dense or CSR features,
vector or matrix targets, and scalar or vector nonnegative sample weights.
Matrix targets have shape (samples, targets). Use `predict` for vector targets
and `predict_matrix` for matrix targets; both accept dense or CSR queries.
Weighted `score` accepts vector weights and averages R2 uniformly over targets.
`coef_matrix_` has shape (targets, features), and `intercepts_` holds one entry
per target. These fields are populated for either target rank. Vector fits also
populate `coef_` and `intercept_`; matrix fits leave `coef_` unallocated.
Refitting clears diagnostics and updates `matrix_target_`, `n_targets_` and
`n_features_in_`. See `example/ols_sparse_targets.f90`.

Dense unconstrained fits use SVD with cutoff max(samples,features)*epsilon.
They expose `rank_` and `singular_` (length min(samples,features)). Positive
fits require dense features and use the existing NNLS solver. CSR fits use
an implicit centered LSQR operator with sklearn 1.6.1 defaults (atol=btol=1e-6,
iteration limit twice the feature count); the feature matrix is never densified.
`least_squares_solver_` is svd, nnls or lsqr. Sparse fits expose native
`lsqr_iterations_` and `lsqr_stop_code_`, one entry per target. Sparse and
positive fits leave `singular_` unallocated and use `rank_=0` as an unavailable
sentinel. No configurable LinearRegression tol is provided for the 1.6.1 API.

The new weighted/CSR/matrix overloads require exact `linear_regression`.
`ridge` overrides them with its existing solver-aware implementation. Other
subclasses reject inherited use rather than silently fitting OLS. Shared matrix
storage and feature-count fields now belong to the parent type. Existing dense
vector subclass bindings remain available. Weighted composition with exact OLS
uses the same new estimator fit path. Successful fits preserve IEEE state.

NNLS can choose different coefficients for duplicate training columns than
SciPy. Such coefficients also produce different predictions on queries outside
the training column constraints. These differences remain explicit in the full
reference suite; unconstrained SVD/LSQR comparisons are checked separately.


## GaussianMixture initialization, warm fits and sampling

`gaussian_mixture` supports `init_params='kmeans'` (default), `random`,
`random_from_data` and `k-means++`. Restarts consume one shared legacy NumPy
RandomState stream, including the complete KMeans initialization. `n_init`
chooses the best EM lower bound; zero-iteration fits keep the last restart,
following sklearn 1.6.1. `max_iter=0`, `tol=0` and `reg_covar=0` are permitted.
Covariance failures remain diagnostics, rather than adding hidden regularization.
`fit_predict(x)` fits and returns the final component labels, starting at zero.

Optional owned `weights_init(k)` and `means_init(k,p)` override the estimated
initial values. `precisions_init` uses expanded native matrix storage: (p,p,k)
for full, diagonal or spherical covariances, and (p,p,1) for tied covariance.
Diagonal inputs have zero off-diagonal entries; spherical inputs also have equal
positive diagonal entries. Full/tied precisions must be symmetric positive
definite. Source's Python rank-dependent arrays are adapted to this fixed-rank
Fortran storage. Initialization covariance estimates use the responsibility
means before applying `means_init`, as in Source. On a new model, a zero-iteration
fit with explicit precision has no Source covariance attribute and is diagnosed.

`warm_start=.true.` continues an existing fit with one EM run and its previous
lower bound. It accepts new data with the same feature count; component count
and covariance kind must remain unchanged. Set warm_start false for a fresh
fit. Changing covariance kind after fitting also requires refitting before
queries. `n_features_in_`, `n_iter_`, `converged_` and `lower_bound_` expose fit
metadata. Zero-iteration lower_bound_ is negative infinity. The existing
covariances_ and precisions_ fields retain expanded (p,p,k) storage; logdet_
has one covariance log determinant per component. `precisions_cholesky_` adds Source's upper factor U satisfying precision=U*U^T.
Tied matrices are repeated for every component; diagonal/spherical factors are
stored on the diagonal. Existing score_samples, predict_proba, predict, score,
AIC and BIC methods remain available.

`call model%sample(n_samples,x,labels)` generates grouped component draws.
Omit n_samples with keywords to request one draw. Integer random_state resets
the private RNG for each call. All multinomial counts precede normal draws.
Full/tied covariance sampling uses the native SVD; its axis signs and degenerate
bases can differ from NumPy, so seeded coordinates need not agree even when the
distribution agrees. Diagonal/spherical sampling does not use SVD. Source's
multinomial rejection of out-of-range initial weights is retained, including
slightly greater-than-one weights after some zero-iteration initializations.
Successful fit, fit_predict and sample calls preserve IEEE flags/modes and
leave the global Fortran RNG unchanged. See `example/mixture_initialization.f90`.


## Direct SVD quadratic discriminant analysis

`quadratic_discriminant_analysis` fits each class by thin SVD for both tall and
wide designs. Singular and unregularized fits are accepted as in installed
sklearn 1.6.1; rank deficiency is diagnostic rather than a fit rejection.
`tol` defaults to 1e-4 and counts regularized variance values greater than tol.
It does not truncate scoring axes. `n_features_in_` exposes training width.
`subspaces_(c)%rotations` has shape (features,min(class_samples,features)),
`subspaces_(c)%scalings` contains the regularized variances, and `%rank` holds
the diagnostic count. These owned per-class factors adapt Source's ragged
rotation/scaling lists without colliding with LDA's existing scalings_ matrix.
The inherited LDA tolerance keeps its existing meaning and default. LDA
binary probabilities use Source sigmoid/complement rounding. LDA log-probability
prediction clips exact zeros to the smallest normal real64 value before taking
logs, matching its separate Source method.

Decision scores use the projected scaled axes directly. Existing
`decision_function` returns a full (samples,classes) score matrix, including
binary classification; subtract column one from column two for Source's binary
public decision score. `predict_log_proba` adds Source's max-shifted posterior
normalization. Predictions select the first NaN score when present, following
NumPy argmax. Singular zero-variance fits can return NaN/Inf scores and posteriors.
Successful QDA fit, decision, probability and log-probability calls preserve IEEE
flags/modes. The existing covariance_ and precision_ diagnostics remain allocated
for compatibility; precision_ may be undefined/nonfinite for zero variances.
Covariance storage is retained even though Source can omit it.

QDA preserves supplied priors without normalizing or validating their values at
fit time. A length-one vector broadcasts at query time; a vector of class-count
length applies per class. Other lengths, including empty vectors, fit and then
produce a query shape diagnostic. Negative, zero, NaN and infinite priors follow
Source's IEEE scoring behavior. Thus a zero-prior class can win an undefined
posterior through Source's first-NaN/first-maximum convention. LDA retains its
established strict prior validation.

The native SVD uses different null-space directions and numerical rank decisions
from NumPy. Wide designs, nearly zero unregularized variances and degenerate
subspaces can therefore have different factors and predictions. The new direct
reference grid uses actual unmodified Source fits; it does not replace Source
rotations with native rotations. The older prior suite retains its explicitly
identified thin-basis certificates as separate evidence.


ARDRegression now supports `compute_score`, `scores_`, `x_offset_`, `x_scale_`,
and one-column target fitting. Histories contain exactly `n_iter_` values,
computed after precision updates and pruning with the preceding covariance,
as in sklearn 1.6.1. Zero hyperpriors, zero tolerance and a zero pruning threshold
are accepted. The original design shape selects the Hermitian pseudoinverse
or Woodbury branch; pruning does not change that choice. Covariance only covers
features whose precision is below `threshold_lambda`; an all-pruned posterior
is empty and predictive uncertainty is the noise standard deviation.
Constructor-only clones and typed search controls are supported. ARD fit does
not accept sample weights or sparse input. Input arrays are preserved rather
than exposing Python copy ownership controls. Native `converged_` also denotes
an all-pruned stop; sklearn exposes iteration counts but no such boolean.
Native Jacobi and Source LAPACK inverses can follow different numerical paths
for ill-conditioned centered wide data; strict differences remain recorded.


QuantileRegressor integrates with dense Pipeline final-regressor dispatch and
GridSearchCV/RandomizedSearchCV parameter adapters. Supported Source parameters
are quantile, alpha and fit_intercept; native tol and max_iter remain explicitly
identified solver extensions. Cloning preserves constructor controls and drops
coefficients, dual variables and fitted diagnostics. The internal helper
clone_quantile_parameters is available from sklearn_sgd_clone.
`cross_val_score(model,x,y,cv=4,sample_weight=weights)` accepts optional scalar
or vector fitting weights for QuantileRegressor, fits a fresh clone in each
KFold split, and returns unweighted held-out R2 scores. Model-selection and
Pipeline adapters here use dense vector targets; direct CSR/column-target
methods remain available on the estimator. Weighted Pipeline fitting routes
weights to its final estimator, leaving preceding transforms unweighted.


The typed sklearn_model_selection cross_val_score regression overload now
creates a separate model per KFold split and resets supported warm-started
estimators to constructor state. Fitted Huber and GLM callers cannot seed fold
optimizers, and learned fold state cannot warm-start subsequent folds. Optional
scalar/vector sample_weight is routed only to training fits; held-out scores
remain unweighted estimator scores (R2 for Huber, deviance scores for GLMs).
Weights require an estimator with a native weighted fit; unsupported derived
estimators retain terminating diagnostics. Caller state is preserved. The typed
logistic path also allocates a separate model for each stratified fold.


KernelPCA supports eigen_solver='dense' (the retained native default) or
'randomized'. The randomized path uses the existing seeded randomized-SVD core,
ten oversamples, signed eigenvalue recovery, PSD repair and sorted deterministic
signs. Set iterated_power to a nonnegative count or -1 for Source 'auto'
(7 iterations when components < 10% of samples, otherwise 4). random_state is a
nonnegative integer seed, default 0. These dense/seeded defaults differ from
Source auto/None; ARPACK and Source's automatic solver routing remain unsupported.
Both paths retain a dense centered Gram matrix. A low-power approximate fit can
have fit_transform(X) different from transform(X), as in Source; neither result
is replaced by the other. Existing query transforms and learned inverse fitting
use the selected fitted eigensystem. Randomized selection is by eigenvalue
magnitude, so indefinite kernels may fail PSD checks even when dense selection
of the largest algebraic eigenvalues succeeds.


KernelPCA fit/fit_transform accept dense or CSR designs; transform accepts either
query storage after either fitted storage. Sparse fits retain an owned
x_fit_csr_ cache with sparse_fit_=true and no allocated dense x_fit_. Fitted
n_features_in_ and n_samples_fit_ describe the original input. Dense refits clear
the CSR cache and sparse refits clear the dense cache. All kernels use a dense
centered Gram matrix, and sparse kernel evaluation uses bounded row scratch
storage. Input arrays are preserved. As in sklearn 1.6.1, inverse fitting from
CSR designs and sparse precomputed fit/query matrices are rejected. Other
supported kernels include linear, RBF, polynomial, cosine and sigmoid.
Noncanonical RBF/cosine row norms follow Source stored-entry semantics, including
duplicates; this can differ from converting the same CSR matrix to dense first.

IncrementalPCA accepts CSR matrices for fit, fit_transform and transform.
Like sklearn 1.6.1, it converts each batch to dense storage, preserving the
existing dense incremental SVD update; it does not densify the entire design
or query. batch_size=0 retains the native spelling of Source batch_size=None
(5*n_features); n_components=0 denotes None. Final short batches are merged
when required by the explicit component count. Transform returns a dense
n_query-by-n_components matrix, so that output storage remains unavoidable.
Unsorted duplicate entries are accumulated in stored order during conversion;
explicit zeros are accepted. Inputs are retained unchanged. Sparse partial_fit
is rejected, matching Source; use fit for batched CSR conversion. Sparse
transform after partial_fit alone requires a prior fit to establish batch_size_,
as in the Source API. Existing dense numerical/degenerate-data limits remain.

IncrementalPCA accepts a first dense or CSR fit batch with one sample, and dense
singleton partial_fit. As in sklearn 1.6.1, the one-sample explained variance
and zero-total-variance explained-variance ratios are NaN; population variances
remain zero. Whitened transforms preserve NaN scales and clip finite zero scales
to machine epsilon. Variance updates include Source's corrected two-pass term;
transforms project before subtracting the projected mean. Existing native SVD
last-bit differences can be amplified by whitening large-offset data; the strict
boundary comparison retains those differences explicitly.

SpectralEmbedding and SpectralClustering support
`affinity='precomputed_nearest_neighbors'` for dense/CSR distance matrices.
They select the configured count of explicitly queried neighbors (self distances
are eligible), then symmetrize connectivity by averaging with its transpose.
CSR explicit zeros, unsorted rows and duplicate entries follow the existing
functional neighbor graph implementation. Sparse rows must each store enough
entries for the requested count. SpectralEmbedding requires an explicit positive
n_neighbors for this affinity; native zero retains the None spelling elsewhere.

Both estimators accept CSR fit calls; SpectralEmbedding has CSR fit_transform,
and SpectralClustering has CSR fit_predict. RBF uses bounded row scratch storage,
not whole-design densification. SpectralEmbedding changes a CSR
nearest_neighbors affinity to rbf, matching sklearn 1.6.1's fallback. Clustering
supports sparse nearest-neighbor affinity directly. Precomputed affinities retain the supplied entries; eigensolving uses Source
symmetry handling and permits signed edges with valid normalized degrees. Native affinity
matrices and eigendecomposition remain dense and quadratic in sample count;
this is not a sparse eigensolver. Native RBF gamma now accepts zero.

On repeated eigenspaces the native dense solver can select a different basis
from Source ARPACK and yield different clustering partitions. The new actual
Source comparison retains four such strict label failures for raw-duplicate
precomputed distance rows; all affinity matrices and spectral certificates pass.
Python warning objects and additional kernel/callable affinity controls remain
outside these overloads.

SpectralClustering supports assign_labels='discretize' for dense and CSR fits.
It normalizes eigenvectors/rows, initializes a seeded rotation, then alternates
hard row assignments and the SVD Procrustes rotation from sklearn 1.6.1. Its
default discretization limit uses Source's iteration > 20 stopping rule.
The existing dense eigensolver remains; its RNG does not run ARPACK, so the
assignment path consumes the uniform draws used by Source's default ARPACK
initialization before sharing that state with discretization. Alternative
Source eigensolver/fallback RNG paths remain unsupported.

The spectral_discretize function in sklearn_spectral is a native adapter for the
Source internal sklearn.cluster._spectral.discretize algorithm. It accepts a
seed (native default 0), or an optional legacy_random_state, n_iter_max=20 and
max_svd_restarts=30. Constructor copy=False is not exposed; vectors are retained
unchanged. Nonpositive n_iter_max follows Source's first-update stopping rule;
nonpositive restart counts fail. Invalid/zero-norm inputs raise a native require
failure rather than reproducing Python warning and exception objects. Finite
column-norm overflow follows Source's zero-normalization behavior. Singular
left-vector completion supplies a full orthogonal Procrustes rotation.

The shared dense_svd four-argument interface is unchanged; dense_svd_status
adds a nonterminating convergence status for the discretization restart loop.
This helper is a native numerical utility, not an extra sklearn estimator.
Initial source comparisons pass 240 same-input cases. Two of 48 full estimator
partitions differ on repeated-eigenvalue raw-distance graphs; Source replay on
the native embedding matches all 48 native partitions. Existing spectral
solver/basis differences remain identified rather than hidden by discretization.

SpectralClustering now accepts all built-in pairwise affinity names: linear,
rbf, poly/polynomial, sigmoid, cosine, laplacian, chi2 and additive_chi2, plus
the existing precomputed/neighbor modes. Real degree=3 and coef0=1 controls
are available; degree may be fractional. CSR chi-squared kernels remain Source
rejections. Kernel dictionaries/callables and alternative eigensolvers remain
outside the typed interface.

n_components=0 means Source None (use n_clusters). A positive explicit count
controls the embedding independently. Kmeans still targets n_clusters; QR and
discretize derive assignments from the embedding width, as actual Source does,
so their number of labels may differ from n_clusters. Dense-affinity requests
at/above sample count follow Source's dense fallback and truncate to the available
spectrum. Sparse-affinity requests at/above sample count are rejected by the
Source default ARPACK route. CSR input kernels can produce dense affinities and
therefore use the dense shape rule. SpectralEmbedding follows the analogous
rule including its dropped first vector.

Precomputed affinity_matrix_ preserves original values, including asymmetry.
Eigensolving applies Source symmetry tolerances/averaging internally. Signed
edges are allowed; negative normalized degrees fail. The default ARPACK
Laplacian diagonal convention includes isolated vertices, and the dense backend
selects eigenvalues nearest the shift before descending order. Connectivity
metadata includes nonzero negative edges. The native eigensolver remains dense;
repeated/near-constant eigenspaces and tied QR pivots can differ from Source.
A one-component estimator discretization yields the required all-zero labels,
without making the standalone discretize helper accept zero-norm input rows.
Global constructor checks apply to controls even when the affinity/assignment
would ignore them. Kmeans now shares the RNG state advanced by Source's default
ARPACK initialization, as the discretize branch already did.

The sklearn_spectral_qr module exposes spectral_cluster_qr(vectors,pivots)
and spectral_qr_pivots(vectors). Rows are samples and columns are embedding
components. cluster_qr returns zero-based labels; optional allocatable pivots
and the pivot helper return a full one-based permutation of sample rows.
Householder column pivoting on transpose(vectors) replaces the previous
Gram-Schmidt selection in SpectralClustering's assign_labels='cluster_qr'.
Inputs are preserved. Empty/nonfinite arrays are rejected; cluster_qr also
rejects more components than samples, matching the Source helper's full-SVD
shape restriction. Zero and rank-deficient embeddings are accepted.
This is an adapter for an existing sklearn internal algorithm, not an extension
estimator. Native SVD/product rounding can still change assignments on ties:
five of 210 saved identical embeddings retain strict partition differences,
reduced from seven with the previous pivot selection. Full estimator partitions
also depend on the native spectral basis.

### BayesianRidge final evidence-score semantics

BayesianRidge now follows sklearn 1.6.1's final scores_ entry: it combines the
updated final residual with the last iteration's coefficient norm. The returned
coef_ still uses the updated precisions. This Source distinction is observable
at an iteration limit and is retained rather than silently replacing the
history with a mathematically recomputed final-coefficient likelihood.
Scaled posterior products and covariance scaling follow Source evaluation order;
wide log determinants sum the full precision spectrum. compute_score=False
continues to leave scores_ empty. No estimator or extension is added.

### CSR NMF models and functional factorization

NMF accepts csr_matrix in fit, fit_transform and transform, and the
non_negative_factorization generic accepts CSR for both learned and fixed H.
Both coordinate descent (Frobenius loss) and multiplicative updates (all finite
numeric beta losses) use direct sparse products. NNDSVD variants use the
existing sparse randomized SVD; random/custom initializers share the dense
initialization logic. Returned W, components and inverse transforms are dense.
CSR input is preserved: a private copy is sorted and duplicate entries summed,
following Source X.min()/SciPy canonicalization without mutating caller buffers.

The implementation avoids a dense input/reconstruction cache during fit and
transform. General beta updates stream rows/columns; Frobenius error uses sparse
cross-products and factor chains. Dense W/H, Gram matrices, CSR arrays and
row/column temporaries determine memory. Large component counts still require
large factors/Grams. Existing numerical working-range guards remain applicable.
For nonpositive beta, implicit and explicit zeros are rejected. For MU with
non-Frobenius beta, stored explicit zeros retain the actual sklearn 1.6.1
_special_sparse_dot/data alignment rejection. Convert away stored zeros before
such calls. Positive duplicate entries are coalesced; effective nonnegative
values from cancelling duplicates follow Source canonicalization.

### CSR MiniBatchNMF

mini_batch_nmf accepts CSR in fit, fit_transform, partial_fit and transform.
It shares dense/sparse initialization, uses sparse products and streams general
beta denominators/divergence columns. Dense factors and running sufficient
statistics remain; fit/update/inference do not cache a dense design. Learned
batch size, beta/gamma/rho and inference iteration limits retain Source's
first-fit resolution when later partial_fit constructor controls change.
Fresh restarts, forgetting, regularization and convergence state are supported.

The Source storage contracts differ by operation. fit checks raw nonnegativity,
then canonicalizes duplicates through X.min(); partial_fit and transform do not
perform that canonicalization or apply fit's zero restriction for beta<=0.
Their Source acceptance distinctions, including singleton-zero inference,
are retained. Non-Frobenius updates reject Source's misaligned duplicate/stored-
zero layouts. With unsorted unique CSR, Source's _special_sparse_dot sorts its
prediction data but combines it with original X.data; that observable Source
behavior is preserved. Use sorted storage for storage-invariant arithmetic.
All caller arrays remain unchanged through owned buffers. Sparse inference
preserves caller IEEE modes/flags while handling Source nonfinite trials.

### MiniBatchNMF dense validation and monitoring

Dense partial_fit and transform now retain the same operation-specific Source
semantics as the CSR overloads: whole-data fit checks nonnegativity and rejects
zeros for beta<=0; streaming/inference do not apply that fit-only zero rule.
First partial_fit validates raw nonnegativity when initializing from data, while
custom/continued updates follow the actual Source checks. Finite motion inputs
are checked even when tol=0, and nonfinite trials use controlled package errors.
Both storage paths preserve caller IEEE modes/flags around arithmetic.

Monitoring now distinguishes an uninitialized cost/minimum from a computed NaN.
Thus a finite model with a NaN monitoring cost retains Source patience accounting,
instead of repeatedly resetting the monitor. Refit/first-stream initialization
resets this state. Existing public fields still expose NaN for absent monitor
values; private state tracks their initialization separately.


## Signed discrete Naive Bayes weights and weighted accuracy

`multinomial_nb`, `bernoulli_nb` and `complement_nb` accept finite signed
`sample_weight(:)` in dense/CSR `fit` and `partial_fit`. Weights scale raw class
and feature counts directly, without normalization or clipping. A negative
partial update can retract a previously counted batch. A new fit still resets
all counters. Dense/CSR batches may be mixed; CSR stored order, duplicates and
explicit zeros retain their existing source semantics.

```fortran
call model%fit(x,labels,sample_weight=weights)
call model%partial_fit(removed_x,removed_labels,sample_weight=-removed_weights)
accuracy=model%score(query,truth,sample_weight=query_weights)
```

Both dense/CSR score overloads accept optional finite signed weights. Scoring
uses weighted accuracy, matching sklearn, and requires a nonzero total score
weight. Signed scores may fall outside [0,1]. Omitted weights select ordinary
accuracy. Fit weights may have zero or negative total mass.

Smoothing and priors are recomputed after each count update. Zero or negative
smoothed totals retain Source NaN/Inf logs, probabilities and first-NaN argmax
behavior without invalid/zero/overflow traps. Complement normalization propagates
a NaN denominator across its whole feature row. Zero-total multinomial and
Bernoulli rows may have positive infinite feature logs alongside NaNs; they are
not replaced by a blanket NaN before likelihood evaluation. Raw Bernoulli mode
is included. Fixed class-prior controls remain finite and nonnegative;
Multinomial/Complement features remain nonnegative. Existing finite count,
product and smoothing range checks apply. Gaussian fitting weights retain their
separate contract; CategoricalNB signed fitting is described below.

See [signed_document_nb.f90](../example/signed_document_nb.f90) for document
retraction and weighted scoring.


## Gaussian and Categorical Naive Bayes weighted scores

`gaussian_nb%score(x,y,sample_weight=weights)` and
`categorical_nb%score(x,y,sample_weight=weights)` now accept an optional real64
weight vector, matching sklearn's classifier score interface. Omitting weights
retains ordinary accuracy. Both methods delegate to the translated accuracy
metric, as do the discrete NB score overloads.

Finite signed scoring weights are accepted; scores may lie outside [0,1].
A zero sum of finite scoring weights raises a diagnostic. NaN and infinite
scoring weights preserve Source's NaN accuracy rather than being rejected.
Weight length must equal the query row count. Scoring preserves learned state
and works after fit or partial_fit, including undefined Gaussian/Categorical
likelihoods where Source selects the first NaN/tied class.

Fitting and scoring weights are separate contracts. Gaussian signed fitting and CategoricalNB signed fitting are described below;
scoring weights retain the independent accuracy-metric contract.
Both score inputs remain dense.


## CategoricalNB signed fitting and batch count order

`categorical_nb%fit` and `%partial_fit` accept finite signed sample weights,
including all-negative and zero-total vectors. Negative updates can retract
previously accumulated observations. Class and category counts are accumulated
for each batch before adding to stored counters, matching sklearn's label
indicator reduction and weighted bincount order. Singleton-class sums follow
NumPy's pairwise reduction. This matters when large opposite weights cancel.

All-zero bin increments are skipped, as in Source. Category tables may grow
when later batches introduce new codes. `n_categories_` describes the latest
batch; allocated tables retain their greatest widths, including after retraction.
Smoothing is applied to the current raw counters after every update. Negative
counts or totals retain Source NaNs; zero totals may produce positive infinite
feature logs. Joint likelihoods and normalization preserve quiet IEEE results,
including opposing infinities and first-NaN predictions. Counts are not clipped
to a positive distribution. NaN/Inf fitting weights still reject, and existing
native finite weight/counter/smoothing range limits apply.

Fixed prior controls remain finite/nonnegative; dense input/category-code rules
are unchanged. Gaussian signed fitting is described below. Weighted scoring retains the
separate accuracy metric contract, including nonfinite scoring weights.
See [categorical_retraction.f90](../example/categorical_retraction.f90).


## GaussianNB signed fitting and moment cancellation

`gaussian_nb%fit` and `%partial_fit` accept finite signed sample weights.
Class masses, weighted batch means/variances and merged moments follow installed
sklearn 1.6.1. Negative weights may retract an earlier batch; moments are not
clipped to positive variances. The batch epsilon is still based on unweighted
input variance, and partial calls subtract the current batch epsilon before
merging, as in Source.

When a weighted batch's class mass has absolute value at most 1e-8, its moment
update is skipped while its class count is still accumulated. This applies to
both signs. Merging nonzero old/new masses to zero can produce NaN/Inf moments;
likelihoods, normalization and first-NaN predictions preserve those results
without invalid/zero/overflow traps. If the stored class mass is exactly zero,
a later non-negligible batch reinitializes that class's moments, matching Source.
Empirical priors are signed class masses divided by their total, including
negative, infinite or NaN results. Fixed prior controls retain their original
finite/nonnegative/sum-to-one validation.

`joint_log_likelihood(x)` and `predict_joint_log_proba(x)` expose the same fitted
Gaussian joint log probabilities. The latter matches sklearn's public method
name; the former matches the existing native discrete-NB interface. Other
prediction and weighted-score methods retain their interfaces. Inputs remain
dense, and native finite input/weight/mean/variance range guards remain where
applicable. Source-generated undefined merged moments are retained rather than
rejected. See [gaussian_retraction.f90](../example/gaussian_retraction.f90).


## Dense positive-definite samples

`make_spd_matrix(n_dim, random_state)` is available from `sklearn_datasets`
and the `sklearn` facade. It returns an allocated real64 `(n_dim,n_dim)` array;
`n_dim` is required and positive. An omitted native integer seed is zero.
Alternatively, `make_spd_matrix(n_dim, rng)` accepts an advancing
`legacy_random_state`: each call consumes `n_dim*n_dim+n_dim` uniform draws.
The intrinsic Fortran random-number state is unaffected. Integer seeds use the
existing nonnegative default-integer range; Python None/global RNG semantics
and arbitrary Python RNG objects are not represented.

The algorithm draws a C-order uniform square array, finds the Gram matrix's
orthonormal basis, and rotates an all-ones matrix plus a uniform random diagonal.
The native basis is computed by the existing SciFort-derived Jacobi SVD, with
the right basis used on both sides for symmetry near rank deficiency. This
preserves the source construction's eigenvalues, trace and determinant. SVD
basis signs affect the all-ones term, so equal integer seeds do not generally
produce the same matrix entries as SciPy DGESDD. The reference suite records
those literal coordinate gaps separately from successful spectral and
construction certificates; it does not rotate or replace the sklearn oracle.

Example: `a = make_spd_matrix(12, random_state=42)`.


## SVMlight / libsvm dataset files

`load_svmlight_file(path, ...)` returns an owned `svmlight_dataset`.
`load_svmlight_files(paths, ...)` returns an allocated array of these results
with a common feature width. Both are exported from `sklearn_datasets` and the
`sklearn` facade. Each result contains `x` (one-based real64 `csr_matrix`),
`y` (ordinary real targets), `labels` (an array of `svmlight_labels`, each owning
`values`), `query_id` (int64) and the logical `multilabel` indicator. In multilabel
mode `y` has length zero; otherwise `labels` has length zero. Empty label sets
and duplicate labels are retained; label tuples are sorted. With `query_id`
enabled, only IDs actually present are returned, preserving sklearn's behavior
for files with missing IDs rather than padding to row count.

Reader options are `n_features`, `multilabel`, `zero_based`, `query_id`, `offset`
and `length`. `zero_based` accepts logical true/false or the string 'auto'
(default). Auto selects one-based input only if every file has at least one
stored index and every observed index is positive. Otherwise input is treated
as zero-based. CSR output always uses one-based indices. Explicit zeros and
nonfinite text values are retained. Feature indices must be sorted, unique,
nonnegative, and positive when one-based input is requested. Empty/comment-only
files produce zero rows with at least one inferred feature. Requested feature
widths cannot be smaller than the shared inferred width.

`offset` and `length` are int64 byte counts; their defaults are zero and -1.
A positive offset seeks past that many bytes and discards the current line,
even when the offset lands at a line boundary. A positive length stops after a
data record crosses the offset+length threshold. Blank/comment lines do not
trigger the stop. Byte ranges require explicit `n_features`; auto then means
zero-based input, matching the source. LF, CRLF, arbitrary-length lines, inline
comments, ASCII whitespace and qid fields are supported.

`dump_svmlight_file(x, y, path, ...)` accepts dense or CSR `x`, real vector
ordinary targets, or real matrix indicator targets with `multilabel=.true.`.
A one-column ordinary matrix is a native rank adapter. Options are logical
`zero_based` (default true), `comment`, integer/default-integer-or-int64
`query_id` and `multilabel` (default false). Indicator label positions are always
zero-based, independently of feature index base. Feature/target values must be
finite. Dense zeros are omitted; CSR explicit zeros and duplicate stored entries
are retained, and rows are sorted without changing caller arrays. Duplicate
features in a dumped CSR record will be rejected by either library's loader.

Writer numeric text has 16 significant decimal digits in scientific notation;
comment headers identify fscikit-learn. Numeric/structural interchange, rather
than byte-for-byte sklearn text formatting, is the contract. Native formatted
output uses the platform newline. With no query ID, a multilabel record with
no labels and no features becomes blank and is skipped when reloaded, as in
the source format. Python's short-list NaN label ordering is reproduced;
arbitrary long NaN-containing label tuples do not have a claimed CPython sort
trajectory match. Ordinary nonfinite targets/features are accepted by readers.

Scope: plain files specified by paths, real64 values, native default-integer
CSR row/column storage and int64 query IDs. Feature indices must be smaller
than `huge(1)` before base conversion. Compression, Python file objects/file
descriptors, alternate dtypes and sparse indicator-target inputs are not
provided. Diagnostics use the package's terminating `require` convention.


## Boosting bases in multiclass reductions

`one_vs_rest_classifier` and `one_vs_one_classifier` accept
`gradient_boosting_classifier`, `gradient_boosting_regressor`,
`hist_gradient_boosting_classifier` and `hist_gradient_boosting_regressor` as
their `estimator` fit argument. `output_code_classifier` accepts the two
classifier types; as in sklearn its base must expose a decision or probability
response, so these regressor bases are rejected for output codes.

Use the existing dense interface, for example
`call wrapper%fit(x, labels, estimator=base, sample_weight=weights)`.
OVR also accepts integer indicator-matrix targets. Parent scores remain
classification accuracy (subset accuracy for multilabel targets), including
when a permitted base is a regressor. Regressor binary responses use predict
and a 0.5 threshold; classifier margins/probabilities use the existing source
reduction rules. Probability and decision requests unsupported by the fitted
heads terminate with the package diagnostic convention. These boosting bases
have no partial_fit support; the wrappers do not emulate incremental fitting.

Every nonconstant head starts with a parameter-only copy of the supplied base,
including fitted warm-start templates. Learned trees, encoders, RNG continuation
and fit-weight history are cleared, while constructor settings such as loss,
categorical selections, monotonic/interaction controls and class weights are
retained. Caller templates are not refitted or changed. Fit weights go to each
head and are sliced to the pair's rows for OVO.

Multiclass wrappers check dense matrix shape and target length and delegate
feature-value validation to actual children. Histogram numeric NaN/Inf handling
and categorical encoding therefore work through these reductions. Finite-only
bases still reject invalid values when fitted or queried. Constant surrogate
heads do not invoke the supplied base and can consequently accept nonfinite
features, matching the reference. Native wrappers always retain input feature
width and require that width at query time; sklearn may omit n_features_in_
when its first head is a constant. This native shape/metadata adaptation is
recorded separately from source numerical comparisons. Sparse wrapper inputs,
Python metadata routing objects and parallel dispatch are outside this interface.


## Boosting bases for multioutput models and chains

`multi_output_regressor` and `regressor_chain` accept classic and histogram
gradient boosting regressors. `multi_output_classifier` and `classifier_chain`
accept the corresponding boosting classifiers. Existing dense fit calls use
`estimator=base` and optional `sample_weight=weights`. Every full-output and CV
model is a parameter-only clone, including when the supplied template is already
fitted with warm_start enabled. Loss, categorical indices, interactions and
other constructor controls survive; learned trees/encoders/RNG continuation
and fit-weight history do not. Caller templates stay unchanged.

Independent multioutput models delegate feature-value validation to their
children, so histogram numeric NaN/Inf and categorical encoding work normally.
Regression targets remain finite. Chains retain sklearn 1.6.1's own finite-X
validation for both fit and queries, even with histogram children. A finite
unknown category may still be converted to missing inside an individual child.
This distinction is deliberate; it does not extend nonfinite inputs to chains.

Chain order, random order and existing CV routes apply to boosting bases.
Full chain fits receive weights; source cross_val_predict auxiliary fits do not
receive those full-fit weights. Constructor arrays are not resized as features
are appended: an original-width monotonic vector or categorical boolean mask
can fail at a later head, matching source validation. Integer categorical
indices that refer to original columns remain usable as chain width increases.

Histogram classifiers have no predict_log_proba method, so chain preference
lists skip it and explicit requests fail. Classic classifiers retain their log
probability response. Both expose margins and probabilities. A histogram
classifier fitted to one class retains its source two-column probability result
alongside one class label. Independent results preserve that shape. Chain
responses select the column for classes[-1] and reverse a one-class decision
sign, as the source response helper does. CV uses raw estimator responses,
including its distinct one-class second-probability-column convention. Missing
classes with an incompatible histogram probability width are rejected instead
of silently fabricating aligned values.

These boosting children do not support partial_fit. Scope remains serial dense
real64 feature matrices and existing native target/score interfaces. Python
metadata routing is not implemented: native fit weights are explicit arguments.
Probability widths and per-head class metadata can differ between independent
outputs. Source comparisons use metadata routing in Python when needed to route
fit weights; the native API does not expose Python routing objects.


### Boosting bases in CalibratedClassifierCV

`calibrated_classifier_cv%fit(X, y, estimator, sample_weight)` now accepts
`hist_gradient_boosting_classifier` and `gradient_boosting_classifier`.
Both sigmoid and isotonic methods support ensemble CV, out-of-fold calibration
with a full-data refit, `prefit=.true.`, and `frozen_estimator` wrappers.
Non-frozen CV clones discard fitted trees while retaining constructor options;
the caller's fitted estimator is preserved. X value validation belongs to the
child, including histogram numeric missing/infinite inputs and categorical rules.
Single-class histogram classification works in ensemble and prefit modes.
Single-class margin responses in non-ensemble CV are rejected, matching the
scikit-learn 1.6.1 shape failure. Single-column probability responses are rejected
where source response processing requires two columns.

The existing native damped Newton sigmoid solver remains in use. It targets the
source objective rather than reproducing L-BFGS-B iterations. The reference audit
checks probabilities within 2e-6 and objective gradients within 3e-9. Source-exact
argmax ties can produce different labels within that solver tolerance; these are
identified separately in validation reports. Isotonic fitted functions are
compared across the union of knots; knot counts may differ at nearly equal scores.


### Boosting children in voting and stacking

Voting and stacking defer feature-value validation to active children. Dense
histogram boosting children can therefore consume numeric NaN and infinity,
and enforce their categorical input rules themselves. Stacking's final estimator
validates concatenated response/passthrough features; a finite-only final model
still rejects nonfinite passthrough values. Regression targets retain finite
validation. Existing constructor resets give fresh non-prefit full/fold fits
while preserving supplied fitted templates. Stacking prefit uses supplied fits.

Single-class histogram voting preserves two probability columns even when
`classes_` has one label, following scikit-learn. All children in a soft voter
must return compatible probability shapes; mixing one- and two-column responses
is rejected. Flattened transforms use the actual probability width. Stacking
preserves raw CV/transform response conventions, including single-class margins.
The new audit is `validation/check_boosting_ensembles_profiles.py`.


### Boosting children in bagging

BaggingClassifier and BaggingRegressor defer feature-value validation to each
sampled child, matching source `ensure_all_finite=False`. Histogram boosting
therefore accepts numeric NaN/infinity in fit and query; classic boosting retains
its child-level finite-feature checks. Targets retain their existing validation.
Feature sampling is applied before child validation, including categorical and
monotonic constructor width/index rules. Constructor constraints are preserved,
not expanded or remapped automatically. Fresh member clones discard fitted
trees, retain constructor options, and receive source-compatible random seeds.

OOB estimates, row/feature bootstrap, feature subsets and warm-start member
growth are covered by the boosting audit. The existing native storage keeps
sample draws for all warm members; validation replays the source sampling helper
for every original member seed. Single-class histogram classification produces
two probability columns for one class and is rejected by source bagging's
aggregation; the native wrapper emits a controlled shape rejection in both
prediction and OOB fitting. Audit: `validation/check_bagging_boosting_profiles.py`.


### Compiled bundled dataset loaders

`sklearn_datasets` and `sklearn` export `load_iris`, `load_wine`,
`load_breast_cancer`, `load_diabetes`, `load_linnerud` and `load_digits`.
All return fresh allocatable arrays without Python, network access, external
file paths, or a particular working directory. Source data and descriptive
metadata match the bundled scikit-learn 1.6.1 distribution. Dataset-specific
terms and original citations are in data/sklearn_toy/README.md; native loader
code remains MIT. The CC BY 4.0 data license is retained for the four UCI assets.

```
real(dp), allocatable :: x(:,:), response(:), joint(:,:), images(:,:,:)
integer, allocatable :: labels(:), digit_names(:)
character(:), allocatable :: features(:), targets(:), description
call load_iris(x,labels,features,targets,description)
call load_wine(x,labels)
call load_breast_cancer(x,labels)
call load_diabetes(x,response) ! scaled=.true. by default
call load_diabetes(x,response,scaled=.false.)
call load_linnerud(x,joint,feature_names=features,target_names=targets)
call load_digits(x,labels,n_class=3,images=images,target_names=digit_names)
```

Data shapes are Iris 150x4, Wine 178x13, diagnostic breast cancer 569x30,
Diabetes 442x10, Linnerud 20x3 and full Digits 1797x64. Classification targets
are integer vectors retaining source zero-based labels; Diabetes targets are
real vectors; Linnerud targets are real matrices with three columns. Optional
`feature_names`, `target_names` (where present in source), and `description`
return full source strings. Digits target_names are integer 0..9 even when
n_class filters data; valid n_class is 1..10, default 10. Digits images have
shape (n_samples,8,8) with flat feature (row-1)*8+column, preserving sample and
pixel order. Images are owned copies rather than aliased views.

Diabetes scaling centers each feature and divides by population standard
deviation, then sqrt(442), following source. scaled=.false. returns raw values.
Bunch objects, pandas frames, source installation filename fields and Python
view identity are represented by the native output arguments/ownership contract.
The raw source assets/descriptions and hashes are retained in data/sklearn_toy.
The checked-in table generator is validation/generate_toy_data.py; --check
verifies reproduction without rewriting files. It is not a build dependency.
Audit: validation/check_toy_datasets_profiles.py.


### Folder-based datasets: load_files

`sklearn_datasets` and `sklearn` export `load_files` and owned `file_dataset`.
The loader follows sklearn 1.6.1: sorted immediate subdirectories define sorted
class names and zero-based labels; sorted entries within each category define
initial sample order. Root-level files are ignored. Optional categories filter
by exact name, with duplicate selectors not duplicating classes. Empty classes
remain in target_names. allowed_extensions uses the final suffix, case-sensitively,
including source dotfile/no-extension rules. An empty filter selects nothing.
Rows/filenames are shuffled together by the seeded legacy RandomState algorithm.

```
use sklearn
implicit none
type(file_dataset) :: documents
type(hashing_vectorizer) :: vectorizer
real(dp), allocatable :: features(:,:)
documents=load_files('corpus',encoding='utf-8',random_state=42, &
  categories=[feature_string('cats'),feature_string('dogs')], &
  allowed_extensions=[feature_string('.txt')])
vectorizer%n_features=1024
features=vectorizer%transform_dense(documents%data)
! documents%target contains integer class labels.
```

Signature: `result=load_files(container_path,description,categories,load_content,
shuffle,encoding,decode_error,random_state,allowed_extensions)`; all but the path
are optional. Defaults: all categories/extensions, load_content=true, shuffle=true,
random_state=0, decode_error='strict', raw bytes (encoding absent), description
absent. categories/allowed_extensions are arrays of existing `feature_string`.
They match complete strings, including significant trailing spaces. The container
path trims trailing Fortran padding. Filenames and paths use UTF-8; Windows
access uses wide-character APIs and follows directory junctions. POSIX uses
opendir/readdir/stat. Windows is the verified runtime in this increment.

Result target is an owned integer vector. filenames, target_names and (when
loaded) data are owned arrays of feature_string, accessed through `%text`.
Raw contents retain every byte, including NUL and CRLF. If encoding is given,
data strings contain UTF-8 representations of decoded text. Supported codecs:
UTF-8, UTF-8-SIG, ASCII and Latin-1 (common aliases/case variants), with strict,
ignore and replace error policies. Additional Windows-1252 and UTF-16/UTF-32 codecs are described below.
Codec lookup is deferred until content is actually decoded, as in source.
Seeds use nonnegative native integers. Python RandomState objects, arbitrary
codec plugins and malformed filesystem-name encodings are outside this binding.

When load_content=false, data is unallocated; when true with no samples it is
allocated with size zero. description is unallocated when omitted, preserving
source None versus an explicitly empty string. No recursive document traversal
is added: a nested directory is an entry and reading it as content is rejected,
matching source. Filesystem/decoding failures use controlled require diagnostics.
Audit: validation/check_load_files_profiles.py. Its Fortran harness checks repeat
ordering and ownership on every valid case, plus HashingVectorizer integration.

For exact policy-name matching, pass literal constants or trim padded character
variables when supplying decode_error. Filter feature_string values intentionally
preserve their complete byte strings.

All binary contents are read before any requested decoding begins, matching
source failure precedence when later filesystem errors coexist with earlier
invalid text or codec names.


### Additional load_files codecs

The loader also supports Windows-1252 (`cp1252`, `1252`, `windows-1252`), UTF-16,
UTF-16-LE/BE and UTF-32, UTF-32-LE/BE, including their standard CPython aliases.
All decoded data is returned as UTF-8 in feature_string%text. Windows-1252's
five undefined bytes use the requested strict/ignore/replace policy; bytes
0x80..0x9f use the Windows mapping rather than Latin-1's control characters.

Neutral UTF-16/UTF-32 detect and remove an initial BOM, otherwise use native
byte order like Python bytes.decode. Explicit endian codecs preserve a matching
BOM as U+FEFF rather than stripping it. Internal BOM characters are preserved.
UTF-16 combines valid surrogate pairs and applies source error grouping to
unpaired surrogates/incomplete units. UTF-32 rejects surrogate values and
code points above U+10FFFF without signed 32-bit overflow. Noncharacters such
as U+FFFE/U+FFFF remain valid scalars. NUL and line endings remain unchanged.

The existing read-all-before-decode order, output ownership, seeded ordering,
filters and metadata are retained. Other Python codecs and incremental decoder
objects are outside this binding. Audit:
validation/check_load_files_unicode_profiles.py, including the entire retained
load_files corpus and new boundary/full-unit-range checks.


Threshold wrappers with boosting children (2026-11-29)

FixedThresholdClassifier and TunedThresholdClassifierCV delegate feature-value
validation to their fitted child. Histogram boosting accepts its supported
numeric NaN/infinity values and missing/unseen categories; categorical infinity
and malformed constraints still reject. Classic boosting keeps finite-input
validation. Shape and binary-target checks remain in the wrapper.

Fresh fitting resets a supplied warm-start booster's fitted state without
changing the caller. Explicit prefit mode retains the existing fitted trees.
CV/holdout tuning, separate fit/scoring weights, positive-label orientation,
response methods and explicit/automatic threshold grids are covered by the
boosting threshold audit. Floating-point ties at a cutoff can change curve
scores: the audit records local roundoff crossings and independently rebuilds
each native curve from child responses. Selected thresholds and query
predictions remain subject to strict source checks. This is partial API parity.


Typed LabelEncoder adapters (2026-11-29)

The existing integer label_encoder adds fit_transform(y) and permits empty
fits, transforms and inverse transforms. real_label_encoder and
string_label_encoder implement the same estimator contract with typed classes_
and inverse_transform outputs. All are exported by sklearn_preprocessing and
the sklearn facade. Encoded indices remain zero based. Calling fit replaces
the classes; returned arrays and copied estimators own their storage.

real_label_encoder accepts real(dp) labels, including infinities and quiet NaN.
Classes sort numerically; NaNs share a final class and signed zeros share a
class. NaN payloads and the representative zero's sign are not a bitwise
contract. Unknown labels and out-of-range inverse indices reject.

string_label_encoder accepts feature_string arrays for variable-length UTF-8
labels or character arrays. classes_ and inverse_transform return owned
feature_string arrays. Every byte of a character element is meaningful,
including Fortran padding: use feature_string for variable lengths. Empty
strings, embedded NUL, whitespace and trailing spaces remain distinct. Valid
UTF-8 byte ordering matches Python Unicode code-point ordering; no Unicode
normalization is applied. Unallocated text rejects. Python None, mixed-object
labels, cross-dtype coercion and arbitrary NumPy dtypes are outside these typed
bindings. These are storage adapters for LabelEncoder, not extra algorithms.
Real/string class construction uses merge sorting and binary search.


StratifiedGroupKFold (2026-11-29)

stratified_group_kfold is exported by sklearn_model_selection and sklearn.
Its n_splits defaults to 5, shuffle to false and random_state to 0.
folds = splitter%split(y, groups, rare_class_warning) accepts equally sized
integer target/group vectors and returns owned index_split arrays. train/test
indices are one based and in original sample order. get_n_splits() returns
the configured count. Optional rare_class_warning replaces the source warning
when the least populated class has fewer samples than folds. Such a class
is allowed unless every class has too few samples.

The heuristic balances class proportions while assigning entire groups to
folds, using stable descending group-deviation ordering and the source
least-populated-fold tie rule. It does not guarantee optimal stratification
or nonempty test folds when there are too few groups. Source 1.6.1 shuffled
mode shuffles count rows without remapping original group IDs; this observable
behavior is retained. Numeric group/class labels sort as in NumPy.

The native seed is used only when shuffle is true; repeated calls create a
fresh seeded RandomState-compatible stream. Python's random_state=None/global
state, mutable RNG objects, mixed/object/string labels, rank adapters and
metadata routing are outside this typed binding. Constructor validation occurs
when split is called. Warning output is explicit through the optional flag.

```fortran
type(stratified_group_kfold) :: cv
type(index_split), allocatable :: folds(:)
logical :: rare
cv%n_splits=5
cv%shuffle=.true.
cv%random_state=42
folds=cv%split(y,groups,rare)
```


GroupKFold shuffle and tie-order parity (2026-11-29)

group_kfold adds shuffle (default false), random_state (default 0) and
get_n_splits(). split(groups) still accepts an integer vector and returns
owned one-based train/test indices in sample order. With shuffle true, sorted
unique group labels are permuted by the existing RandomState-compatible RNG
and partitioned into near-equal numbers of groups. This balances group counts,
not sample counts; groups remain intact. A fixed seed repeats across calls.
With shuffle false, the seed is ignored by this native typed API.

Unshuffled allocation now uses the existing NumPy-compatible ordering helper
for descending group sizes. It corrects the former descending-label tie rule.
Counts fit native integer and convert exactly to real64; the audit proves
integer/real argsort equivalence for every fixture against installed NumPy
2.2.6 and records the active NumPy binary/CPU features. Tied group assignment
is tied to that reference runtime, not a stable cross-version NumPy guarantee.

The source validates constructor parameters on construction; native validation
occurs on split. Python None/mutable RNG objects, string/object group labels,
metadata routing and general rank/dtype conversion remain outside this binding.
This supersedes earlier documentation that shuffled GroupKFold was absent and
unshuffled ties used descending labels. No new estimator type is counted.


KFold and StratifiedKFold source parity (2026-11-29)

Both splitters add get_n_splits(). Shuffled kfold%split(n_samples) now reuses
the tested repeated_kfold implementation with one repeat: NumPy RandomState
seeded permutation, source fold sizes and train/test indices returned in
ascending sample order. Unshuffled contiguous allocation is retained.

stratified_kfold%split(y,rare_class_warning) numbers integer classes by first
appearance, matching source label-renaming invariance. Its unshuffled class
allocation follows the source round-robin counts, and shuffled mode reuses
repeated_stratified_kfold with one repeat. Classes with fewer members than
folds are allowed when another class has enough members; the optional logical
flag reports the corresponding source warning. If every class is too small,
split rejects. The input target and caller intrinsic RNG state are preserved.

Indices remain owned and one based; every sample belongs to one test fold.
The integer seed defaults to zero, is used only when shuffle is true, and
restarts for each call. Native integer labels/seeds, constructor validation
on split and explicit warning flags are typed adapters. Python global RNG
state, mutable RNG objects, general dtype/rank coercion and metadata routing
remain outside these bindings. This corrects previous RNG, shuffled-index
order, sorted-class-order and rare-class restrictions; no new type is counted.


train_test_split controls and seeded parity (2026-11-29)

The existing index-based subroutine now accepts test_size and train_size as
real(dp) fractions or integer/int64 counts. train_size is appended after the
existing arguments, preserving earlier positional calls. Neither size supplied
means a 25 percent test set. Fractions use source ceil(test)/floor(train)
rounding; an omitted size is the complement. When both are supplied, unused
rows can remain. Integer counts and real fractions are distinguished, so
test_size=1 is a count while test_size=1._dp is invalid.

Shuffled outputs reuse one ShuffleSplit or StratifiedShuffleSplit draw with
the validated counts and the existing NumPy RandomState-compatible RNG. This
corrects the former intrinsic RNG and forced per-class allocation. Source
stratification is approximate: an accepted test set can omit a rare class.
Unshuffled outputs are the first training rows followed by the test rows.
stratify requires shuffle and one integer label per input row.

Returned indices are owned, one based and retain source order. Input targets
and the caller intrinsic RNG state are preserved. The default native seed is
zero; Python None/global RNG and mutable RNG objects are outside this binding.
Only native integer populations/labels and real(dp) fractional sizes are
supported; int64 counts must fit native indices. Source array slicing is
represented by train/test indices rather than heterogeneous array returns.
The private size-argument adapter and shared internal split_sizes helper do
not add a public algorithm or extension.

```fortran
call train_test_split(size(y),train,test,test_size=2,train_size=6, &
                      random_state=42,stratify=y)
x_train=x(train,:)
y_train=y(train)
```


Sampling without replacement (2026-11-29)

sample_without_replacement is exported by sklearn_random and sklearn. It
returns an owned native integer array of sampled VALUES in [0,n_population),
so these values are zero based, unlike the one-based row-index split APIs.
n_population/n_samples are native integers with 0 <= n_samples <= n_population.
The empty population with zero samples is valid.

method defaults to 'auto'. It accepts the exact source names 'auto',
 'tracking_selection', 'reservoir_sampling' and 'pool' (trim fixed-width
Fortran strings before passing them). Source 1.6.1 dispatch is retained:
strict .01 < ratio < .99 uses a full permutation in auto mode; otherwise
auto uses tracking below .2 and reservoir above. Explicit tracking_selection
also switches to reservoir at ratio >= .2. The source does not promise a
random order for every method; native output order matches the pinned
reference. No extra final shuffle is applied.

Integer random_state seeds restart on every call; the default native seed
is zero. An int64 seed covers the full uint32 range through 4294967295.
Passing random_state=state with a seeded legacy_random_state instead advances
that caller's stream, preserving pending Gaussian state. Python None/global
RNG and general Python dtype coercion are outside this binding.

Tracking uses O(n_samples) open-addressed membership storage; pool and
permutation use O(n_population) storage; reservoir uses O(n_samples) storage
and loops over the remaining population. Explicit empty reservoir draws
still consume random integers as in source. Native population/sample counts
must fit default integer indices and allocated outputs must fit memory.

```fortran
use sklearn, only: sample_without_replacement
use sklearn_legacy_rng, only: legacy_random_state
integer, allocatable :: values(:)
type(legacy_random_state) :: state
values=sample_without_replacement(10,5,random_state=42) ! 8,1,5,0,7
call state%seed(42)
values=sample_without_replacement(100,3,random_state=state)
```


Int64 sampling populations and counts (2026-11-29)

An integer(int64) n_population now selects integer(int64) sampled values from
sample_without_replacement. Populations through huge(0_int64) are supported
by tracking without allocating the population. A default-integer population
keeps the existing default-integer result. Both population forms accept
default-integer or int64 n_samples, limited to huge(default integer) so output
lengths remain compatible with native array indices. Unsupported count sizes
reject before narrowing. Methods, full uint32 seeds and mutable RNG objects
retain the same argument names.

The int64 path uses NumPy-compatible masked bounded draws, selecting one
32-bit word for ranges through 2**32 and two ordered words beyond it. Hash
membership XOR-folds integer bits, avoiding signed multiplication overflow.
Pool/permutation allocations reject byte-size overflow; those methods still
require population-sized storage and reservoir still takes O(population) time.

Reference distinction: on the installed Windows NumPy 2.2.6 runtime, default
RandomState.randint uses int32. Stock sklearn 1.6.1 tracking consequently
rejects wide positive-sample populations. The wide native path is a documented
integer-width adapter, validated against sklearn's unchanged algorithm with a
valid RandomState subclass whose randint defaults explicitly to int64. It
does not reproduce that Windows default-width rejection. Stock successful
outputs and stock rejections are recorded separately; the existing 32-bit
source oracle is retained. This is precision/storage adaptation of the same
core algorithm, not a new sampling algorithm or stock-Windows parity claim.

```fortran
use iso_fortran_env, only: int64
use sklearn, only: sample_without_replacement
integer(int64), allocatable :: values(:)
values=sample_without_replacement(huge(0_int64),32_int64,random_state=42)
```

Validation references NumPy 2.2.6 distributions.c/mt19937.h with pinned source
hashes in validation/sampling64_numpy_sources.json. The profile checker can
fetch missing reference-only files; these are not build/runtime dependencies.


weighted_mode (2026-11-29)

weighted_mode(a,w,axis=0) is exported by sklearn_extmath and sklearn and
returns a weighted_mode_result with owned real(dp) values(:,:) and counts(:,:).
Supported label/weight types are real(dp), real32, default integer, int64 and
default logical. Integer labels are grouped exactly before conversion of the
selected result to real64, including distinct int64 values above 2**53.
Source results already promote the mode values and counts to real64.

Inputs are vectors or matrices; scalar labels require flatten=.true.
Axes are zero based as in Python: matrix axis=0 reduces rows and axis=1
reduces columns; negative axes are supported. The reduced axis retains length
one. Vector/scalar results use a 1-by-1 storage block. flatten=.true. represents
axis=None, using logical C row order, and cannot be combined with axis.

Weights may be scalar, vector or matrix with source np.full broadcasting:
column weights for matrices, singleton rows/columns, and a leading singleton
row for vectors are accepted. With flatten, weights are flattened before
broadcasting, matching source axis=None behavior. General higher ranks,
Python object/complex/unsigned coercion and non-native integer kinds are
outside this typed binding. Array sizes must fit native index lengths.

Sorted-label ties with positive counts choose the smaller label. Source's
initial zero counts/mode are retained: all nonpositive bins can yield mode 0
even when 0 is not an input label. NaN labels never match bins. NaN weighted
counts retain the preceding mode and propagate NaN counts. Infinite/overflow
reductions follow source values through quiet IEEE helpers under checked
traps; Python RuntimeWarnings are captured in validation, not emitted natively.
Signed-zero representatives and NaN payload bits are not a bitwise contract.
Empty label arrays and incompatible axes/shapes reject with controlled errors.

```fortran
use sklearn, only: weighted_mode,weighted_mode_result
type(weighted_mode_result) :: result
result=weighted_mode([4,1,4,2,4,2],[1,3,0,2,1,2])
print *, result%values,result%counts
```


## randomized_range_finder

Import randomized_range_finder from sklearn, sklearn_extmath or
sklearn_randomized_range. It returns an owned real64 matrix Q for dense
real64 A or csr_matrix A:

```fortran
q=randomized_range_finder(a,size=4,n_iter=3, &
    power_iteration_normalizer='auto',random_state=42)
```

size and n_iter are required native integers. Q has shape
(n_rows,min(n_rows,size)) for the unnormalized path; LU/QR iterations can
reduce its width further to min(n_rows,n_cols,size), matching Source's reduced
factorizations. Zero requested size and empty matrix dimensions are accepted.
Oversized requests consume n_cols*size Gaussian draws before any truncation.
Gaussian draws follow NumPy C row order and the existing RandomState stream.
Optional random_state accepts a nonnegative default integer seed, an int64
seed in [0,2**32-1], or a mutable seeded legacy_random_state. Omission uses the
native deterministic seed 0, rather than Python's process-global None state.
Mutable states preserve cached Gaussian values and all subsequent draws.

The normalizer defaults to 'auto': no normalization for n_iter<=2, otherwise
pivoted LU. 'QR', 'LU' and 'none' select explicit policies. This undecorated
Source function accepts negative n_iter as zero iterations and treats unknown
normalizer names as no normalization; these behaviors are retained. Final QR
uses Source's identity reflector convention for triangular/scalar columns.
Real32, complex matrices, array API devices and Python object coercion are
outside this real64 binding. Inputs must be finite; invalid CSR storage,
negative sizes/seeds and sample allocation outside native index range reject
with controlled errors. Finite-input validation is a native binding guard.

CSR execution uses sparse forward/transpose products and dense narrow range
matrices; it never materializes the full dense input. Rank-deficient problems
can yield nonunique null-space completions, so those validation cases certify
orthonormality and capture of the Source input range rather than prescribing
arbitrary null coordinates. Existing randomized SVD arithmetic is preserved.


## Public randomized_svd

Import randomized_svd and randomized_svd_result from sklearn, sklearn_extmath
or sklearn_randomized_svd. The function accepts a dense real64 matrix or
csr_matrix and returns owned arrays u, s and vt:

```fortran
use sklearn, only: randomized_svd,randomized_svd_result
type(randomized_svd_result) :: factors
factors=randomized_svd(a,n_components=3,n_oversamples=5,n_iter=2, &
    power_iteration_normalizer='QR',transpose=.false.,random_state=42)
! Approximation: matmul(factors%u*spread(factors%s,1,size(a,1)),factors%vt)
```

For an m by n input the result shapes are (m,k), (k), (k,n), with
k=min(n_components,m,n). Positive component requests larger than the matrix
rank dimensions are clipped as in Source. n_oversamples defaults to 10 and
must be nonnegative. Omitting n_iter selects Source 'auto': seven iterations
when n_components < 0.1*min(m,n), otherwise four. Explicit n_iter must be
nonnegative. Normalizer names are exactly 'auto', 'none', 'LU' or 'QR'; auto
uses none for at most two iterations, otherwise pivoted LU. Omitting logical
transpose selects automatic transposition for m<n; .true. or .false. forces
the orientation. These choices retain Gaussian draw counts even when the
requested factor count exceeds the matrix dimensions.

flip_sign defaults to .true., orienting the largest-magnitude element of each
returned U column positively, including the transposed path. With .false.,
factor signs follow the native SVD backend and can differ from SciPy. Repeated
or zero singular subspaces also have nonunique bases. Native null completions
are orthonormal, and validation explicitly certifies those factorization
properties instead of prescribing arbitrary Source null coordinates.

random_state accepts a nonnegative default integer seed, an int64 seed in
[0,2**32-1], or a seeded mutable legacy_random_state. Omission uses native
seed 0; mutable states preserve NumPy Gaussian caching and subsequent normal,
uniform and raw draws. Python's global None state is not represented.

Zero feature dimensions return empty factors. Zero sample dimensions are
accepted with flip_sign=.false.; Source rejects them when sign selection is
enabled, and the native binding reports a controlled error. Dense/CSR data
must be finite, CSR storage valid, and sample/basis arrays fit native index
capacity. This real64 binding excludes complex, real32, object/device arrays
and the SciPy-specific svd_lapack_driver option. The existing native Jacobi
backend supplies the reduced SVD; no LAPACK runtime is required. Sparse input
uses CSR products and narrow dense factors, never a dense copy of the design.
Run the example with fpm run --example randomized_svd_example.


## safe_sparse_dot

Import safe_sparse_dot from sklearn, sklearn_extmath or sklearn_sparse_dot.
This Fortran binding is a subroutine; the declared output type selects the
Source dense_output policy for a CSR/CSR product:

```fortran
use sklearn, only: dp,safe_sparse_dot
use sklearn_sparse, only: csr_matrix
real(dp), allocatable :: dense(:,:)
type(csr_matrix) :: a,b,sparse
call safe_sparse_dot(a,b,sparse) ! Source dense_output=False
call safe_sparse_dot(a,b,dense)  ! Source dense_output=True
```

All dense operands use real64. Dense inputs can have ranks 1, 2 or 3; results
have rank rank(a)+rank(b)-2, including a scalar for two vectors and rank four
for two tensors. Contraction is over the last axis of a and the second-last
axis of b, or the sole axis of a vector b. Remaining axes appear in original
left-then-right order, as in Source tensordot. CSR inputs are rank two; either
side can multiply a dense vector, matrix or rank-three tensor. Dense array
outputs must be allocatable, scalar outputs are ordinary real64, and CSR
outputs use the existing csr_matrix type. Outputs own their storage. Use an
output distinct from input operands, as required by Fortran argument rules.

CSR multiplication retains Source stored-entry arithmetic, duplicate and
unsorted input handling, reverse-discovery output column order, and omission
of computed zeros. A stored zero times infinity can produce a stored NaN;
structurally absent entries skip that multiplication. Mixed sparse/dense
paths also retain the stored-entry order. Sparse designs are never densified
unless a dense CSR/CSR result is explicitly requested. CSR work space scales
with output width and reachable stored entries, not the dense design size.

Zero dimensions follow Source, including its rejection of mixed sparse/tensor
products whose contracted axis is zero (the implicit reshape is ambiguous).
Other valid empty results are supported. Shapes and CSR storage are validated;
arrays/output stored counts must fit native index capacity. Higher input
ranks, complex/real32/integer coercion and non-CSR sparse formats are outside
this binding. Input IEEE values are accepted. Dense reductions use Fortran
IEEE fused multiply-add with saved/restored caller IEEE status, so overflow
and invalid arithmetic remain quiet under checked traps. Sparse paths reuse
quiet IEEE primitives. Python RuntimeWarnings are recorded by validation and
are not emitted by native code; signed-zero/NaN payload bits are not promised.

Dense BLAS reduction order can differ from the serial native fused reduction.
Ordinary dense comparisons use fixed tolerances; the nine adversarial
cancellation cases explicitly bound both Source and native error against exact
rational products by 2*n*eps/(1-2*n*eps) times the sum of absolute products.
Those differences are identified in reports, rather than claimed bitwise
Source parity. Sparse-path comparisons, including storage arrays, are exact.
Run fpm run --example safe_sparse_dot_example for sparse/dense output usage.


## Learned text analyzers and sparse Count/TF-IDF

count_vectorizer and tfidf_vectorizer now accept both character arrays and
feature_string arrays. Character convenience inputs trim Fortran padding;
feature_string preserves every UTF-8 byte, including trailing whitespace and
NUL. Configure analyzer='word'|'char'|'char_wb', ngram_min/ngram_max,
token_min_length (word regex minimum, default 2), lowercase, binary,
english_stop_words or allocated stop_words. The existing attributed hashing
analyzer is reused without hashing the learned vocabulary. English/custom
stop-word choices are mutually exclusive native controls. General regular
expressions, custom tokenizer/preprocessor callbacks and alternate file/byte
decoding arguments remain outside this UTF-8 document binding. Fixed vocabularies are supported below.

Use fit/transform/fit_transform for the retained dense real64 API, or
fit_transform_csr/transform_csr for csr_matrix output. Sparse fitting builds
stored document counts and never allocates a document-by-vocabulary dense
matrix. Training CSR rows retain Source first-encounter entry ordering after
lexical feature remapping; query CSR rows are sorted by fitted feature IDs.
Both storage arrays and values are covered by reference comparisons.

vocabulary_ and get_feature_names_out use deferred-length padded character
arrays, removing the former 128-byte token limit. get_feature_strings_out
returns owned feature_string values with exact lengths. This is the preferred
name adapter for character n-grams, where 'a' and 'a ' must remain distinct.
feature_strings_ is the corresponding native fitted storage helper. Intrinsic
model copies and returned arrays own their data.

min_df remains an integer (at least 1); set min_df_fraction in [0,1] to select
Source fractional min_df instead. Its inactive sentinel is -1. max_df remains
a fraction in [0,1]; set max_df_count (at least 1, inactive -1) for integer
max_df. Active typed alternatives override their original fields. max_features=0
retains the native None convention. Selection uses corpus term frequency
(after binary conversion), with existing NumPy-compatible ordering for ties.
Counts are real64, corresponding to Source CountVectorizer(dtype=float64);
the reference report separately records default int64 feature-name observations.

TfidfVectorizer retains its nested tfidf controls, such as
model%tfidf%norm='l2', use_idf, smooth_idf and sublinear_tf. Inherited dense and
CSR fitting/transform methods dispatch to the weighted implementation.
TfidfTransformer accepts either dense real64 counts (dense output) or CSR
counts (CSR output) through the same generic fit/transform/fit_transform names.
CSR pointers, duplicate entries, unsorted columns and explicit zeros are
preserved. Input counts must be finite; signed finite values are accepted.
Document frequency counts stored CSR entries, including duplicates/zeros,
as Source does. Dense zero entries are absent after conversion to CSR.

Fresh use_idf=False fitting records n_features_in_ without allocating idf_.
Refitting an existing IDF model with use_idf=False retains its prior idf_,
matching Source state behavior; transform uses an allocated IDF array.
Unsmoothed unseen columns can produce infinite IDF. Sublinear logs of stored
zero/negative counts produce quiet -Inf/NaN. norm='none' preserves such
weighted values; l1/l2 normalization rejects nonfinite weighted data as Source
normalization does. Overflowing finite norm reductions follow Source values
through quiet IEEE helpers. Python warnings are recorded in validation, not
emitted by native code. Returned CSR data are copies (Source default copy=True).
Empty text queries are supported for Count; TF-IDF requires a nonempty sample
axis and at least one feature. Arrays/stored counts use native index capacity.
Run fpm run --example text_csr_example for a learned sparse bigram example.


## Fixed text vocabularies and inverse terms

CountVectorizer/TfidfVectorizer use the native set_vocabulary configuration
adapter for Source's vocabulary parameter. An ordered term sequence assigns
zero-based feature IDs in sequence order. Optional integer indices supply an
explicit mapping and must be a permutation of 0..n_terms-1:

```fortran
call model%set_vocabulary([character(8)::'red','fox','blue'],indices=[2,0,1])
! Output feature order: fox, blue, red.
counts=model%transform_csr(documents)
terms=model%inverse_transform(counts)
! Each terms(i)%tokens(j)%text is a nonzero feature name.
```

Both character arrays and feature_string arrays are accepted. Character
configuration trims Fortran padding; exact strings preserve empty keys,
trailing spaces, embedded NULs, long terms and UTF-8 labels. Vocabulary labels
use the same UTF-8 encoding as document analysis. Duplicate terms,
empty vocabularies, repeated/noncontiguous/negative indices and unallocated
exact strings reject. Terms and indices are copied; lookup terms/IDs are
separate fitted helpers so arbitrary feature order does not require linear
vocabulary search. fixed_vocabulary_ reports the selected mode.

The setter validates eagerly and makes names and Count transformation
available without fit. Fixed fitting retains every provided feature and
ignores DF pruning and max_features, while validating individual parameter
ranges. Count fixed fitting permits an empty document collection; TF-IDF
requires samples to fit weights. TfidfVectorizer still needs fitting before
weighted transformation. Changing fixed vocabulary invalidates fitted IDF and
feature-count state while preserving weighting controls.

clear_vocabulary returns to learned mode and removes fitted names/lookups and
TF-IDF weights. Analyzer, pruning and weighting controls are preserved. These
set/clear methods are native configuration/reset adapters, not new algorithms.

inverse_transform accepts dense real64 or CSR matrices and returns owned
feature_row arrays using tokens for each document's terms. It is inherited by
TfidfVectorizer and selects nonzero features; it does not undo numerical TF-IDF
weighting. Dense terms follow increasing feature index. CSR terms follow stored
nonzero entry order, including duplicate entries and opposite-signed duplicate
pairs. Stored zero entries are skipped. Converting CSR to dense first can
therefore change the inverse result by summing duplicates, as in Source.

Input inverse matrices require finite values, samples and at least one column.
Source permits narrower matrices and wider matrices whose extra columns are
zero; only a nonzero feature index outside the vocabulary rejects. Source
inverse converts names through a NumPy Unicode array, dropping trailing NUL
characters in returned terms. The exact name getter retains those NUL bytes;
trailing spaces remain meaningful in both paths. Pointer/index/byte capacities
retain the existing native storage limits. No Python mapping object or set
input is represented; integer index arrays provide the mapping adaptation.
Run fpm run --example text_fixed_example for prefit counting and inverse terms.


## Unicode text analysis (Unicode 15.1)

HashingVectorizer, CountVectorizer and TfidfVectorizer now share UTF-8 Unicode
analysis matching the local Python 3.13.3 / Unicode 15.1 / sklearn 1.6.1 baseline.
feature_string documents preserve exact UTF-8 bytes; character convenience
arrays trim Fortran right-padding spaces. Custom stop words can also be UTF-8.
Malformed UTF-8, overlong encodings, surrogate encodings and out-of-range
scalars reject with controlled diagnostics. Other encodings and decode-error
replacement/ignore modes remain outside this text binding.

The word analyzer uses Python Unicode alphanumeric characters plus underscore.
token_min_length counts code points, corresponding to the supported Unicode
word-regex minimum. Combining marks follow Python regex behavior, so they can
split word runs. Lowercasing uses full Unicode mappings, including the two-code
point dotted-I mapping and contextual Greek final sigma with Cased and
Case_Ignorable context. It is locale-independent lowercase, not case folding.

Character and char_wb n-grams count Unicode code points rather than UTF-8 bytes.
Unicode whitespace follows Python; multiple whitespace code points collapse
to an ASCII space in character analysis while a single whitespace point is
preserved. Within-word splitting recognizes Unicode whitespace and adds the
same ASCII boundary spaces as Source. Tokens and learned names remain UTF-8,
and hashes consume those UTF-8 bytes as in sklearn FeatureHasher.

The bundled property/lowercase tables are generated from Python 3.13.3
behavior and pinned Unicode 15.1 data. No Python, Unicode library or platform
locale is required at package runtime. Regenerate or verify with
validation/generate_unicode_text.py and --check using the pinned Python.
The generator checks source hashes and Unicode/runtime versions. Unicode and
Python notices accompany the generated data; native UTF-8/mechanics are MIT.
General normalization, arbitrary regexes/tokenizer callbacks and
Python array/device integration remain outside the analyzer binding.
Run fpm run --example unicode_text_example for shared Unicode counting.


Text accent stripping (Unicode 15.1)

count_vectorizer, tfidf_vectorizer and hashing_vectorizer expose the
character(8) control strip_accents='none' (default), 'unicode' or 'ascii'.
Preprocessing first lowercases if requested, then strips accents, before
word/character analysis. Stop-word lists and fixed vocabulary entries are
used as supplied, as in sklearn; stripping does not rewrite those lists.

strip_accents_unicode(text) and strip_accents_ascii(text) are also available
from sklearn_feature_extraction_text and the sklearn facade. They accept
UTF-8 character strings and return owned, deferred-length character results,
preserving NUL and trailing spaces. Malformed UTF-8 rejects. The Unicode
helper uses NFKD compatibility decomposition and removes characters with
nonzero canonical combining class. Class-zero marks survive. The ASCII
helper uses NFKD and discards every non-ASCII character. Neither mode is a
general transliterator: sharp S, slashed O and similar characters have no
ASCII decomposition and are dropped by the ASCII mode.

Static mappings implement compatibility expansions; Hangul decomposition
is algorithmic. Canonical reordering affects only nonzero combining classes,
which both output modes discard, so the surviving sequence is unchanged.
No normalization library or Python dependency is required at runtime.
The bundled data are generated/checked by validation/generate_text_accents.py
with pinned Python 3.13.3 / Unicode 15.1.0. General-purpose normalization and
custom accent callback bindings are not exposed.


Public norms and softmax (sklearn.utils.extmath)

row_norms(x, squared) accepts a dense real64 matrix or native csr_matrix and
returns an owned real64 vector. squared defaults false. It performs direct
sum-of-squares, followed by sqrt unless squared; it does not rescale extreme
inputs to avoid Source overflow/underflow. Dense zero-row/zero-column arrays
are supported. CSR stored entries, including explicit zeros and duplicate
columns, are squared individually without sorting or coalescing. The CSR
structure and data remain unchanged; workspace is proportional to row count,
not the number of matrix columns.

squared_norm(x) returns a real64 scalar for real64 scalar, vector, matrix or
rank-three tensor inputs. Matrix/tensor traversal follows Fortran storage
order, corresponding to Source ravel(order='K') on Fortran-contiguous arrays.
Noncontiguous array sections work without flattening the whole input. Empty
arrays return zero. The reduction uses fused multiply-add; backend reduction
order can cause rounding differences from NumPy/BLAS, including subnormals.

softmax(x) returns an owned real64 matrix and preserves x. Use
call softmax_inplace(x) for the Source copy=False behavior; this subroutine
is a Fortran storage adapter to the same algorithm. Rows are stabilized by
subtracting their maximum before exponentiation and normalization. Empty
rows are accepted, but zero columns reject. NaN or positive-infinity rows,
and rows containing only negative infinity, produce NaN as Source does.
A finite row containing negative infinity can assign that entry zero mass.
Noncontiguous in-place sections are supported. Outputs retain quiet NaN/Inf
and underflow behavior while preserving all caller IEEE flags/trap settings.

Import from sklearn_extmath or sklearn; implementation module is
sklearn_numeric_extmath. Input bindings are real64 CPU arrays and the native
real64 CSR representation; integer/float32 result dtypes, arbitrary-rank
arrays, Python warnings, out/array-device dispatch and the Python copy keyword
are not bound. Softmax ownership is selected by the function or subroutine.
Run fpm run --example numeric_extmath_example for usage.


Public stable_cumsum

stable_cumsum is available from sklearn_extmath and sklearn as a generic
subroutine. Results are owned allocatable real64 arrays. Native real64,
real32, default integer, int64 and default logical inputs are supported;
conversion to real64 precedes accumulation, avoiding integer overflow and
single-precision accumulation loss. This follows sklearn's sequential
float64 cumulative sum, not a compensated summation algorithm.

call stable_cumsum(vector, prefix, axis, rtol, atol, unstable)
call stable_cumsum(scalar, prefix, axis, rtol, atol, unstable)
call stable_cumsum(matrix, flat_prefix, rtol=..., atol=..., unstable=...)
call stable_cumsum(matrix, matrix_prefix, axis=..., unstable=...)

For scalar/vector input, axis is optional and accepts 0 or -1. The matrix
flat-output form represents axis=None and traverses rows first (NumPy C
flatten order). The matrix-output form requires axis: 0/-2 accumulates down
columns; 1/-1 accumulates across rows. Accumulating an empty axis rejects as
Source does, including empty flattened results; a zero nonreduced dimension
is allowed. Negative-zero prefixes and nonfinite values are retained.
Input arrays, including noncontiguous sections, remain unchanged.

The optional logical unstable reports the Source instability RuntimeWarning:
compare the last prefix with a separately reduced input sum using
rtol=1e-5, atol=1e-8 by default and equal_nan=True. Scalar signed/nonfinite
tolerances follow NumPy isclose. No Python warning machinery is bound; omit
the flag to suppress that diagnostic check. Overflow/underflow and NaN/Inf
results are quiet, and complete caller IEEE flags/trap settings are restored.

For the diagnostic sum, matrix inputs are treated as Fortran-contiguous
numeric arrays, including logical copies of sections. This matches the
native matrix storage contract. The no-axis reference sum follows Fortran
storage order, while cumulative flattening follows C order. Contiguous
reductions use NumPy 2.2.6's default 8192-element buffering and pairwise
partials; the strided second axis uses sequential reduction except singleton
rows. The validation oracle explicitly constructs Fortran-contiguous inputs
with the default NumPy buffer setting. Other buffer settings, C-layout
warning semantics, rank-three/higher and complex/object/string inputs,
array-valued tolerances and Python device dispatch are not bound.
Native dtype/rank/flag adapters are core counterparts, not new algorithms.
Run fpm run --example stable_cumsum_example for usage.


Public fast_logdet

fast_logdet(a), imported from sklearn_extmath or sklearn, accepts a square
real64 matrix and returns a real64 scalar. Empty 0-by-0 input returns zero.
Partial-pivoted LU accumulates logarithms of absolute diagonal values and
tracks row/diagonal signs; it supports general nonsymmetric and indefinite
matrices, including positive determinants of non-positive-definite matrices.
Nonpositive determinant signs map to negative infinity. No raw determinant
product is formed, avoiding overflow/underflow of that product. Rectangular
matrices reject. Input arrays and noncontiguous sections remain unchanged.

The native factorization follows OpenBLAS 0.3.29's left-looking panels and
pivot controls with portable reductions. It retains the configured Source
reciprocal scaling, zero-SCAL overwrite and SSE2 max/find NaN pivot semantics
without requiring OpenBLAS or SSE instructions at runtime. This is numerical
control translation, not a speedup claim. Complete caller IEEE flags/trap
settings are restored. NaN/Inf inputs are not categorically rejected: the
Source factorization can return NaN, positive infinity or negative infinity,
and a negative sign takes precedence over a NaN logarithm.

Source-specific subnormal behavior is explicitly retained. In the configured
GETF2 base case, pivots below the smallest normal double (and NaN pivots)
record their pivot but skip swapping/scaling. This can differ materially from
the mathematical determinant. The native tests and reference corpus identify
this behavior; it is not replaced by an SPD-only or tiny-pivot approximation.

Floating-point reduction order differs from the NumPy/OpenBLAS backend.
Ordinary reference cases compare with tight scalar tolerances; nearly singular
cases can differ even in determinant sign or exact singularity. Eleven initial
boundary differences have exact rational determinant/inverse and LU backward-
error evidence; nonsingular forward-log bounds are checked where applicable.
They are reported separately, never counted as direct Source equality. There
is no bit-for-bit or near-singular sign equivalence guarantee across backends.
The current reference is NumPy 2.2.6 / OpenBLAS 0.3.29, observed SkylakeX core.

Real32/complex/integer input result dtypes, batched matrices, Python warnings
and array/device dispatch are not bound. sklearn_logdet_core is implementation
infrastructure, not a stable facade API; its factor entry supports independent
factor replay and certificate evidence. The default package has no new runtime
dependency. Run fpm run --example fast_logdet_example for usage.


Public svd_flip and density

call svd_flip(u, v, u_based_decision) modifies real64 matrix factors in place,
matching sklearn's returned input objects. The default decision uses the
largest-absolute entry in each U column; false uses each V row. Ties choose
the first entry. Omit the nondecision factor with call svd_flip(u=u) or
call svd_flip(v=v,u_based_decision=.false.). The decision factor is required.
Noncontiguous sections work, but U and V must not overlap in memory under
Fortran argument-association rules. Python tuple return, real32/complex factor
dtypes and device dispatch are not bound.

Zero pivots have sign +0, including -0; zero signs can zero the other factor
and Inf times zero produces NaN. A NaN decision entry gives NaN signs and
propagates to that component. Reduced empty axes reject, while a zero number
of components is allowed when the decision axis is nonempty. Source singleton
sign broadcasting is supported, including mismatched other-factor component
counts when the sign count is one. Other incompatible in-place shapes reject.
No full transpose/absolute-value matrix is allocated; the explicit workspace
is one sign vector. Ordinary component products are preserved by paired flips.

value=density(w) returns a real64 ratio for numeric scalar/vector/matrix/rank-3
inputs or native CSR. Supported dense types: real32/real64, int8/int16/default
integer/int64, default logical, and complex with real32/real64 components.
NaN and infinity count as nonzero; signed zeros do not. Call density() for the
Source None case, which returns zero. Empty dense or sparse shapes reject as
Source division by zero does, rather than returning an arbitrary density.

CSR density uses the stored entry count divided by rows*columns. Explicit
zeros and duplicate columns count, so density may exceed one; there is no
coalescing, sorting or densification. CSR data and metadata remain unchanged.
The shape product uses int64 before conversion to real64. Native CSR structural
validation remains stricter than arbitrary Python sparse object metadata.

Both routines restore complete caller IEEE flags/trap settings and leave
nonselected storage unchanged. Import from sklearn_extmath or sklearn;
implementation is in sklearn_numeric_extmath. These are baseline core
utilities; no additional public algorithm or runtime dependency is introduced.
Run fpm run --example extmath_sign_density_example for usage. The existing
clustering example and rejection driver rename their local density model to
avoid colliding with the newly exported density function.


Public cartesian products

cartesian(axes) returns an owned unlimited-polymorphic allocatable matrix.
cartesian_axis is a storage helper with an owned class(*) allocatable rank-one
values component, allowing unequal axis lengths and mixed numeric types.
For example, assign axes(1)%values=[1._dp,2._dp] and
axes(2)%values=[3._dp,4._dp], then grid=cartesian(axes). Declare grid as
class(*),allocatable::grid(:,:) and use select type(grid) to consume its
promoted type. To fill an ordinary typed array instead, allocate its shape
and call cartesian_into(axes,buffer). This represents Source's out argument;
there is no new Cartesian-product algorithm or external runtime dependency.

Numeric bindings cover real32/real64, int8/int16/default integer/int64,
default logical, and complex with real32/real64 components. Promotion follows
NumPy 2.2.6: real32 plus int8/int16 stays real32, while int32/int64 promotes it
to real64; analogous rules apply to complex64/complex128. Pure integer outputs
retain their integer precision, including int64 values above 2**53. A Fortran
default INTEGER axis corresponds to native int32 on the checked compiler;
use explicit int64 axes to select that Source dtype. Character/object/unsigned
and extended-precision dtypes are not bound.

The last axis changes fastest, matching Source C-order coordinate enumeration.
One to 63 axes are accepted under the NumPy 2.2.6 dimensionality limit. An empty
axis gives zero rows but still participates in dtype promotion. Zero axes reject.
A zero factor is detected before product overflow checks, so e.g. 50000*50000*0
is a valid empty product. Positive row counts, axis lengths and supplied-buffer
dimensions must fit below the native default-integer limit; larger products
receive a native representation diagnostic before allocation.

cartesian_into uses the supplied buffer dtype, including numeric narrowing,
truncation, logical and real/complex conversion. Unsafe casts are validated
against the configured NumPy/compiler reference; Python cast warnings are not
emitted. Out-of-range floating-to-integer results remain backend/compiler
specific. Extra output columns remain unchanged. A one-row product broadcasts
to any buffer row count, including zero; other product sizes require equal
row counts. Too few output columns or incompatible row shapes reject. Buffer
sections can be noncontiguous. Axis storage and output must not overlap under
Fortran argument-association rules.

The routines stream mixed-radix coordinates without allocating a dense index
grid, preserve input axes and complete caller IEEE flags/trap settings, and
return independent owned output. Import cartesian/cartesian_axis/cartesian_into
from sklearn_extmath or sklearn. Run fpm run --example cartesian_example.


Public safe_sqr elementwise squares

safe_sqr(x) returns an independent owned array and represents sklearn's
copy=True form. safe_sqr_inplace(x) represents copy=False for writable native
storage, including noncontiguous vector/matrix sections. Both are exported
by sklearn_extmath and the sklearn facade. Native typed generics cover rank-one
and rank-two real32/real64, int8/int16/default INTEGER/int64 and default logical.
The result preserves the numeric input type; logical owned results have int8
elements, as in NumPy. In-place logical input rejects because the int8 square
cannot cast into logical under Source's same-kind rule. Default INTEGER means
int32 on the reference compiler. Complex, character/object, unsigned, scalar
and rank-three inputs are not bound. Source itself rejects complex, scalar
and rank-three arrays.

All dense dimensions must be nonempty, and real inputs must be finite. Finite
inputs may square to infinity or underflow to zero, as in Source; Python runtime
warnings are recorded by the reference suite but are not emitted natively.
Complete caller IEEE flags and halting modes are restored. Squaring -0 gives
+0. Integer results retain their low dtype-width bits; explicit base-2**16
convolution avoids relying on signed overflow, including for INT64_MIN.

The real64 CSR binding validates positive row/column counts and finite stored
data, then squares each stored entry independently. Empty storage in a positive
shape is accepted. Pointer/index ordering, duplicates and explicit zeros are
retained; duplicate values are not summed before squaring. Owned results copy
all storage and leave input unchanged; the in-place adapter updates only data.
Implicit zeros are never materialized. Other sparse formats are outside the
native CSR storage interface. No SciPy or Python runtime is needed.

Example: y=safe_sqr(x); call safe_sqr_inplace(x). Run
fpm run --example safe_square_example for facade usage.


Public make_nonnegative shifts

call make_nonnegative(x,y,min_value) fills an independent owned output y.
min_value is optional and defaults to Python's weak integer zero semantics.
Declare y as class(*),allocatable with the same rank as x, then use SELECT TYPE
to consume the result. Numeric bindings cover rank-zero through rank-three
real32/real64, int8/int16/default INTEGER/int64, logical and complex with
real32/real64 components. Explicit native min_value scalars correspond to
strong NumPy scalar dtypes; Python weak nondefault scalar thresholds have no
separate native binding. An unchanged branch keeps x's dtype; a shifted branch
uses NumPy scalar/array promotion. Thus real32 input with an explicit real64
threshold can return real32 when no shift is needed and real64 after shifting.
The output-argument interface accommodates this runtime result type.

Dense inputs are reduced in native Fortran storage order, corresponding to the
Fortran-contiguous reference arrays; noncontiguous input sections are accepted.
A threshold above the minimum adds (threshold-minimum) to every element, with
separate subtraction and addition rounding. Empty reductions reject. Integer
subtraction/addition retain the low dtype-width bits using defined bitwise
arithmetic, including INT64_MIN; this deliberately retains Source overflow
behavior, which can leave some results negative. Logical subtraction rejects
when a logical/logical shift would be needed. Numeric NaN/infinity behavior,
complex lexicographic minima and scalar comparison fallback quirks follow the
reference. IEEE flags and halting modes are preserved; Source warnings are
recorded by the reference validator and are not emitted natively.

The CSR binding takes intent(inout) x: computing its minimum sorts/coalesces
caller storage as SciPy does. Duplicate summation order uses the existing
reference-wheel sort adapter. Explicit zeros remain stored, and implicit zeros
participate in the minimum. A required sparse shift fails before adding to any
entry, since shifting every implicit zero would densify the matrix. Canonical
storage remains visible on successful return, and y is an independent copy of
that storage. Positive-shape matrices with no stored entries are accepted.
Zero dimensions reject. Only real64 CSR storage is bound; other sparse formats,
unsigned, character/object, extended precision and ranks above three are not
bound. Dense flat element counts must fit below the default integer limit.

Owned y represents returned values, rather than Python's returned alias on the
unchanged branch. Dense x is never modified. Input and output must not overlap
under Fortran argument-association rules, including the CSR binding. Imports:
sklearn_nonnegative, sklearn_extmath or sklearn. Run
fpm run --example nonnegative_example for facade usage.


Public sparse mean/variance statistics

call mean_variance_axis(x,axis,means,variances,weights,sum_weights) computes
real64 CSR moments. means and variances are owned allocatable real64 vectors;
weights and the owned allocatable sum_weights output are optional. axis=0
reduces samples to columns; axis=1 reduces features to rows, matching Source's
CSR/CSC-transpose dispatch without materializing a transpose. NaN stored
entries are ignored with per-output weight counts. Implicit zeros contribute
to both moments, while explicit zeros and duplicates are traversed exactly as
stored. Input pointers, indices and data remain unchanged.

The corrected two-pass variance follows sparsefuncs_fast.pyx, including its
raw duplicate-storage and signed/nonfinite-weight behavior. Batch weights are
real64 vectors. Surplus weights participate in the total and implicit-zero
counts, retaining the actual Source wrapper behavior; a buffer shorter than
the reduced dimension receives a native representation diagnostic before any
unchecked access. Empty dimensions and positive-shape empty storage are
accepted. Zero total weights can return quiet NaNs; finite inputs can overflow.
NumPy's 8192-element pairwise weight-sum grouping is retained. No clipping of
negative weighted variances or canonicalization of duplicate entries occurs.

call incr_mean_variance_axis(x,axis,last_mean,last_var,last_n,means,variances,n,weights)
returns owned real64 vectors with combined statistics. last_mean and last_var
are writable real64 vectors of the output length. last_n is a numeric scalar,
one-element vector or matching-length vector; real32/real64, signed integer
8/16/default/64 and logical counts cast to the real64 CSR dtype. Incremental
weights may be a real64 scalar or real64 vector matching the reduced dimension.
Explicit empty vectors reject. Vector weights must be finite. Source's Cython
uint64 conversion truncates toward zero, accepting totals strictly above -1
and below 2**64 while rejecting nonfinite or out-of-range totals; scalar nonfinite weights on an empty reduced dimension are accepted
when Source's empty-vector sum is zero.

Source's visible state behavior is retained: if any previous count is positive,
last_mean and last_var are multiplied in place by their previous count for
outputs whose new count is positive. Outputs with a nonpositive or NaN new
count retain previous statistics. A first pass with no positive previous
count returns the new batch and leaves the previous arrays unchanged. Mixed
zero/positive counts retain Source's zero-ratio/NaN variance behavior. The
last_n input stays unchanged. Use returned means/variances/n as the next state;
the mutated previous arrays are unnormalized sums, not that next state.

Both routines preserve complete caller IEEE flags and halting modes. Python
warnings are recorded by validation rather than emitted natively. Owned
outputs and writable previous arrays must not overlap under Fortran argument
association rules. Only the native real64 CSR storage is bound; CSC, float32
sparse storage and Python objects are outside this binding. Uniform weights
are implicit, so unweighted row statistics use workspace proportional to
rows plus stored entries, rather than columns or the dense design. Imports:
sklearn_sparse_moments or sklearn. Run fpm run --example sparse_moments_example.


Public CSR extrema and in-place scaling

call min_max_axis(x,axis,mins,maxs,ignore_nan) returns independent owned
real64 minima/maxima vectors for a native real64 CSR matrix. axis=0 reduces
rows to columns; axis=1 reduces columns to rows. Source's negative aliases
-2 and -1 are accepted. ignore_nan is optional and defaults to false. A zero
reduced dimension rejects even if the output dimension is also empty; a zero
output dimension is accepted when the reduced dimension is positive.

The CSR caller x is intent(inout), retaining Source's axis-dependent storage
behavior. Column extrema leave caller pointers/indices/data unchanged: the
native owned copy coalesces each coordinate in original stored order, as
Source's stable CSR-to-CSC conversion does. Row extrema sort and coalesce
caller storage using the existing reference-wheel sorter, retaining SciPy's
duplicate tie/summation order. Unsorted duplicates can therefore produce
different floating-point sums on the two axes. Explicit zero entries remain
in canonical caller storage. Both outputs include implicit zeros.

Without ignore_nan, any NaN after coalescing propagates to both extrema. With
ignore_nan, all-NaN fully stored rows/columns return NaN, while a remaining
implicit zero contributes a finite zero. Output zero extrema are positive zero,
matching SciPy's sparse-intermediate to dense conversion. Input infinities and
overflowing duplicate sums follow the configured Source/compiler behavior.
Source cached-format flags are not stored by the native CSR helper; the
reference constructs its flags from the actual arrays. Scalar axis=None,
CSC and float32 sparse storage are not bound.

call inplace_row_scale(x,scale) and call inplace_column_scale(x,scale) multiply
each stored real64 value by its corresponding row/column factor. Explicit
CSR aliases inplace_csr_row_scale and inplace_csr_column_scale call the same
native routines. Factors are rank-one real32/real64, int8/int16/default
INTEGER/int64 or logical arrays, with exactly the corresponding dimension's
length. Their multiplication follows NumPy promotion into real64 data.
Complex factors reject, including empty factors, since their result cannot
cast into real64 under Source's same-kind rule. Character/object/unsigned
factors and other sparse formats are outside this binding.

Scaling leaves indices, pointers, stored length, order, duplicates and explicit
zeros unchanged. NaNs/infinities, zero times infinity, signed zeros and finite
overflow/underflow are retained. Native loops avoid Source's repeated/gathered
factor temporary. Scale storage and writable CSR data must not overlap under
Fortran argument association rules. Both extrema and scaling preserve caller
IEEE flags and halting modes; Source warnings are recorded in validation
rather than emitted natively. Invalid native CSR arrays reject before access.
Imports: sklearn_sparse_operations or sklearn. Run
fpm run --example sparse_operations_example for facade usage.


Public stored-entry count_nonzero

call count_nonzero(x,out) returns a scalar total for native real64 CSR storage;
call count_nonzero(x,out,axis=axis) returns a vector, with axis=0 for columns
and axis=1 for rows. Negative aliases -2/-1 are accepted. Declare out as an
owned class(*),allocatable scalar or vector and consume its dynamic type with
SELECT TYPE. The routine counts stored entries, including explicit zeros,
NaNs, infinities and duplicates; it neither reads data values nor coalesces.
Unweighted results use int64, matching Source intp/Python-integer values on
the 64-bit reference platform. Input pointers, indices and data stay unchanged.

The optional sample_weight is a numeric rank-one array. Scalar totals and row
results retain Source promotion: real32/real64 weights give real64; signed
int8/int16/default INTEGER and logical give default int32; int64 gives int64;
complex64/complex128 give complex128. Integer products and sums preserve their
low-width bits with defined modular arithmetic. Negative wrapped counts are
therefore retained. Complex arithmetic includes the zero imaginary component
of the integer row counts, preserving Source's nonfinite component behavior.

Weighted columns with stored entries return real64 for real/integer/logical
weights; complex weights reject under bincount's safe-cast rule. With no stored
entries, Source's bincount fast path returns int64, even for complex weights.
Scalar-total weight vectors must match the row count. Row results retain
NumPy broadcasting: either dimension may be one, so a single-row matrix can
produce an output following the weight-vector length, including zero. Column
weights match row count, except Source's one-row/zero-entry repeat permits
any weight length. Scalar, higher-rank, character/object, unsigned and
extended-precision weights are not bound.

Real/complex totals emulate the configured NumPy 2.2.6 OpenBLAS 0.3.29
SkylakeX reduction: unit/non-unit stride kernels, fused products, and the
10000-element threading threshold. The scalar binding accepts optional
blas_threads (1..64, default 8), a native numerical-backend adapter corresponding
to configuring the Source BLAS thread pool. The emulation itself is serial
and does not require BLAS at runtime. Negative-stride/cast-copy and positive
non-unit-stride paths follow the reference; other BLAS builds or thread
settings can differ in final rounding. Integer reductions are exact modulo
their output width. Row/column results do not use BLAS.

Zero row counts still multiply nonfinite weights for weighted row/total
operations. Weighted column accumulation visits stored indices only. All
routines preserve complete caller IEEE flags and halting modes; Python
warnings are recorded by validation rather than emitted. Empty shapes and
storage are accepted. Outputs and read-only inputs must not overlap under
Fortran argument association rules. Only the native CSR storage is bound.
Imports: sklearn_sparse_counts or sklearn. Run
fpm run --example count_nonzero_example for facade usage.

Named model-selection scorers (2026-11-29)

Import named_scorer, get_scorer and get_scorer_names from sklearn_scorers or
sklearn. get_scorer_names() returns a sorted owned character(64) array of
56 bound scikit-learn 1.6.1 names. scorer=get_scorer('neg_median_absolute_error')
creates an independent configuration; value=scorer%score(model,x,y[,sample_weight])
accepts real(dp) or default-integer vector targets; matrix bindings are below. scorer%name() returns its
name. Explicit scorer names also work through existing search%scoring,
cross_validation_options%scoring and multimetric search_scorer%scoring.

The registry includes all 13 named single-output regression scorers, accuracy,
balanced accuracy, Matthews correlation, binary/macro/micro/weighted/samples precision,
recall/F1/Jaccard, nine clustering agreement scorers, the two likelihood-ratio
scorers, neg_log_loss, binary roc_auc, binary average_precision,
neg_brier_score, top_k_accuracy and the four roc_auc_ovo/ovr[_weighted] names. Loss scorers negate their metrics so larger scores are better.
Classification response choice follows sklearn: ROC AUC/AP prefer a decision
function and fall back to probabilities; AP's positive label is 1 (including
sign reversal when it is the first fitted class). Binary log loss receives
only the positive probability column, as in sklearn's response processing.
Multiclass neg_log_loss passes the full probability matrix.

All 56 Source catalog names are registered. get_scorer remains a partial
binding: matrix model and response limits are below. Metadata routing,
arbitrary Python keyword dictionaries, callable factory
inputs, make_scorer and check_scoring are unbound. Model dispatch is the native
search adapter registry (including supported Pipelines); listing a clustering
metric does not add KMeans or other unsupervised models to that registry.
Clustering metrics can score supported classifiers' predicted labels.

Direct scorer%score accepts evaluation sample weights where the Source named
scorer does. max_error, clustering and named likelihood-ratio scorers reject
weights. Existing search/CV weight arguments still govern training; evaluation
weight routing is not added to those APIs. The 'auto' path retains the existing
estimator-specific score behavior. An uninitialized named_scorer must be
assigned from get_scorer before scoring. Explicit classification scorers accept
real targets only when exactly integral and representable as native integers.
Factory objects are ABI adapters, not new estimator algorithms or extensions.
Example: fpm run --example scorers_example.

Multiclass ROC AUC (2026-11-29)

roc_auc_score(y,scores,multi_class='ovr'|'ovo',average=...,sample_weight=...,
labels=...,max_fpr=...,raw_values=...) now accepts integer vector targets and
real(dp) probability matrices. Import from sklearn_ranking, sklearn_metrics
or sklearn. The existing binary vector overload and its argument order remain.
Multiclass defaults require an explicit multi_class. Averages: macro (default),
weighted, or micro (OVR only). roc_auc_score_raw(y,scores,multi_class='ovr',...)
returns an owned vector of classwise scores. average='none' is the native None
adapter; raw_values receives the full result while the scalar function result
is its first element. Prefer roc_auc_score_raw when a vector is required.

OVO implements Hand-Till pair scores in both directions, averaging over pairs
of observed classes, with optional prevalence weighting. OVO rejects evaluation
sample weights. OVR uses classwise binary ROC curves; weighted averaging drops
zero-support class NaNs and returns zero for near-zero aggregate support, as
in Source. Micro flattening uses sample-major order with repeated row weights.
Explicit labels must be unique, sorted, cover y and match probability columns;
absent classes are retained for OVR and skipped in OVO pairs. Without labels,
columns must match sorted observed labels. Matrix inputs and target are read-only.

Source probability validation checks finite entries and row sums (NumPy allclose
bounds), and permits out-of-range entries if those sums pass. Partial multiclass
AUC is unbound; max_fpr=1 is accepted. A one-column binary matrix follows the
binary metric path. Two-column binary scores reject nonconstant targets;
constant binary targets return NaN before inspecting weights or score width.
Named scorers first compress binary probabilities to one column as Source does.
Native index sizes and the existing binary ROC absolute weight-mass working
limit apply. String labels and dtype-generic inputs remain unbound; the
multilabel target overload is described below. NaN scores for missing class support are retained; Source
warnings are checked in Python validation rather than emitted by Fortran.

Multilabel ranking and matrix prediction scoring (2026-11-29)

roc_auc_score(y,scores,average=...,sample_weight=...,max_fpr=...) and
average_precision_score(y,scores,average=...,pos_label=...,sample_weight=...)
now accept integer indicator matrices and real(dp) score matrices with equal
nonempty row counts; Source width rules are described below. Import from sklearn_ranking, sklearn_metrics or sklearn.
Averages are macro (default), weighted, micro, samples, and 'none' (native
Python-None adapter). Raw vectors: roc_auc_score_raw(y,scores,...) and
average_precision_score_raw(y,scores,...). Scalar overloads can also return
raw_values; the scalar result is the first raw entry when average='none'.

Micro order is sample-major with repeated row weights. Samples averaging
uses unweighted per-row curves then applies row weights to the results.
Weighted averaging uses numeric indicator support, suppresses zero-support
class NaNs and returns zero when aggregate support is near zero. ROC AUC
keeps undefined-class NaNs; AP preserves Source's absent-positive behavior.
Multilabel AP requires pos_label=1. Multilabel ROC allows partial max_fpr;
multiclass matrix scores retain their separate partial-AUC restriction.
One-column targets follow Source binary/multiclass dispatch. Finite score
validation and the
Source two-distinct-integer-value indicator test apply; nonstandard label
values follow Source's per-curve positive-label rules rather than a new 0/1
guard. Existing binary curve weight-mass/index bounds remain. Sparse ranking
targets and typed logical/real metric targets are not bound by these overloads.

named_scorer%score(model,x,y[,sample_weight]) now accepts real(dp), integer or
logical matrices through a prediction adapter. Classifier models: native
multi_output_classifier, classifier_chain, one_vs_rest_classifier. Regression
models: multi_output_regressor and regressor_chain. This exposes all four
*_samples named scorers and the existing matrix-capable prediction metrics.
Logical and integral real classification targets are converted to integers;
regression scorers retain real values. Metric-specific format/weight errors
remain (for example binary F1 on multilabel targets, or multioutput max_error).
Clustering scorers reject rank-two labels even with one column, as Source.

The three matrix classifier adapters also bind all nine named probability/
decision scorers; response and metric-specific errors are retained. Matrix
regressors reject those classifier response methods. Matrix-target search/CV
fitting, multilabel Pipelines, metadata routing, make_scorer and check_scoring
remain outside this binding. These are native ABI adapters, not algorithms
outside sklearn. Example: fpm run --example multilabel_scoring_example.

Matrix response scoring and multiclass average precision (2026-11-29)

Matrix-target named_scorer%score supports roc_auc, average_precision,
neg_log_loss, neg_brier_score, top_k_accuracy and roc_auc_ovo/ovr[_weighted]
through multi_output_classifier, classifier_chain and one_vs_rest_classifier.
ROC/AP/top-k prefer a decision function when Source exposes it and use proba
only when it is absent. A failing chosen method is propagated. This includes
OVR's first-constant-head availability behavior. The four multiclass ROC
names always request proba; on multilabel targets their multi_class argument
is ignored by the metric, so ovo variants accept multilabel evaluation weights.

Processing follows type_of_target(model%classes_), independently of target
matrix width. Rectangular two-class multioutput probability lists compress to
the last column of each head. Other list formats retain Source errors. Chain
and OVR arrays retain their existing layout unless fitted class metadata is
binary, in which case proba compresses to its positive column. AP requires
fitted positive label 1 when Source validates it. Source's class-list errors
for explicit positive-label validation are retained. Binary decisions change
sign when the chosen positive label is the first fitted class.

A two-output OVR proba array can therefore become a vector: multilabel ROC/AP
then reject it, while log_loss can expand it as binary probabilities. Decision
arrays remain matrices and can score those multilabel targets. Named Brier
and top-k require single-column targets with the metric's supported response
shape. These bindings preserve Source processing even for unusual constant,
ragged or foreign-label class metadata; availability/shape probes compare
actual installed sklearn wrappers before scoring frozen native responses.

average_precision_score(y,scores,average=...,pos_label=...,sample_weight=...,
raw_values=...) also supports integer multiclass vector or single-column
targets and real(dp) score matrices. It binarizes sorted observed classes,
requires pos_label=1 for multiclass targets, and uses the multilabel averaging
rules. average_precision_score_raw returns owned per-class values for vector
or column targets. Class discovery uses an O(n log n) sort; no repeated
insertion sorting of sample labels is needed. String labels remain unbound.

For multilabel or binarized multiclass targets, macro/raw ranking loops over
score columns, allowing fewer score columns than target columns. Weighted
averaging requires matching score/support lengths after Source's zero-support
early return. Micro requires matching flattened lengths except constant-label
ROC returns NaN first. Sample-wise ROC likewise returns NaN for constant rows
before checking curve lengths. AP retains its curve length checks. Scores
must remain finite and row counts must match. Single-column multiclass OVR
ROC is bound; Source's single-column multiclass OVO indexing failure is kept.
Use vector labels for the working OVO API.


Matrix-target cross-validation (2026-11-29)

cross_validate, cross_val_score and cross_val_predict accept rank-two real(dp),
integer and logical targets. cross_val_predict_class also accepts integer
matrix targets. These overloads are available through the sklearn facade.
Reuse cross_validation_options, including cv/cv_splits, scorers, train scores,
returned estimators and indices. Only error_score='raise' is bound.

Native matrix fit/predict adapters cover 21 estimator types: MultiOutputClassifier,
ClassifierChain, OneVsRestClassifier, MultiOutputRegressor, RegressorChain,
LinearRegression, Ridge, KernelRidge, GaussianProcessRegressor, MultiTaskElasticNet,
MultiTaskLasso, their two CV variants, and classifier/regressor variants of
DecisionTree, ExtraTree, RandomForest and ExtraTrees. Supply a prototype in
options%matrix_base_estimator for wrappers. Each fold clones/reset-fits the model
and base prototype; caller fitted state is preserved. Multi-task warm starts are
cold cloned. Precomputed KernelRidge slices both kernel axes for training and
uses test rows/train columns for held-out predictions.

Matrix named prediction scorers now use this registry. Tree/forest classifiers
also support the nine named probability/decision scorers, using their available
probability responses and Source class-metadata processing.

cross_val_predict returns matrix_cv_prediction. values stores an array response;
vector_response indicates Source's one-dimensional result while native storage
retains a single column. outputs stores probability/log-probability lists with
one values/classes container per target. Confidence outputs encode classes per
output before fitting and restore global original labels in returned metadata.
Missing training classes receive zero proba or -huge log-proba/decision padding.
Source array/list ordering and single-column shape failures are retained.

Fit sample weights are sliced by training indices; default scoring is unweighted,
as with Source metadata routing disabled. ClassifierChain and OneVsRestClassifier
reject fit weights in that mode; RegressorChain accepts them. Weighted independent
regression supports LinearRegression/Ridge bases. sklearn 1.6.1 automatic CV
scoring fails on MultiTaskElasticNet/Lasso check_input metadata; this rejection
is retained. Use an explicit named scorer for those two types. CV subclasses work.

Custom adapters use matrix_fit_func(model,x,y[,sample_weight]),
matrix_scorer_func(model,x,y,name,scoring), and
matrix_response_func(model,x,method) returning matrix_cv_prediction. Targets
passed to these callbacks are real(dp) matrices. Set task for a custom classifier
and matrix_pairwise for custom precomputed input. Vector callbacks are rejected
for matrix targets. Confidence callbacks provide per-output classes with lists
or array_classes with arrays, using the encoded labels supplied to fit.

Matrix search, matrix learning/validation curves, matrix Pipelines, sparse X,
string labels and general metadata routing remain unbound. This section
supersedes the earlier blanket matrix-CV gap; core estimator count stays 223.


Matrix learning and validation curves (2026-11-29)

learning_curve and validation_curve accept real(dp), integer and logical matrix
targets through the sklearn facade. They share the 21-type matrix fit/scoring
registry, matrix_base_estimator, explicit/default CV folds, typed fit/score
callbacks, fit weights and error_score='raise' contract. Learning curves sort
and deduplicate fractional train_sizes or absolute train_counts against the
first fold, select training prefixes, optionally shuffle each fold with the
seeded legacy RNG, and return actual_train_sizes, train/test scores, folds and
optional nonnegative fit/score times. Every nonincremental prefix is a fresh
clone; caller fitted state is preserved. Precomputed kernels use square prefix
training blocks and test-row/prefix-column blocks.

validation_curve applies each parameter to a fresh prototype before fitting.
Use existing tree/forest/linear parameter adapters, scalar KernelRidge parameters
(alpha, gamma, coef0, degree, kernel), GPR alpha/normalize_y/random_state/restart
count, or scalar multi-task controls. Multi-task CV accepts cv, n_alphas, eps,
l1_ratio for ElasticNetCV, tol, max_iter, fit_intercept, random_state and selection;
its alpha is selected internally. Array-valued parameter ranges need a custom
setter. Nested estimator__ parameters for independent-output/OVR wrappers and
base_estimator__ parameters for chains update a fresh base prototype per fit.
set_params_func(model,parameters) supports other parameter representations.
Kernel changes recompute the pairwise slicing mode after parameter assignment.

exploit_incremental_learning supports MultiOutputRegressor with a native SGD
base, and single-column OneVsRestClassifier with a partial-fit-capable base.
Each fold starts fresh, updates only new prefix rows and scores the accumulated
prefix. As in sklearn 1.6.1, fit parameters on this incremental path remain
unsliced; full-length sample weights therefore usually produce a size error.
Source supplies flattened unique classes: MultiOutputClassifier rejects these
scalar class entries, and multilabel OVR fails its fitted-format check. These
Source errors are preserved rather than silently changing classes to lists.

learning_curve_options%matrix_partial_fit_func(model,x,y[,classes,sample_weight])
provides a typed incremental callback; x/y are the new block, y is real(dp),
classes is the optional flattened integer class vector. incremental_init_func
can initialize each fold's custom model. Existing vector partial_fit_func is
rejected for matrix targets. Other incremental registry types need this callback.
Matrix search, matrix Pipelines, sparse X and general metadata routing remain
unbound. This section supersedes earlier matrix-curves gap statements.


Matrix GridSearchCV and RandomizedSearchCV (2026-11-29)

grid_search_cv%fit and randomized_search_cv%fit accept real(dp), integer and
logical matrix targets. They use the 21-type matrix registry, existing typed
parameter grids/distributions, scalar constructor adapters and named scorers.
Supply matrix_base_estimator for multioutput/reduction wrappers. Multiple root
or nested base parameters are applied to a fresh model/base prototype per
candidate/fold and to the final refit. Candidate order, minimum ranks, score
means/stds, train/test splits, single/multiple metrics, finite-grid randomized
sampling, refit=false, named refit and callable refit reuse the search contracts.
Only error_score='raise' is bound. Fit weights are sliced for folds and passed
in full for refitting; scoring is unweighted with default Source routing.
ClassifierChain/OVR weight errors and MultiTask automatic-scoring errors remain.

Default matrix classification with one target column uses stratified folds;
multiple columns use KFold. Explicit cv_splits are accepted. Pairwise tags are
recomputed after each candidate's parameters: precomputed KernelRidge receives
square train blocks and test-row/train-column blocks. Custom pairwise models
set matrix_pairwise. Caller fitted state and base prototypes remain unchanged;
warm-start native models are cold cloned as in the earlier matrix CV adapters.

After refitting, predict_matrix(x) returns an owned real(dp) matrix for either
task, and predict_class_matrix(x) returns integer labels for classifiers.
matrix_response(x,method) returns matrix_search_prediction (the same underlying
storage type as matrix_cv_prediction), preserving arrays or per-output probability
lists, class metadata and Source's vector_response flag. Use this method for
predict_proba, predict_log_proba and decision_function. Source method-availability
errors are retained. Unlike cross_val_predict, search delegates fitted responses
without encoding class labels or forcing missing-fold probability columns.
Existing vector predict/predict_class/proba/decision methods reject matrix fits.
score(x,y) has all three matrix target kinds and uses the selected refit metric.
Vector classes_ is not populated for matrix fits; response containers and the
concrete best_estimator_ retain their native fitted class metadata.

Typed callbacks: matrix_fit_func(model,x,y[,sample_weight]),
matrix_scorer_func(model,x,y,name,scoring), and
matrix_response_func(model,x,method) returning matrix_search_prediction. Targets
passed to callbacks are real(dp) matrices. The global matrix scorer can dispatch
multiple metrics using the supplied name/scoring arguments. Vector fit/scorer
callbacks are rejected for matrix fits. Existing set_params_func and refit_func
also work. Callable refit uses the native one-based index and omits best_score;
score still requires a selected refit metric. Custom response callbacks return
an array for predict_matrix. Refit=false forbids prediction, as before.

Constructor parameter coverage is the scalar subset documented for matrix
validation curves; array/object parameters need set_params_func. Matrix
Pipelines, sparse X, Python estimator/parameter protocols and general metadata
routing remain unbound. This section supersedes earlier matrix-search gap notes.

For native classifier responses, classes stores fitted per-output label lists
where the estimator has list metadata; array_classes stores an array class
vector. Chain confidence responses use positional array_classes for Source CV
ordering and retain actual fitted head labels in classes. With callable refit,
best_score_available_ is false and the stored best_score_ remains NaN.


Matrix permutation significance tests (2026-11-29)

permutation_test_score accepts real(dp), integer and logical matrix targets
through the sklearn facade. Use the existing cross_validation_options,
permutation_score_result, native 21-estimator matrix registry and typed matrix
fit/scorer callbacks. The result stores the observed mean CV score, the owned
permutation score vector and the corrected p-value
(count(permutation_scores >= score) + 1) / (n_permutations + 1). Only one scorer and error_score='raise' are bound.

Rows are shuffled jointly across every target column. Integer groups restrict
shuffling to rows within each sorted group; singleton groups retain the targets.
The seeded legacy RNG matches Source's permutation sequence. Fit sample weights
stay associated with the original feature rows and are sliced by train indices,
while scoring is unweighted under default metadata routing. KernelRidge
precomputed input uses train/train and test/train blocks. Explicit folds remain
fixed; default one-column classifier folds are regenerated for each shuffled
target as in Source. Other matrix targets use KFold.

Source 1.6.1 clones once for the observed test and once per permutation, then
reuses that fitted model across folds. Warm-start forest/multi-task state can
therefore carry between folds within the same permutation. This behavior is
retained; a new cold clone starts each permutation and the caller prototype is
preserved. The existing vector permutation path now retains this same fold
state, correcting its earlier unconditional clone-state reset. Other CV, curve
and search fitting keeps its existing clone behavior.

NaN scores do not exceed any observed score (nor is any score >= observed NaN);
infinite scores retain ordinary comparisons. Reductions remain quiet under the
checked floating-point traps. Positive n_permutations, a nonnegative native
integer seed and matching group/weight row counts are required. Native group
labels and classification labels use default integers. Metadata-routing errors,
unsupported fit weights and automatic multi-task scoring failures remain as
documented earlier. Matrix Pipelines, sparse X, string groups/labels and general
Python estimator/metadata protocols remain unbound.


Neighbor and dummy matrix model-selection adapters (2026-11-29)

The native matrix fit/predict/scoring registry now covers 27 estimator types.
Add KNeighborsClassifier, KNeighborsRegressor, RadiusNeighborsClassifier,
RadiusNeighborsRegressor, DummyClassifier and DummyRegressor to the earlier
21 types. They work with matrix cross_validate/cross_val_score/cross_val_predict,
learning_curve, validation_curve, permutation_test_score and grid/randomized
search, using the existing real/integer/logical target overloads. This extends
existing sklearn algorithms; it adds no core estimator type.

Neighbor classifiers preserve Source's single-column flattening and probability
arrays; multiple outputs return owned per-output probability lists and class
labels. Neighbor regressors preserve two-dimensional single-column predictions.
Dummy classifiers/regressors mark one-output predictions as Source vectors while
native storage remains a single column. Dummy predict_log_proba works for arrays
and lists; neighbors reject that absent method and decision_function. All three
classifier adapters support the nine named probability/decision scorers using
the established Source response-metadata processing and method fallback rules.
Missing training classes use the existing OOF column alignment. Source's
single-column CV probability ordering failures are retained.

Neighbor metric='precomputed' activates square train/train and test/train
slicing, including learning prefixes and parameter-dependent search/validation
candidates. Neighbor fit sample weights are rejected as in Source; dummy fits
accept them. Radius outlier behavior follows the fitted native component:
error, scalar outlier label, or most_frequent; regression predictions with empty
neighborhoods retain NaN and named score rejection where Source rejects it.

Scalar constructor adapters include existing KNN n_neighbors/weights/metric/p,
radius radius/weights/metric/p and classifier outlier_label (None, integer or
most_frequent), plus dummy strategy/constant, classifier random_state and
regressor quantile. Typed dummy configuration supplies constant=0 and quantile=.5
as explicit values. Multioutput constant strategies require constant_values(:)
in the prototype; scalar constant parameters for multiple outputs are rejected
as in Source. Array-valued parameter grids need an explicit set_params_func.
Neighbor classification/regression uses the native brute backend documented by
the component APIs. Sparse features, matrix Pipelines, string labels/groups and
general estimator/metadata protocols remain outside this model-selection binding.


MLP matrix model selection (scikit-learn 1.6.1 contracts)

MLPClassifier and MLPRegressor now join the typed matrix estimator registry
(29 concrete estimator types). Dense one-column and multiple-output targets
work with cross_validate, cross_val_score, cross_val_predict, learning_curve,
validation_curve, permutation_test_score, GridSearchCV and RandomizedSearchCV.
Classifier confidence responses are owned arrays with class metadata. Native
MLP numerical kernels and their existing solver limitations are unchanged.

Cold folds and search candidates copy constructor controls and discard all
fitted network, optimizer and early-stopping state, even with warm_start.
Permutation tests preserve Source repeated-fit warm state within each
permutation. Incremental curves support stochastic solvers; Source rejection
of three-column classifier targets with flattened classes is preserved.

Scalar constructor parameters are available in matrix grids and curves.
hidden_layer_sizes as an integer selects one hidden layer; use an estimator
prototype or typed parameter callback for array architectures. batch_size
accepts a positive integer or 'auto'. Source 1.6.1 rejects MLP fit weights.
Multilabel target conversion follows Source boolean label-binarizer semantics;
multiclass-multioutput targets are rejected. Matrix callback and dense scope
limitations of the existing registry continue to apply.


Covariance precision storage and on-demand evaluation

EmpiricalCovariance, ShrunkCovariance, LedoitWolf and OAS now accept the native
store_precision logical control (default true). With false, precision_ is
unallocated after fit and get_precision() computes an owned symmetric
pseudoinverse from covariance_ on each call. Refitting releases a previous
precision cache, or restores it when storage is reenabled. The getter never
populates a disabled cache and never returns an alias of fitted storage.

score and mahalanobis work with either storage mode. score uses the empirical
covariance of queries centered by fitted location and the existing public
log_likelihood function; a singular precision can therefore return negative
infinity with IEEE state preserved, as in sklearn 1.6.1. Invalid query widths,
empty queries and unfitted getters are rejected. The inherited getter is also
available for GraphicalLasso and GraphicalLassoCV; their solver precision
storage and constructor scope are unchanged.

The native Jacobi symmetric eigensolver and its existing numerical limits
remain in use; this work does not add a general LAPACK replacement. Python
None precision storage is represented by an unallocated Fortran array.


Seeded affinity propagation and functional calls

AffinityPropagation now draws perturbations from the native NumPy-compatible
MT19937/legacy Gaussian stream, in NumPy row-major order. This preserves the
global Fortran RNG. Feature similarities use the existing reference Gram
accumulation and row norms before preference/noise updates. n_features_in_
records fitted input width.

Set preference_values to a nonempty finite vector; when allocated it takes
precedence over the scalar preference control. Following the pinned reference
flat-diagonal assignment, shorter vectors cycle and longer vectors truncate.
The equality shortcut tests the complete supplied vector, including unused
trailing values. Empty/nonfinite preferences, invalid damping, iteration limits
and negative seeds are rejected.
The existing scalar huge(1._dp) sentinel still denotes median preference for
the estimator; functional explicit scalar preferences have no sentinel.

The generic affinity_propagation(s, preference, damping, max_iter,
convergence_iter, random_state) also accepts dense precomputed similarities
and returns affinity_propagation_result. preference can be omitted, scalar
or a vector. The result owns cluster_centers_indices (one-based), labels
(zero-based, or -1), and n_iter. Its fixed record includes the iteration count
without Python's return_n_iter tuple switch. Input arrays are preserved.

Example: result=affinity_propagation(similarity,preference=[-2._dp],random_state=42).
The native default seed remains 0. Real64 and owned-copy semantics apply;
Python copy=False aliasing and verbose output remain outside the API.
Existing convergence flags and no-exemplar behavior remain available.

Estimator fit/fit_predict accept CSR features with affinity='euclidean'.
Sparse precomputed similarities are rejected, as in sklearn. Message and
affinity matrices remain dense and quadratic in sample count, but full feature
matrices are not densified. Sparse products preserve stored-entry multiplication
order; fitted exemplar rows retain their original CSR storage. Native
cluster_centers_csr_ holds sparse centers, while cluster_centers_ remains the
dense-fit container. Dense/CSR queries can be mixed with either fitted storage.
Feature refits replace the center container. As in sklearn 1.6.1, a subsequent
dense precomputed fit retains earlier feature centers, so prediction can remain
available even when affinity is now precomputed. Nonempty retained-center width
mismatches are diagnosed. Empty centers return all -1 after validating queries
against the latest fitted feature width. Successful fits/predictions
preserve caller IEEE flags and halting modes.


DBSCAN and MeanShift functional APIs

The dbscan generic accepts dense real64 or csr_matrix features/precomputed
distances. Optional controls are eps, min_samples, metric, algorithm, leaf_size,
p and sample_weight. It returns dbscan_result with owned core_sample_indices
(one-based) and labels (zero-based clusters, -1 for noise). Dense/CSR inputs and
weights follow the same contracts and metric restrictions as the DBSCAN type.
The result type is re-exported by sklearn_cluster and the sklearn facade.

The mean_shift generic accepts dense x and optional bandwidth, seeds,
bin_seeding, min_bin_freq, cluster_all and max_iter. It returns
mean_shift_result with owned cluster_centers and labels. Omitting bandwidth
requests automatic estimation; any explicit bandwidth must be finite and
positive. The estimator's -1 automatic-bandwidth sentinel is not accepted as
an explicit functional bandwidth, matching sklearn's functional contract.

Both functions preserve caller arrays, use the existing native algorithms and
return fixed result records in place of Python tuples. Constructors remain
available under the same generic names. Python n_jobs and metric_params
dictionaries are not part of these typed serial interfaces.


Functional spectral embedding and unnormalized Laplacians

The spectral_embedding generic accepts a dense adjacency matrix or csr_matrix
and optional n_components (default 8), norm_laplacian (default true), and
drop_first (default true). It returns an owned real64 embedding matrix.
The estimator constructor under the same name remains available.

Normalized embedding retains the existing Source-compatible degree scaling
and isolated-vertex diagonal handling. norm_laplacian=false now constructs
D-A with adjacency self-loops ignored and returns ordinary orthonormal
eigenvectors, including signed graphs with negative degrees. drop_first=false
retains the first selected vector. Dense full-spectrum dimension clipping and
CSR ARPACK dimension rejections follow the installed sklearn baseline.

The implementation uses the existing dense Jacobi eigensolver for both input
formats; CSR is converted to a dense adjacency. Python eigen_solver, eigen_tol
and random_state controls are not exposed by this deterministic backend.
ARPACK trajectories and random bases inside repeated eigenspaces are not
translated by this change. Comparison reports distinguish direct coordinate
agreement, sign changes, and valid basis differences verified by eigenvalue,
residual and orthogonality certificates. Partial repeated eigenspaces can
have different projectors despite matching eigenvalues; those differences
remain explicitly reported rather than asserted to match Source coordinates.


Dense matrix-target regression Pipelines

Pipeline.fit(x,y_matrix,...) now supports 16 existing native regressor tails:
LinearRegression, Ridge, KernelRidge, GaussianProcessRegressor, MultiTask
ElasticNet/Lasso and their CV variants, DecisionTree/ExtraTree regressors,
RandomForest/ExtraTrees regressors, KNeighbors/RadiusNeighbors regressors,
DummyRegressor and MLPRegressor. predict_matrix returns owned sample-by-output
arrays; score(x,y_matrix,sample_weight) uses uniform-average R2.

Existing unsupervised preprocessing, PCA and nested Pipeline prefixes work
with these tails. Fit weights route to the final estimator, corresponding
to Python's final-step sample_weight keyword route; they are rejected when
the Source 1.6.1 estimator does not support them. Score weights remain
available independently of fit-weight support.

Raw repeated fits preserve the tail's warm-start behavior. Model-selection
cold clones now clear learned MLP weights and optimizer state recursively
inside Pipeline steps. Vector-to-matrix and matrix-to-vector refits are
validated; vector predict requires one output, and predict_matrix handles
multiple outputs. Multi-task models continue to require matrix training
targets, matching their Python counterparts.

This change binds raw Pipeline fitting/prediction/scoring. General matrix-
target CV/search registration for Pipeline, matrix classification Pipelines,
sparse Pipeline inputs and forwarding matrix targets to supervised prefix
transformers remain unbound. Existing vector-target supervised prefixes and
existing transformed-target/frozen tails retain their previous contracts.


2026-11-30: Matrix-target Pipeline model selection

The dense matrix-target cross_validate, cross_val_score, cross_val_predict,
learning_curve, validation_curve, permutation_test_score, GridSearchCV and
RandomizedSearchCV adapters now accept Pipeline with the sixteen native
matrix regressor tails listed above. Unsupervised/PCA and nested prefixes
are supported. Scalar parameter paths recurse through named steps, including
preprocessing controls and final-estimator controls. Returned fold estimators
own fitted state; cold clones discard learned multi-task warm-start state
while preserving constructor settings and explicit CV grids/folds.

Pairwise slicing follows sklearn 1.6.1 Pipeline's first-step tag, including
candidate-specific precomputed-kernel grids. An initial passthrough step
retains the Source nonpairwise tag. One-column prediction shape follows the
final estimator. Fit weights route to the final estimator; unsupported
weights and incremental learning are rejected. Classifier, frozen and
transformed-target tails, sparse inputs, supervised matrix-target prefix
forwarding and estimator-object replacement grids remain outside this
matrix Pipeline model-selection adapter. Raw Pipeline contracts are retained.


2026-11-30: Custom metric scorers (make_scorer)

use sklearn, only: make_scorer, metric_scorer, metric_response, parameter_set
scorer=make_scorer(metric,greater_is_better=.false.,kwargs=parameters)
value=scorer%score(model,x,y,sample_weight)
options%metric=scorer
search%metric=scorer

make_scorer wraps a native metric callback, follows the sklearn 1.6.1 sign
convention, and copies scalar keyword parameters into owned storage. The
callback signature is real(dp) function metric(y,response,kwargs,sample_weight),
with y(:,:) real(dp), response type(metric_response), kwargs type(parameter_set),
and optional real(dp) sample_weight(:). Rank-one targets are passed as a single
column; integer/logical labels are converted to real(dp). Response arrays are
owned values(:,:) with vector_response indicating the native vector binding.
Uncompressed probability lists use outputs(:)%values and outputs(:)%classes.
The callback supplies metric-specific validation and must remain callable for
the lifetime of the scorer. It can use module procedures/state for additional
native context. Callback results are scalar real(dp).

response_method accepts a scalar method or an ordered character array. The
three bound methods are predict (default), predict_proba and decision_function.
The first available method is selected. Binary probability columns and margin
orientation follow fitted classes and scalar pos_label in kwargs. Multilabel
probability lists with Source indicator-class metadata are compressed to their
last probability column per output; other list metadata is preserved or
rejected as in Source. Integer classes accept matching integer, integral-real
and logical positive labels. Regressors require the selected predict method.

Set cross_validation_options%metric, learning_curve_options%metric or
search%metric for a single custom scorer. Cross-validation, scalar score,
learning/validation curves, permutation tests and both search types share
this dispatch. For multimetric CV/search, set search_scorer%metric inside
scorers(:), with distinct names; named scorers can appear alongside custom
ones. Choose a single metric or a scorer list, and choose metric callbacks
or estimator-level callbacks. Search refitting follows the selected scorer.
Direct scorer calls forward optional evaluation weights; model-selection fit
weights retain the existing training-only policy and are not evaluation weights.

This is a typed translation for the existing dense native model/response
registries. Python signature introspection, arbitrary Python kwargs/objects,
metadata requests/routing, sparse scorer inputs and response-method caching
across separate metrics are not bound. Scalar kwargs use parameter_set;
pass pos_label explicitly when a metric's Python signature has that default.
A missing response_method argument represents Python's predict default;
Python None's deprecation warning has no separate native representation.
The 56-name get_scorer catalog and core estimator count are unchanged.


2026-11-30: Matrix classification Pipelines and multilabel ridge classifiers

Pipeline.fit accepts integer or real sample-by-output targets. Joint-output
classification binds DecisionTree/ExtraTree, RandomForest/ExtraTrees,
KNeighbors/RadiusNeighbors, Dummy, MLP, RidgeClassifier and RidgeClassifierCV
backends. Existing native vector classifier bindings also accept a one-column
matrix through Pipeline. MLP and ridge multiple-output targets must satisfy
their Source multilabel-indicator contract; tree/forest/neighbor/dummy fits
can accept multiclass multiple outputs, whose default accuracy scoring still
rejects them when sklearn accuracy_score does.

predict_class_matrix returns integer labels; predict_matrix also returns
classification labels as real(dp). Vector predict_class requires one output.
predict_proba and predict_log_proba retain array responses; use the explicit
predict_proba_multioutput / predict_log_proba_multioutput methods for owned
probability lists. Availability follows the final estimator. response_matrix
returns the common owned response record (also exported as metric_response
and matrix_cv_prediction); values carries arrays and outputs carries lists,
with fitted class metadata and vector_response shape information. Fit-time
classes_ stores vector classes and classes_multi_ stores class lists. Refit
transitions clear stale class metadata; nested pipelines delegate responses.
transform_prefix is a native helper for model-selection response dispatch.

Dense matrix CV/OOF prediction, learning and validation curves, permutation
tests, grid/randomized search, named scorers and custom metric scorers now
accept these classification Pipelines. Parameter paths recurse through steps;
precomputed input slicing follows the first-step Pipeline tag. Existing
unsupervised/PCA prefixes and nested graphs work. Fit weights route to the
last estimator and reject unsupported estimators as in sklearn 1.6.1.
Supervised matrix-target prefix forwarding, sparse graph inputs, general
metadata routing and frozen/meta-estimator matrix tails remain unbound.
Underlying estimator-specific partial API and numerical limits still apply.

RidgeClassifier and RidgeClassifierCV additionally accept integer matrix
indicators directly, provide predict_matrix and weighted matrix score, and
register in native matrix model selection. Their classes are output positions
for multilabel fits, with per-output strict-zero decision thresholds. The
shared weighted SVD solve handles signed LabelBinarizer targets; noncanonical
nonzero indicator values are retained as in Source, and zero becomes -1.
Balanced weights multiply per-output class factors before row weights.
Explicit class weights for multilabel fits are rejected, matching Source's
normal class_weight validation; one-output explicit weights remain supported.
Single-class vector/column targets and vector/matrix refits are supported.

The CV variant preserves per-output/per-alpha stored LOO errors and refits the
selected alpha. Weighted centering uses NumPy-compatible single-column
reductions. On exactly zero designs, penalty losses are mathematically equal;
solver/reduction roundoff can select a different alpha from sklearn. These
cases are separately certified against every candidate loss and the fitted
state, and are not presented as literal alpha parity. Other stored errors,
coefficients, margins and predictions are checked against actual sklearn.
Core estimator count remains 223; the matrix registry grows to 32 types.


### Vector MLP model selection

MLPClassifier and MLPRegressor now participate in named scoring, cross_validate,
cross_val_score, cross_val_predict, learning_curve, validation_curve,
permutation_test_score, GridSearchCV and RandomizedSearchCV with vector targets.
Pipeline tails and nested model parameters use the same adapters. CV and search
reset fitted MLP state before each clone, including warm_start prototypes.
The sklearn facade accepts cross_val_score(estimator,x,y,options) for the modern
vector registry; MLP and Pipeline also accept the three-argument default call.
Existing legacy splitter overloads remain available.

Incremental learning curves support stochastic MLP classifiers and regressors.
The reference is sklearn 1.6.1: its regressor also exposes L-BFGS partial_fit and
runs a full solve per chunk, while its classifier rejects that solver. Fit
sample weights are rejected for both MLP types, as in that reference release.
This adapter addition does not register MLP as a voting/bagging base estimator.
Single-class probability scorers select the fitted class column and multiclass
average precision consumes the full probability response.


### MLP meta-estimator bases

Dense MLPClassifier/MLPRegressor bases are supported by VotingClassifier/
VotingRegressor, BaggingClassifier/BaggingRegressor, StackingClassifier/
StackingRegressor, MultiOutputClassifier/MultiOutputRegressor and ClassifierChain/
RegressorChain. Clones retain constructor options and discard fitted state;
bagging assigns the source member seeds. Warm-start bagging growth preserves
existing members. Stacking accepts MLP final estimators as well as MLP bases.

Independent-output partial_fit clones an unfitted MLP on the first call and
then retains its optimizer state. Solver availability follows sklearn 1.6.1,
including its L-BFGS regressor availability quirk documented above. Fit sample
weights are rejected for these MLP bases in that reference release.

TransformedTargetRegressor accepts vector and joint matrix-target MLPRegressor
fits; the matrix path retains one joint network. FixedThresholdClassifier and
TunedThresholdClassifierCV accept MLPClassifier bases. SelectFromModel accepts
MLP bases with an importance callback; the automatic getter rejects models
without coef_ or feature_importances_, as in sklearn. Existing native callback,
index and constructor adaptations apply. Sparse meta-estimator graphs and
general metadata routing remain outside these dense adapter additions.


SelectFromModel supports vector, single-column and joint matrix targets with
MLPClassifier/MLPRegressor bases, including fit_transform and partial_fit.
Real and integer targets have typed overloads. Classifier partial_fit accepts
classes= on the first call; multilabel declarations use [0, ..., n_outputs-1].
Subsequent partial fits retain optimizer state, while fit makes a new clone.
Prefit partial fits retain their copied model and ignore forwarded training data
and fit parameters, subject to source method availability. The sklearn 1.6.1
classifier rejects L-BFGS partial_fit; its regressor exposes it as documented
above. Fit sample weights are unsupported for these MLP bases in that release.
Matrix fit/fit_transform retain the existing positional feature_names argument;
use sample_weight= for the optional matrix fit-weight argument. Single-column
targets also dispatch to supported vector bases, including incremental SGD.
Sparse selector graphs and general metadata routing remain unimplemented.

MLP multilabel training accepts integer indicator matrices with at most two
distinct entries, as in sklearn, and casts nonzero entries to boolean positives.
Scores compare the original target entries with predicted 0/1 indicators.


GaussianNB selector bases also support vector and single-column partial_fit
with real/integer class targets and sample weights. Constructor parameters are
cloned on the first call; subsequent chunks retain class counts and moments.
An importance callback is needed for feature selection.

MultinomialNB, BernoulliNB, ComplementNB, Perceptron,
PassiveAggressiveClassifier and PassiveAggressiveRegressor selector bases now
support vector and single-column partial_fit with real/integer targets.
The first update clones constructor parameters and discards prototype training
state; later chunks preserve learned counts or optimizer state. fit and
fit_transform make fresh clones. Prefit calls copy the fitted prototype once
and ignore forwarded training inputs and fit parameters, subject to method
availability. Discrete naive Bayes bases require an importance callback.
Sample weights follow each base: supported by discrete naive Bayes and
Perceptron, rejected by passive aggressive partial_fit in sklearn 1.6.1.
Perceptron penalty='l1' uses the source default selector threshold of 1e-5.

Discrete naive Bayes streaming follows sklearn 1.6.1 label_binarize behavior:
a single declared class receives every row; binary batches map undeclared
labels to the negative class; multiclass batches drop undeclared rows from
counts. Dense and CSR updates share this encoding. SGDClassifier and Perceptron
reject class_weight='balanced' on the first partial_fit, but permit it after
full fit, recomputing batch weights and requiring every declared class in the
batch. Sparse selector graphs and general metadata routing remain open.


### CSR neighbor graph transformers

`kneighbors_transformer` and `radius_neighbors_transformer` in
`sklearn_neighbor_graph` accept `csr_matrix` feature fits and dense or CSR
queries through `fit`, `transform`, and `fit_transform`. Fits own their storage;
caller arrays, duplicate entries, and explicit zeros remain unchanged. Results
are owned CSR matrices with one-based native indices. Feature names identify
fitted samples, and the output column count equals the fitted sample count.

Sparse feature metrics are Euclidean (`euclidean`, `l2`), Manhattan
(`manhattan`, `l1`, `cityblock`), cosine, and Minkowski with p=1 or p=2.
Other sparse feature Minkowski powers are rejected as in sklearn. Dense fits
retain the existing additional metric support. The native transformer interface
currently requires finite p >= 1. Sparse precomputed matrices remain supported;
stored zeros represent edges and missing entries represent absent edges.

KNN distance mode selects `n_neighbors + 1` entries; connectivity mode selects
`n_neighbors`. An omitted transform query excludes each fitted row itself.
`fit_transform` supplies the training values as an explicit query, so geometric
self neighbors are eligible. CSR fit copies follow sklearn's object-identity
semantics: cosine roundoff can leave a positive diagonal distance, which matters
at radius zero. Radius distance rows are sorted by distance; connectivity row
order follows the sklearn dense or sparse query path. Tied KNN selections follow
the corresponding backend rather than a common cross-storage tie rule.

The optional native `self_query` argument asserts that an explicit query has the
owned training storage. It is a Fortran storage adapter, not a sklearn
constructor parameter. The example uses only sklearn algorithms.

### Fitted CSR cosine KNN functional graphs

`kneighbors_graph` on a CSR-fitted `nearest_neighbors`,
`kneighbors_classifier`, or `kneighbors_regressor` uses the stored-entry cosine
neighbor reduction. Raw duplicate entries are normalized and accumulated in
the reference storage order before neighbor selection, including counts near
the fitted sample limit. Training-query identity and `include_self` are handled
separately, preserving the reference diagonal and self-exclusion behavior.
Caller CSR storage remains unchanged. This is a correction to existing sklearn
functional graph behavior, with no additional algorithm or extension.


### Manhattan distances: dense and raw CSR

`manhattan_distances(x, y)` accepts real64 dense arrays, CSR matrices, or either mixed orientation. Omit `y` for a dense or sparse self-distance matrix. Import it from `sklearn_metrics`, `sklearn`, or `sklearn_manhattan`. Results are owned dense arrays of shape (samples_x, samples_y).

CSR pointers and indices are 1-based. Unsorted rows, duplicate columns and explicit zeros are accepted. The implementation sorts and sums duplicates on owned copies, preserving input storage; scikit-learn canonicalizes its CSR inputs in-place. Inputs must be nonempty, have matching feature counts and initially finite values. Finite duplicate sums and distance arithmetic may still overflow, preserving source Inf/NaN results. Mixed dense inputs inherit native CSR conversion/index range limits. All successful calls preserve IEEE flags and halting modes. CSR/CSR workspace scales with stored entries and row pointers, in addition to the dense output. Laplacian kernels share this distance core.


### Euclidean distances: raw CSR and norm hints

`euclidean_distances(x, y, squared, x_norm_squared=..., y_norm_squared=...)` accepts real64 dense matrices, CSR matrices, or either mixed orientation. `y`, `squared`, and both hints are optional; omitted `y` computes self distances. The existing third positional `squared` argument remains supported. Import from `sklearn_metrics`, `sklearn`, or `sklearn_euclidean`. Results are owned dense arrays.

Each hint is a numeric vector of sample length or a matrix shaped (samples,1) or (1,samples). Real64, real32, signed integer kinds and logical hints are accepted. Real32 hints are validated but ignored. Hints must be finite; supplied finite values are used without checking their consistency with the inputs. Self calls reuse X norms and ignore Y hints after validating them. Omitted-Y and explicitly associated native arguments follow the self contract and force a zero diagonal; separate copies follow the cross contract. This maps Python object identity to native Fortran association.

Unsorted CSR rows, duplicate columns and explicit zeros are retained. Sparse norms and products operate on original stored entries rather than coalesced dense rows. Inputs must have samples, matching positive feature counts and initially finite values. Arithmetic overflow may produce Inf/NaN, with self diagonals still zero. The function preserves input/hint storage and IEEE state. CSR/CSR workspace is bounded by stored entries and rows, plus the dense sample-by-sample output; dense-only dot/norm rounding follows the shared source-compatible kernel helpers. Feature arrays remain real64.


### Linear kernels and cosine similarity: typed output

`linear_kernel(x, y, dense_output)` and `cosine_similarity(x, y, dense_output)` accept real64 dense matrices, CSR matrices, or either mixed orientation. `y` and the logical `dense_output` argument are optional. The functions return owned dense arrays. Both names are available from `sklearn_metrics`, `sklearn`, and `sklearn_pairwise_products`.

For sklearn sparse output (`dense_output=False` with two CSR operands), call `linear_kernel_csr(x, y)` or `cosine_similarity_csr(x, y)`, which return owned CSR matrices. These typed return adapters also accept omitted `y`. Passing False to the ordinary function with two CSR operands gives a diagnostic naming the CSR helper; Fortran cannot select a function result type at runtime. With dense or mixed operands, False still returns dense output, matching sklearn.

Inputs must be nonempty, have matching feature counts and initially finite values. Unsorted CSR rows, duplicates and explicit zeros are accepted and preserved in the caller. Sparse normalization uses original stored entries. Cosine similarities are not clipped; raw duplicates may yield similarities above one, and zero rows yield zero similarities. CSR result columns follow SciPy traversal order, computed zeros are omitted and arithmetic NaNs retained. Successful calls preserve IEEE flags and halting modes. Sparse-result workspace is bounded by entries, row counts and reachable output entries; no dense sample-by-sample result or feature-width array is required. Native CSR indexing/storage bounds apply.

A small typed-return example:

```fortran
use sklearn, only: dp, cosine_similarity, cosine_similarity_csr
use sklearn_sparse, only: csr_matrix, csr_from_arrays
type(csr_matrix) :: x, sparse_result
real(dp), allocatable :: dense_result(:,:)
x = csr_from_arrays(2, 3, [1,3,4], [1,3,2], [1._dp,2._dp,3._dp])
dense_result = cosine_similarity(x)
sparse_result = cosine_similarity_csr(x)
```


### Public nonlinear kernels

`rbf_kernel(x, y, gamma)`, `polynomial_kernel(x, y, degree, gamma, coef0)` and `sigmoid_kernel(x, y, gamma, coef0)` accept real64 dense matrices, CSR matrices, and either mixed orientation. All arguments after `x` are optional, except that mixed inputs require `y`; omitted `y` computes self kernels. All return owned dense arrays. Import from `sklearn_metrics`, `sklearn`, or `sklearn_public_kernels`.

Scalar gamma must be finite and nonnegative, degree must be a finite real at least one, and coef0 must be finite. Defaults are 1/n_features, 3 and 1 respectively. Real64/real32, standard signed integer kinds and logical scalar values are supported. Real polynomial degrees use source-compatible floating power, retaining NaNs for negative bases with fractional powers.

Legacy gamma arrays broadcast over the output matrix, not over feature columns. A vector has length 1 or samples_y; a matrix has each dimension equal to 1 or the corresponding output dimension. This source legacy route allows negative and nonfinite values. RBF negates integer arrays in their original dtype, including minimum-value wrapping; boolean gamma arrays are rejected for RBF and accepted by polynomial/sigmoid. Use a one-element native array to represent a zero-dimensional NumPy parameter array. Degree and coef0 are scalar-only.

Unsorted/duplicate CSR inputs are retained without caller mutation. RBF uses source stored-entry norms and dot products; polynomial and sigmoid use shared safe products. Successful calls preserve parameter/input storage and IEEE state. Public degree constraints are separate from estimator controls: SVM adapters retain integer degree zero, and KernelPCA uses kernel dispatch.

```fortran
use sklearn, only: dp, polynomial_kernel, rbf_kernel
use sklearn_sparse, only: csr_matrix, csr_from_arrays
type(csr_matrix) :: x
real(dp), allocatable :: k(:,:)
x = csr_from_arrays(2, 3, [1,3,4], [1,3,2], [1._dp,2._dp,3._dp])
k = rbf_kernel(x, gamma=0.5_dp)
k = polynomial_kernel(x, degree=1.5_dp, coef0=2._dp)
```

### KernelPCA real polynomial degree

`kernel_pca%degree` is a real64 scalar, default `3`, and accepts finite values
greater than or equal to zero, matching scikit-learn 1.6.1. This includes
fractional degrees below one and degree zero. Validation also applies when the
selected kernel ignores degree. Assignments such as `model%degree=2` still
work; structure constructors require a real argument, for example
`kernel_pca(degree=2._dp)`.

The same degree is used for dense/CSR fitting, either query storage, and dense
learned inverse transforms. Fractional powers can produce nonfinite kernels
or significant negative eigenvalues; these retain the existing rejection
checks. A valid degree does not guarantee a positive semidefinite kernel.
Sparse inverse fitting, sparse precomputed kernels and ARPACK remain outside
the supported KernelPCA interface. All fits retain a dense centered Gram matrix.

```fortran
use sklearn, only: dp, kernel_pca
type(kernel_pca) :: model
real(dp) :: x(4,1)
real(dp), allocatable :: embedding(:,:)
x(:,1) = [0._dp, 0.1_dp, 0.4_dp, 0.8_dp]
model%kernel = 'poly'
model%degree = 2.5_dp
model%n_components = 2
embedding = model%fit_transform(x)
```

### KernelPCA callable kernels

Set `%kernel='callable'` and associate `%kernel_function` with a function taking
two real64 row vectors and returning a real64 scalar. Dense and CSR fitting,
both query storage types, and dense learned inverse transforms use that same
callback. The callable remains borrowed; its procedure and any host/module
state must remain valid while the model uses it. Model assignment copies the
procedure association. Named-kernel refits ignore the stored procedure pointer.

The callback receives dense vectors, including when feature input is CSR. Rows
are materialized with duplicate entries summed; callable evaluation can require
feature-width scratch storage. This typed row interface is an explicit Fortran
adaptation of sklearn's callable interface, whose Python functions may also
receive sparse rows. It does not imply sparse callback algorithms or bounded
workspace independent of feature count. Fitting still uses a dense Gram matrix.

There is no native kernel_params dictionary. Carry callback-specific parameters
in host or module state. The estimator's gamma, degree and coef0 are validated
but are not automatically passed to the callback. Dense inverse fitting calls
the same function on latent rows. Missing or subsequently cleared callbacks
produce diagnostics. CSR inverse fitting remains unsupported.
Callback kernel matrices must be finite; training retains the existing
positive-semidefinite checks. Nonfinite query kernels are rejected before
centering, matching KernelCenterer's source validation.

KernelPCA's named kernels remain linear, RBF, polynomial ('poly'), sigmoid,
cosine and dense precomputed. The retained native 'polynomial' spelling is an
alias for 'poly'. Other strings, including 'laplacian', 'chi2' and 'additive_chi2',
are rejected for both dense and CSR fits, matching sklearn's named-parameter
restriction. Custom kernels can be supplied through the callable interface.

```fortran
program custom_kernel_example
  use sklearn, only: dp, kernel_pca
  implicit none
  type(kernel_pca) :: model
  real(dp) :: x(4,1), scale
  real(dp), allocatable :: embedding(:,:)
  x(:,1) = [0._dp, 0.1_dp, 0.4_dp, 0.8_dp]
  scale = 0.5_dp
  model%n_components = 2
  model%kernel = 'callable'
  model%kernel_function => custom_kernel
  embedding = model%fit_transform(x)
contains
  function custom_kernel(a,b) result(value)
    real(dp), intent(in) :: a(:), b(:)
    real(dp) :: value
    value = exp(-scale*sum(abs(a-b)))
  end function
end program
```


## Robust covariance public postprocessing

Both `min_cov_det` and `elliptic_envelope` provide:

```fortran
corrected = model%correct_covariance(data)
call model%reweight_covariance(data, location, covariance, support)
call model%reweight_covariance(data) ! Optional outputs may be discarded.
```

`corrected` and `covariance` are allocatable real64 matrices, `location` is
an allocatable real64 vector, and `support` is an allocatable logical vector.
Returned arrays own their storage. Named optional arguments are supported.
These methods operate on current estimator state; they do not rerun FastMCD.

Correction uses `raw_covariance_`, current `dist_` and current `support_`.
It returns the corrected raw covariance and normalizes distances in place,
without replacing `covariance_`, `precision_`, `location_` or `support_`.
Only the data feature width enters its calculation. Repeated correction
uses the already normalized distances; the result is not cumulative.
Reweighting selects `dist_ < chi2.isf(.025, size(data,2))`, updates fitted
moments, support, precision cache and distances, and leaves raw fields intact.
The data row count must match the distance count. `assume_centered` and
`store_precision` apply; a disabled precision cache is cleared. Standalone
EllipticEnvelope calls preserve `offset_`, as in sklearn.

Fitting installs the raw estimates, calls `correct_covariance` (discarding its
returned covariance), then calls `reweight_covariance`, matching sklearn's
sequence. Both explicit calls and fitting use the same translated SciPy
fixed-probability inverse-gamma kernels. On the validated Windows/GCC runtime,
18,440 quantile values match SciPy 1.15.3 bit-for-bit. The scalar adapter
reproduces the reference MinGW math precision and restores its thread-local
control word; other targets use standard C libm. Existing FastMCD search and
native pseudoinverse limitations remain documented in COVERAGE.md.

```fortran
program robust_postprocess_example
  use sklearn, only: dp, min_cov_det
  implicit none
  type(min_cov_det) :: model
  real(dp) :: x(7,1)
  real(dp), allocatable :: corrected(:,:), location(:), covariance(:,:)
  logical, allocatable :: support(:)
  x(:,1) = [0._dp, 1._dp, 2._dp, 3._dp, 4._dp, 5._dp, 20._dp]
  model%random_state = 7
  call model%fit(x)
  corrected = model%correct_covariance(x)
  call model%reweight_covariance(x, location, covariance, support)
  print *, location, covariance, count(support)
end program
```


## Raw FastMCD selection

`fast_mcd` retains its allocated location/covariance/support/distance outputs.
Concentration supports use NumPy-compatible partial partitioning, while
candidate and univariate boundary ordering use NumPy-compatible argsort.
One-feature variance uses selected rows in original input order and their
own mean. The shortest-half location is retained independently, as in sklearn.
Native `support_fraction=0` selects the automatic support-size rule. Automatic
support larger than the row count is rejected, matching the reference's
partition failure. Finite inputs can produce nonfinite raw results at extreme
scales, following the reference arithmetic; nonfinite covariance needed for
precision is rejected. Successful calls preserve IEEE state and input data.

```fortran
program fast_mcd_selection_example
  use sklearn, only: dp, fast_mcd
  implicit none
  real(dp) :: x(17,1)
  real(dp), allocatable :: location(:), covariance(:,:), distances(:)
  logical, allocatable :: support(:)
  integer :: i
  x(:,1) = [(real(i-1,dp), i=1,17)]
  call fast_mcd(x, location, covariance, support, distances, random_state=7)
  print *, location, covariance, count(support)
  print *, pack([(i,i=1,17)], support)
end program
```

On the validated reference this returns location 8, covariance 8.25, and the
ten rows 5 through 14. Singular multivariate supports with no more rows than
features can have nonunique zero-determinant estimates. Two documented
fixtures still select different valid supports from sklearn; the strict audit
retains those differences. See COVERAGE.md and compare_fast_mcd_selection.py.


## Successive-halving parameter search

`halving_grid_search_cv` and `halving_random_search_cv` implement the experimental
scikit-learn 1.6.1 HalvingGridSearchCV and HalvingRandomSearchCV counterparts.
Import them from `sklearn_search` or `sklearn`. They inherit the existing search
estimator, parameter-grid, scorer, callback, explicit-fold, prediction and score
interfaces, including real/integer vector targets and real/integer/logical matrix
targets with the supported native base estimators. Both use `param_grid`; the
random variant interprets it as parameter distributions through the existing
`parameter_axis%rvs` interface. Each fit clones models independently per fold;
surviving candidates are trained afresh rather than warm-started between rounds.

Set `factor` (real, default 3, greater than one), `resource` (default 'n_samples'),
`aggressive_elimination` (default false), and integer `random_state` (default 0).
Positive `min_resources` and `max_resources` select explicit counts. Zero is the
native sentinel: max_resources=0 means Source 'auto'; min_resources=0 consults
`min_resources_mode`, which accepts 'auto', 'smallest' or 'exhaust'. Mode 'auto'
selects the class default: exhaust for grid search, smallest for random search.
The random type adds `n_candidates`; zero means Source 'exhaust', positive values
select a sampling count. Both candidates and minimum resources cannot exhaust
simultaneously. Native zero sentinels are not explicit Source zero counts.

For n_samples, default smallest resources are twice the fold count, multiplied
by class count for classifiers. Both train and test fold indices are subsampled
without replacement, with the same integer seed restarted for every draw, as in
Source. Resource fractions are relative to the full input row count, even with
custom CV indices. Explicit `cv_splits` remain unchanged. A non-sample resource
must be an integer-valued supported parameter name, including supported nested
names, with explicit max_resources; it cannot occur in the searched axes.

Resource counts grow geometrically, with Source exhaust adjustment and optional
repeated low-resource rounds for aggressive elimination. Elimination retains
ceil(candidate_count/factor) candidates in NumPy argsort tail order, moving NaNs
to the front before selection. Best selection considers only the final round,
chooses its first maximum, and chooses its first candidate if all scores are
NaN. Final refitting uses every input row with the winning resource parameter.

`n_candidates_`, `n_resources_`, `n_iterations_`, `n_required_iterations_`,
`n_possible_iterations_`, `n_remaining_candidates_`, `min_resources_` and
`max_resources_` expose the schedule. `cv_results_` has zero-based `iter(:)` and
`n_resources(:)` columns alongside the existing candidate/fold/score/timing
arrays; ranks cover all rounds. `best_index_` is one-based in that concatenated
table. Ordinary grid/randomized results leave the two new columns unallocated.
Constructor grids survive fitting and repeated fitting; copied fitted searches
own their state. Base `folds_` records original folds, not a mutable RNG splitter.

The inherited native default return_train_score is false; set it true for
Source's halving default. Single-metric scoring and boolean refit are supported;
multimetric scoring, callable refit, numeric error_score, sparse feature arrays,
unsupervised/no-target fitting, parallel jobs, Python RNG objects and generic
metadata routing are outside this interface. Base-estimator numerical and storage
limits still apply. Invalid inputs terminate through the native error-stop API.

```fortran
program successive_halving_example
  use sklearn,only:dp,ridge,halving_grid_search_cv,param
  implicit none
  type(halving_grid_search_cv)::search
  type(ridge)::base
  real(dp)::x(72,2),y(72)
  real(dp),allocatable::prediction(:)
  integer::i
  do i=1,72
    x(i,:)=[real(i,dp)/20,sin(real(i,dp))]
  end do
  y=1+2*x(:,1)-.5_dp*x(:,2)
  allocate(search%estimator,source=base)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='alpha'
  search%param_grid(1)%axes(1)%values=[param(.0001_dp),param(.01_dp),param(.1_dp), &
    param(.5_dp),param(1._dp),param(3._dp),param(10._dp),param(30._dp),param(100._dp)]
  search%cv=3;search%factor=3;search%min_resources=8;search%random_state=7
  search%scoring='neg_mean_squared_error'
  call search%fit(x,y)
  prediction=search%predict(x)
  print *,search%n_candidates_ ! 9, 3, 1
  print *,search%n_resources_  ! 8, 24, 72
  print *,size(prediction)    ! 72
end program
```

The example prints candidate counts 9, 3, 1, resource counts 8, 24, 72 and
prediction count 72. See example/successive_halving.f90.


## Dense/CSR PCA with ARPACK and covariance fitting

`pca%fit` and `%fit_transform` accept the native real64 `csr_matrix` for
`svd_solver='auto'`, 'arpack' or 'covariance_eigh'. Sparse 'auto' selects ARPACK,
independently of dense automatic routing. Dense input also accepts the new
explicit 'arpack' solver. The native constructor still defaults to 'full'; set
'auto' explicitly for Source sparse automatic routing. CSR with 'full' or
'randomized' is rejected, as in sklearn 1.6.1. CSC and float32 storage remain
unexposed. New `n_features_in_` joins the existing fitted sample/component counts.

`tol` is finite and nonnegative, default zero. ARPACK requires an integer count
strictly between zero and min(samples,features). The native count sentinel
n_components=0 means Source None: ARPACK selects min(shape)-1, other solvers
retain min(shape). Explicit dimension_mode='zero', 'variance' and 'mle' are
rejected by ARPACK. The sparse covariance solver supports the existing count,
zero, variance-fraction and Minka modes, including the samples>=features MLE
constraint. Existing native dense constructor and dimension-mode conventions
are retained.

The internal ARPACK-NG adapter follows scipy svds: operate on the smaller normal
operator, use Source's seeded uniform starting vector, pass tol squared to the
eigensolver, orthogonalize the returned basis, compute a posterior thin SVD,
and orient components by the largest absolute right coordinate. ncv defaults
to min(q,max(2*k+1,20)), and maximum update iterations to 10*q, where q is the
smaller input dimension. The actual ARPACK symmetric restart routines and their
reference BLAS/LAPACK support are vendored under retained BSD terms. No external
ARPACK, BLAS or LAPACK DLL is required. The posterior SVD/QR use the existing
native kernels; nonunique bases and ill-conditioned numerical trajectories keep
their documented native limitations. ARPACK contains saved state, so concurrent
calls within one process must be serialized. It does not alter Fortran's global
random-number stream.

CSR ARPACK applies centering implicitly in forward/transpose products. It stores
a smaller-side Lanczos basis and thin projected factors, without allocating a
dense input or a full feature covariance. CSR covariance_eigh accumulates the
feature-square Gram matrix directly from stored entries; feature-square storage
is intrinsic to that solver. Duplicate/unsorted indices and explicit zeros are
preserved. Its mean scales stored values before column accumulation, as scipy
sparse mean does; ARPACK reuses sklearn-compatible sparse mean/variance moments.
Successful sparse fitting restores the caller's IEEE flags and halting modes.

`transform` accepts dense or CSR queries after either dense or sparse fitting;
sparse projection subtracts the projected mean after the sparse matrix product.
`inverse_transform` accepts dense or CSR latent scores and returns dense feature
rows, with the Source whitening rescaling. Zero-width latent CSR scores are
valid for covariance models with zero components. Fit-transform returns the
ARPACK left factors (and sqrt(n_samples-1) under whitening), preserving Source's
separate fit-transform and transform computations. Outputs own their storage.

`get_covariance` and `get_precision` still require feature-square output storage.
`score_samples` and `score` take dense queries, as in the baseline Source API.
Raw duplicate storage can make the Source ARPACK noise estimate negative; it is
retained rather than clamped. Negative-noise precision uses Source's matrix
inversion lemma and log-determinant scoring, including negative-infinite scores
for nonpositive determinant. The existing zero-noise/singular positive-model
precision/scoring restrictions remain. No probability interpretation is claimed
for the negative-noise computational corner case.

Nested parameter search now forwards PCA solver, tolerance, oversampling, power
normalizer, iterated-power and seed controls. Its n_components parameter accepts
param() for None, param(integer) for counts (including explicit zero), real
fractions and param('mle'). Thus param(0) selects zero components while the bare
native n_components=0 field keeps its legacy None sentinel. Parameter-only PCA
clones clear all fitted arrays/counts and retain constructor controls. Dense
Pipeline search supports the new solver through existing composition adapters;
this addition does not broaden the generic Pipeline sparse-input interface.

```fortran
program sparse_pca_arpack_example
  use sklearn,only:dp,pca
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  type(pca)::model,covariance
  type(csr_matrix)::x
  real(dp),allocatable::scores(:,:),projected(:,:)
  x=csr_from_arrays(6,4,[1,3,4,5,7,9,11],[1,4,2,3,1,4,2,3,3,4], &
    [1._dp,2._dp,3._dp,4._dp,2._dp,1._dp,2._dp,1._dp,3._dp,1._dp])
  model%svd_solver='auto';model%n_components=2;model%random_state=7
  scores=model%fit_transform(x);projected=model%transform(x)
  covariance%svd_solver='covariance_eigh';covariance%n_components=2
  call covariance%fit(x)
  print *,trim(model%fit_svd_solver_) ! arpack
  print *,shape(scores)              ! 6, 2
  print *,maxval(abs(scores-projected))
  print *,maxval(abs(model%explained_variance_-covariance%explained_variance_))
end program
```

The example selects 'arpack', returns a 6-by-2 dense score matrix and prints two
small differences between equivalent projections/spectra.


## Dense and CSR TruncatedSVD ARPACK

`truncated_svd%algorithm='arpack'` adds dense/CSR fit, fit_transform and
transform using the namespaced symmetric ARPACK backend. `tol=0._dp` is the
default; finite nonnegative tolerances are accepted. ARPACK requires at least
two input features and `0 < n_components < min(n_samples,n_features)`. The
existing native default `algorithm='full'` is retained. CSR fitting accepts
randomized and ARPACK algorithms; full fitting remains dense only.

The smaller normal operator uses matrix/vector products, without allocating a
dense CSR design or a square normal matrix. Seeded starting vectors, tolerance
squaring, posterior QR/SVD and right-vector sign selection follow the sklearn
1.6.1 / SciPy svds contracts. Fitted arrays and n_features_in_ are owned; input
storage, global Fortran RNG and IEEE state are preserved. ARPACK's saved backend
state requires serialized calls within a process.

For ARPACK with zero tolerance, fit_transform and the fitted variance use U*S;
transform always computes X*V. With positive tolerance, fit_transform also uses
X*V, as in sklearn. Explained variance is population variance of these training
coordinates. Its denominator uses the Source raw-CSR moment algorithm, including
noncanonical duplicate behavior. The existing randomized route retains its
documented canonical-matrix variance convention. Inverse transformation takes
a dense latent matrix and returns a dense feature matrix.

Constant input has zero total feature variance, so ARPACK variance ratios remain
undefined. Two zero-tolerance reference fixtures yield Source infinity versus
native NaN from tiny coordinate-variance differences. These are recorded as
strict Source differences; an independent zero-total-variance certificate does
not imply equality. No ordinary comparison tolerance is widened.

TruncatedSVD constructor-only cloning and nested search accept n_components,
algorithm, tol, n_iter, n_oversamples, power_iteration_normalizer and random_state.
See `example/truncated_arpack.f90` for a CSR example.


## KernelPCA ARPACK and automatic solver selection

`kernel_pca%eigen_solver='arpack'` uses the shared namespaced ARPACK backend
with largest-algebraic (`LA`) eigenvalue selection, Source-seeded initial
vectors and direct `tol=0._dp` by default. Finite nonnegative tolerances are
accepted. Native `max_iter=0` represents Source None (10*n_samples iterations);
positive integers set an explicit limit. Nonconvergence produces a controlled
native diagnostic containing the ARPACK info code.

Explicit `eigen_solver='auto'` follows sklearn 1.6.1: ARPACK when n_samples>200
and the clipped component count is less than 10; dense otherwise. The native
default remains 'dense'. Requested ARPACK with a component count at least the
sample count uses the dense fallback, matching SciPy eigsh on a dense kernel.
The existing n_components=0/None and remove_zero_eig rules remain unchanged.

Dense/CSR designs, mixed dense/CSR queries, noncanonical CSR entries, built-in
and row-callback kernels use their existing Gram construction and projection
paths. Precomputed input remains dense only. Learned inverse fitting remains
dense-design only and rejects precomputed kernels. The selected eigenvalues
undergo the existing PSD checks; unselected negative eigenvalues are not grounds
for rejection, as in Source. This distinction requires LA rather than LM.

KernelPCA still allocates the dense sample-by-sample kernel matrix. ARPACK avoids
the full dense eigendecomposition but does not make kernel storage linear.
The backend has saved state and requires serialized calls within a process.
Existing dense/randomized operations, centering, projection and inverse bodies
are retained. See `example/kernel_arpack.f90`.


## SpectralEmbedding ARPACK and LOBPCG

`spectral_embedding` adds `eigen_solver='arpack'|'lobpcg'`, scalar
`random_state=0` and `eigen_tol=-1._dp` (Source 'auto'). The native 'dense'
default retains the existing Jacobi implementation. Explicit nonnegative
tolerances are supported; ARPACK auto uses zero and LOBPCG follows SciPy's
standard default residual tolerance. `fit` and `fit_transform` support the
existing dense/CSR design and precomputed-affinity routes. The functional
`spectral_embedding(adjacency,...)` interface accepts these controls as optional
keywords after its existing component/normalization/drop arguments.

ARPACK uses actual normal shift-invert mode on the negative Laplacian with
sigma=1, seeded uniform starting vectors, pivoted LU solve actions and original
eigenvalue extraction. CSR and dense Laplacians retain their Source-specific
degree reductions and normalization order. Source's small dense fallback and
sparse k>=n rejection apply. Explicit LOBPCG follows Source's small dense
shortcut, Gaussian block initialization, active residual columns, restart
logic, generalized Rayleigh-Ritz steps, best-iterate selection and final
postprocessing. The internal implementation covers the standard real symmetric
case used by sklearn; generalized mass matrices, constraints and preconditioners
are outside this internal helper's interface.

A singular sparse shift falls back to LOBPCG. The pinned SciPy dense LU path
propagates a nonfinite-solve error for the same singular shift; native fitting
retains that controlled rejection. LOBPCG may return a best approximation before
meeting tolerance, as Source does with a warning. Native diagnostic fields
`eigen_solver_used_` and `eigen_info_` identify the actual solver and status
(0 meets the helper tolerance, 1 retains an unconverged best block). Dense
shortcuts report 'dense'. The status considers the full internal block, which
can include unused extra vectors. Repeated eigenspaces retain their existing
basis ambiguity; exact entry equality is not generally meaningful there.

The new functional dense routes ignore diagonal self-loops before validating
the Laplacian, including NaN/Inf self-loops, as Source does. Estimator input
validation and sparse functional paths still reject nonfinite input. Existing
legacy dense validation remains unchanged. `eigen_solver='amg'`, callable
estimator affinities and general Python RNG objects remain outside this API.

ARPACK calls must be serialized within a process. Affinity/Laplacian storage
and LU factors remain dense. CSR inputs therefore
do not imply memory proportional to nnz for spectral decomposition. See
`example/spectral_arpack.f90`.

One internal LOBPCG diagnostic deliberately retains a Source difference: an
exactly rank-deficient initial block can pass SciPy's floating-point Cholesky
check and return warned, unconverged results, while the native helper reports
a controlled breakdown. Ordinary valid-initial-block comparisons remain
strict. The explicit --allow-dependent-breakdown validator policy records
this difference in source_failures and does not assert Source equality.


Legacy dense SpectralClustering can retain a different valid basis at a repeated
cutoff eigenvalue and therefore different labels from Source. Four raw-CSR
precomputed-neighbor fixtures retain this pre-existing difference. Their
actual native embeddings satisfy the eigenpair constraints, and independent
Source QR/k-means assignment on each native embedding reproduces every native
label. This validates the retained state/assignment, not Source label equality;
the diagnostics remain explicit in the coverage and validation reports.


## SpectralClustering ARPACK, LOBPCG and functional interface

The spectral_clustering type adds eigen_solver='arpack'/'lobpcg', eigen_tol
(-1 for auto), eigen_solver_used_ and eigen_info_. The legacy native default
remains 'dense'. Controls are appended after the original type components.
The solver's mutable NumPy-compatible RNG is passed directly into k-means or
discretize assignment; QR assignment is deterministic. ARPACK consumes its
uniform starting vector even when a full-rank request falls back to dense.
Iterative LOBPCG rejects a single embedding vector, matching sklearn 1.6.1;
small dense LOBPCG shortcuts retain their distinct behavior.

The generic spectral_clustering(affinity, n_clusters, n_components,
eigen_solver, random_state, n_init, eigen_tol, assign_labels) accepts dense
or CSR precomputed affinity and returns integer labels. All arguments after
affinity are optional. Defaults are 8 clusters, components equal to clusters,
'arpack', seed 0, 10 restarts, auto tolerance and 'kmeans'. Assignment may also
be 'discretize' or 'cluster_qr'. Explicit 'dense' selects the legacy native
route. See example/spectral_clustering_solvers.f90 for facade usage.

Spectral matrices and shifted LU factors remain dense even for CSR inputs.
AMG remains unbound. Actual fallback and unconverged best-block status follow
the SpectralEmbedding diagnostics above. Exact clustering equality is not
promised for signed or degenerate graphs: the reference audit retains strict
label/coordinate differences and records Source assignment replay, exact RNG
checkpoints, selected-eigenpair residuals and actual backend traces.


## LogisticRegression L-BFGS and CSR interfaces

Set logistic_regression%solver='lbfgs' for the sklearn 1.6.1 L-BFGS-B path.
It fits binary logistic or joint multinomial probabilities, using coefficient
packing compatible with Source, an unpenalized intercept, 10 correction pairs,
50 line-search steps, 64*epsilon relative stopping and direct tol/max_iter.
The regularizer is 1/(C*sum(sample_weight)), including implicit unit weights.
penalty='none' disables regularization; penalty='l2' is the default. C must be
positive (positive infinity is allowed); tol and max_iter may be zero.
solver_used_, converged_, n_iter_ and optimization_message_ report the actual
backend and termination. A zero iteration cap can still update the coefficients
once, as SciPy does, while n_iter_ is capped at zero.

Fit, decision_function, predict_proba, predict and score accept dense or CSR
inputs. CSR fitting requires lbfgs, uses stored entries directly and allocates
no dense design or feature-square Hessian. Mixed training/query storage is
supported. Signed and zero sample weights follow Source optimizer behavior;
unbounded objectives or line-search failures can return warning/status fits.
No convergence warning is printed; inspect the native diagnostics.

The existing native default remains solver='native-newton', preserving its
historical numerical and regularization conventions. L-BFGS does not apply
the native Newton multinomial intercept gauge correction. Class-weight
setters, explicit multiclass controls and base warm starts are described below.
Other sklearn solvers remain future work.

Dense LogisticRegressionCV propagates solver='lbfgs' to its warm coefficient
paths and refit. It retains its existing class-weight, fold and scoring controls.
CSR CV fitting/scoring with L-BFGS is documented below. CV retains its
existing class-mass/weight validation limits; L-BFGS supports zero tolerance.
Typed search accepts solver and penalty.
See example/logistic_lbfgs.f90 for facade usage.


## Logistic class weights and explicit multiclass fitting

For solver='lbfgs', multi_class accepts 'auto', 'ovr' or 'multinomial'. Auto
uses one binary logit for two classes and a joint multinomial fit otherwise.
Explicit OvR solves independent binary heads for each of three or more classes.
Its sigmoid probabilities are normalized across heads. Explicit multinomial
with two classes optimizes both logits, stores the positive class row and uses
softmax([-decision, decision]) for probabilities. The reported decision remains
the stored positive-class logit, following sklearn 1.6.1.

Call set_class_weight('none'), set_class_weight('balanced') or
set_class_weight(mapping), where mapping is the existing class_weight_map with
integer labels and real weights. Custom maps refer to original target labels;
missing keys default to one under the Source map-validation rules. Balanced
OvR computes weights separately on every binary mask. Multinomial balancing
uses original class counts. Class factors multiply sample weights before
regularization is scaled. The typed setters replace prior map/mode choices.
None/positive maps, signed/zero factors and nonfinite Source optimizer outcomes
are retained; inspect termination diagnostics and documented comparison gaps.

n_iter_per_class_, converged_per_class_ and optimization_messages_ describe
all actual solver calls: one entry for binary/joint fits or one per OvR head.
The retained scalar n_iter_ is their maximum, converged_ requires every head,
and optimization_message_ selects a failed head when present. multi_class_used_
records fitting dispatch; probability prediction follows the current multi_class
parameter, as Source does. These fields describe base LogisticRegression fits;
CV retains its existing path/status arrays. Native Newton retains its old default and supports
only the pre-existing auto/no-class-weight control combination.

Dense LogisticRegressionCV accepts the typed class-weight setters as well as
its existing legacy class-weight fields; setters clear those legacy choices.
L-BFGS CV supports all three multiclass modes through the class-indexed path
layouts documented below. Existing positive/nonnegative CV weight limits remain. Base
class weighting, explicit multiclass controls and typed search support are
implemented; additional solvers remain future work. Base warm starts are
documented below. Search
accepts multi_class and class_weight='balanced'/typed None; typed None also
selects no penalty. See example/logistic_class_weights.f90.


## Complete L-BFGS CV multiclass path layouts

LogisticRegressionCV with solver='lbfgs' now supports multi_class='auto',
'ovr' and 'multinomial' for binary and multiclass targets. OvR uses independent
binary validation scores and selects/refits C for each class. Multinomial
selects one shared C and repeats scores across public coefficient rows. Binary
multinomial paths preserve both optimizer rows between Cs while exposing only
the positive-class row. Refit initialization reconstructs the two rows from
the averaged positive row, matching the Source public initialization contract.

score_paths_ has shape (public coefficient rows,folds,Cs); n_iter_paths_ and
converged_paths_ have shape (actual solver heads,folds,Cs), with one head for a
joint solve. best_c_indices_by_class_ has shape (public coefficient rows,folds).
c_ and refit_init_ are class-indexed, including independent OvR choices.
Existing coefs_paths_ retains (public rows,folds,Cs,features+intercept).
The old scores_ and best_c_indices_ are first-public-row views. n_iter_path_
is the maximum across solver heads and converged_path_ requires all heads;
these equal their former values for joint/single-head fitting. Native Newton
retains its legacy auto-mode solver and publishes matching structured views.

With refit=False each class averages its independently selected fold paths and
C values; no refit-only status entries remain. L-BFGS CV accepts tol=0 and its
existing zero/two-iteration cap behavior. OvR multiclass CV supports per-head
ROC AUC selection; final multiclass scoring with the binary roc_auc scorer
still rejects the multiclass response, as Source does. Existing CV class-mass/
weight validation and scorer subset limits remain.
CSR CV fitting/scoring is documented below. Additional solvers remain future
work. See example/logistic_cv_multiclass.f90.


## CSR LogisticRegressionCV fitting and scoring

LogisticRegressionCV%fit accepts csr_matrix with solver='lbfgs' or 'newton-cg', sharing
all supported CV modes, grids, class weights, splitters, scoring and refit
layouts with dense fitting. Fold matrices copy only selected stored rows;
reordered/repeated row indices, unsorted columns, duplicate entries and
explicit zeros are retained. CSR copies use checked int64 stored-count totals
before allocation. No dense feature design or feature-square Hessian is made.
Dense and CSR fits share preparation and the same path/selection engine.

CV%score also accepts CSR queries, including models fitted densely. Fit and
query storage may differ. Dense/CSR paths use the existing four-score CV
contract; a multiclass final response with the binary roc_auc scorer remains
an explicit rejection. CSR fits require lbfgs or newton-cg; Native Newton keeps dense-only
fitting. Existing CV weight/class-mass and working-range limits remain.
See example/logistic_cv_sparse.f90.


## LogisticRegression warm fitting and clone boundaries

Base LogisticRegression adds warm_start (default false) to dense and CSR
fitting. When enabled and coef_ is allocated, the next fit copies the current
published coefficients and, when fit_intercept is true, intercepts before
replacing fitted arrays. It restarts the optimizer from that point; L-BFGS
history is not retained. Changing C, class/sample weights, data, targets,
multi_class or fit_intercept takes effect on the next fit. Disabling warm_start
starts from zero even when prior fitted arrays remain. With no coef_, an enabled
warm start is also a cold fit. Manually replaced public coefficients are used.

Binary multinomial starts expand the public positive row to negative/positive
optimizer rows. OvR reuses leading coefficient rows when reducing the class
count; joint multinomial requires its public row count to match. Shape checks
follow the source packed coefficient/intercept convention, including accepting
a packed row with exactly the new feature width and a zero new intercept.
Missing required intercepts and incompatible shapes reject explicitly. Existing
finite-array and estimator working-range checks remain. Native Newton also
accepts the copied initial point with its existing intercept-centering behavior;
it remains the documented native solver rather than a sklearn solver port.

Constructor-only clones used by native composition, validation and search
preserve warm_start and other base controls but omit coefficients, class arrays,
intercepts and optimizer diagnostics. Class-weight maps are copied independently.
Direct Pipeline.fit retains its contained estimator's warm state; cloning the
pipeline for CV/search clears it. Typed search accepts warm_start for the base
LogisticRegression type. LogisticRegressionCV retains its own internally warmed
C paths and has no new public warm-start search parameter; its inherited field
does not control those paths. See example/logistic_warm.f90.


## LogisticRegression and LogisticRegressionCV Newton-CG solver

Set solver='newton-cg' on base or CV logistic regression for sklearn's Newton-CG
algorithm. Dense and CSR fits share the existing class/sample-weight,
auto/OvR/multinomial, probability and fitted-state contracts. Base fits support
L2 or no penalty and published-point warm starts; CV retains its L2 C grids,
classwise scoring/selection, path layouts and refit/averaging contracts. Native
typed search already forwards solver to both estimator types.

Newton-CG uses pointwise gradient/Hessian formulas and Hessian-vector products,
truncated inner conjugate gradients, curvature stopping, a More-Thuente strong
Wolfe search, the source precision fallback and Wolfe2/zoom fallback. It forms
no feature-square Hessian. Binary products evaluate weighted rows without
materializing a second full design; multinomial products retain per-row class
probabilities. Sparse products traverse stored entries and preserve caller
storage. Binary CSR products cache the owned diagonal product, coalescing
duplicate weighted contributions in SciPy's entry order. Existing finite-input
and CV working-range/weight limits remain.

tol is the infinity-norm threshold for the normalized regularized gradient.
max_iter counts outer Newton updates; unlike L-BFGS, max_iter=0 performs no
updates. n_iter_per_class_ reports actual outer counts; solver_used_ identifies
newton-cg. converged_ is true only when the outer gradient check succeeds before
the cap; inspect optimization_messages_ for caps or line-search failure.
Zero total sample weight rejects when evaluating the weighted-average loss,
matching Source. Signed effective weights can produce indefinite or unbounded
objectives; termination status alone does not establish a minimum.
Nonfinite fitted coefficients can produce NaN probabilities/decisions. Queries
preserve caller IEEE state; class prediction follows NumPy's first-NaN argmax
rule, including first-class predictions for all-NaN multiclass decisions.

The native-newton default remains its separately documented native algorithm.
Other sklearn logistic solvers remain future work. See
example/logistic_newton_cg.f90.


## LogisticRegression and LogisticRegressionCV Newton-Cholesky solver

Set solver='newton-cholesky' on base or CV logistic regression. Dense and CSR
inputs share the existing class/sample weights, auto/OvR/multinomial modes,
base warm starts and CV C-path/refit controls. Base fits accept L2 or no penalty;
CV retains its L2 grids. Other logistic solver defaults remain unchanged.

This solver constructs the full coefficient Hessian. Memory grows quadratically
with feature count times optimizer class count, even for CSR inputs. Sparse
input traversal avoids creating a dense sample-by-feature design. Use Newton-CG
for large feature counts when a full Hessian would be impractical.

The algorithm follows sklearn 1.6.1's NewtonCholeskySolver: symmetric indefinite
factorization with condition estimation, multinomial gauge reduction, cached
predictions, backtracking with precision acceptance, gradient and Newton-decrement
stopping, and L-BFGS fallback. The selected LAPACK routines are namespaced and
retain their BSD license. Original package code remains MIT.

max_iter=0 performs setup/finalization without Newton updates. n_iter_per_class_
includes Source fallback accounting; a zero remaining L-BFGS budget can still
produce one update. optimization_messages_ identifies fallback and its reason.
Nonzero initial multinomial points retain Source's cached-prediction/gauge order;
returned coefficients alone need not reconstruct those intermediate predictions.

Development comparison: all 252 kernel cases match initial loss, gradient,
Hessian, iterations, convergence and fallback, including four paired zero-mass
rejections. Four unregularized separable cases retain strict final-coefficient
differences. Their separation/probability and reconstructed cached-gradient
certificates do not establish strict parameter parity. Final coherent estimator,
CV and package validation is tracked separately in the coverage record.

Newton-Cholesky validation note: checked and scoped-O3 builds and a fresh fpm
consumer pass native tests. Strict Source comparisons retain separable/signed-
weight trajectories, duplicate-C counts/indices and zero-tolerance path gaps.
The zero-tolerance path gap can be material despite matching final predictions;
inspect per-path convergence state. See docs/COVERAGE.md for the full record.


## LogisticRegression and LogisticRegressionCV LIBLINEAR solvers

Set solver='liblinear' for L2 primal trust-region Newton fitting, L2 dual
coordinate descent (dual=.true.), or L1 primal fitting (penalty='l1'). The
regularization applies to the synthetic intercept feature as well as ordinary
features; intercept_scaling controls its value. auto and ovr modes use
independent binary heads; multinomial is rejected. LIBLINEAR ignores warm_start
and any previously published coefficients. random_state is a native nonnegative
integer seed. CSR storage remains sparse; the L1 solver owns a sparse transpose.

The new constructor controls dual, intercept_scaling and random_state are
forwarded by typed parameter search and constructor-only cloning. dual requires
LIBLINEAR with L2. Existing solver defaults and non-LIBLINEAR arithmetic remain.
The native no-intercept result owns one zero per coefficient row; Source's
LIBLINEAR estimator instead publishes scalar zero in that case.

CV uses cold solves along its C grid, with a Source-compatible advancing seed
stream in each fold/head. Pinned sklearn 1.6.1 omits dual and intercept_scaling
from the final refit call: the native CV final refit likewise uses a primal
solver and unit intercept scaling. Fold fitting still honors both controls.
This convention is version-specific and distinct from base-estimator fitting.

The development audit matches all 360 primary binary-kernel cases and all 324
ordinary base-control cases for each of the three variants with intercept
scaling 3. Initial 288-case CV matrices match all three variants with scaling 1.
With scaling 3, L2 primal and dual match all 288; one L1 duplicate-C index differs
at roundoff in scores, with identical paths and matching final predictions.
Independent native KKT, ignored-warm-state and CV-refit tests pass. Final coherent
checked/optimized, clone/search/wide-sparse and external fpm verification is
recorded in the coverage document. No overall numerical-parity claim is made.

LIBLINEAR validation: both profiles pass 46 selected native programs, 360 kernel
cases, all three 324-case ordinary estimator matrices, L2 primal/dual CV matrices
and 180 additional row-filtering cases. L1 CV retains one duplicate-C index
difference from score roundoff, with identical numeric C values and paths.
LIBLINEAR requires positive tol; nonfinite TRON objectives or invalid CG
curvature fail through the native error path. See docs/COVERAGE.md for evidence
and the preserved Source 1.6.1 CV-refit and filtered-class conventions.
