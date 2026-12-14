# Public extension inventory

**Implemented public extensions: none.** All public estimator, transformer
and splitter types have a scikit-learn counterpart. Their
supported subsets and behavioral differences are documented in
[COVERAGE.md](COVERAGE.md); these differences are not additional algorithms.

This inventory covers public algorithms and integrations beyond the declared
scikit-learn baseline. Internal numerical helpers and faster implementations
of core algorithms are tracked through coverage/provenance instead. See the
classification and admission rules in [SCOPE.md](SCOPE.md).

## Candidates, not implemented

| Candidate | Possible upstream source | Status | Reason for separate identification |
| --- | --- | --- | --- |
| Self-organizing maps | KohonenF08 | Deferred | Additional estimator outside the current baseline |
| ONNX-to-Fortran export/inference | roseNNa | Deferred | Additional deployment integration |
| CNN/transformer networks | neural-fortran or ATHENA | Deferred | Additional network families beyond the baseline MLP estimators |
| PyTorch/LibTorch bridge | FTorch | Deferred | Additional framework integration and external runtime |

No candidate above is a dependency, vendored implementation, supported feature
or commitment to implement it. Upstream license observations and inspection
revisions are recorded in [UPSTREAM_REUSE.md](UPSTREAM_REUSE.md).

## Required record for each admitted extension

Use a separate entry containing all of these fields:

| Field | Required content |
| --- | --- |
| Name and status | Proposed, experimental, supported or deprecated; specify whether code is present |
| Purpose | Concrete benefit and reason for extending the core scope |
| API | Explicit `fsklearn_extra_*` module, public symbols and relevant options |
| Baseline distinction | Why it is an extension and how it differs from related scikit-learn behavior |
| Origin | Original implementation or upstream repository, immutable revision and source paths |
| Attribution and license | Authors/copyright holders, retained license files, notice entry and modifications |
| Dependencies | Runtime/build requirements and how the default build remains independent of optional runtimes |
| Validation | Relevant tests, examples, reference/benchmark methodology and known limits |
| Maintenance | Maintenance responsibility and compatibility expectations |

An admitted extension must be labeled in its API documentation and examples,
remain outside the default `use sklearn` facade, and be counted separately from
scikit-learn coverage. Do not claim scikit-learn parity for extension-only output.


## Core integer-width adaptation

The int64 population overload of sample_without_replacement uses the same
sklearn sampling algorithms with a documented 64-bit integer RNG adapter.
It is validated against the baseline's supported RandomState callback
configuration with explicit int64 randint; the installed Windows default
int32 callback's rejections are recorded separately. This is a precision/
storage adaptation under SCOPE.md, not a newly exposed algorithm, optimizer
or external integration. It adds no public extension to this inventory and
makes no stock-Windows equivalence claim for those wide rejected cases.


## Core softmax storage adaptation

softmax_inplace is a Fortran subroutine adapter to sklearn.utils.extmath.softmax
with copy=False. The owned softmax function corresponds to copy=True. These
are two storage forms of the same baseline algorithm, not additional public
algorithms or integrations; they are included in core coverage and the facade.
Input/output ownership and supported real64 ranks are documented in API.md.

## Core neighbor-query storage adaptation

The optional `self_query` argument on native neighbor graph transformers
expresses training-query storage semantics without Python object identity.
The dense overload requires the fitted shape and values; the CSR overload
requires the owned training storage. CSR fitting still follows sklearn's
copying behavior, so an explicit training query is distinct from an omitted
self-excluding query. This argument is a Fortran storage adapter for
KNeighborsTransformer and RadiusNeighborsTransformer, not another estimator,
search algorithm, or integration. It adds no public algorithm extension or
extra core algorithm count. See the CSR neighbor graph transformer contract
in [API.md](API.md#csr-neighbor-graph-transformers) for the supported behavior.


## Core label-diffusion storage and status adaptation

LabelPropagation and LabelSpreading own their fitted dense/CSR features and
return owned probability arrays. Their `converged_` boolean reports whether
the reference's iteration stopping test succeeded; Python warnings are not
returned as objects. Disconnected queries retain reference NaN probabilities
and argmax behavior using quiet IEEE arithmetic. These are storage/status
adapters of the same sklearn algorithms, with no added algorithm or integration
and no additional public type count. KNN affinity remains CSR; RBF affinity is
dense. See the label-diffusion contract in API.md.


## Core logistic compatibility route

LogisticRegression's 'native-newton' label identifies the native Newton
implementation that existed before the L-BFGS translation. It is retained
for existing numerical behavior and is not a sklearn solver name or a claim
of equivalence to sklearn's newton-cg/newton-cholesky paths. The new 'lbfgs'
route follows the baseline algorithm and mass-normalized regularization.
Naming the pre-existing compatibility implementation adds no estimator or
new optimizer implementation to the extension inventory. Its differences,
including the retained native default, are explicit in API.md and COVERAGE.md.

### t-SNE interface adaptations (2026-12-12)

The existing native `tsne%p` field configures Minkowski directly; sklearn
TSNE uses metric_params instead. It is preserved by cloning but is not a
typed sklearn search parameter. Constructor array init uses the owned
`init_embedding` field, and fit-time init can override it; sklearn has only
a constructor init parameter. Native distance workspaces remain quadratic.

### Trustworthiness native parameter and callback rows (2026-12-12)

The retained `trustworthiness(...,p=...)` argument configures Minkowski
directly; sklearn 1.6.1 trustworthiness has no p argument. Typed metric
callbacks receive real64 row vectors, including when original input is CSR;
Python callbacks receive sparse row objects for sparse inputs. These are
interface adaptations of the existing core metric, not additional algorithms.

### Random-projection mixed storage interface (2026-12-12)

`transform_mixed`/`fit_transform_mixed` expose sklearn-style runtime dense/CSR
output through owned native storage. Existing real64-result calls and explicit
CSR-output helpers retain their fixed result types. `dense_output` affects the
mixed/composition path. The existing `store_sparse_components` constructor
adapter remains explicit, is cloned, and is excluded from sklearn search
parameter names. These are storage/interface adaptations of the two existing
core projection algorithms.


## Core TruncatedSVD backend adaptation

The native TruncatedSVD algorithm='full' tag selects the pre-existing exact
dense SVD backend and remains the native default. sklearn 1.6.1 TruncatedSVD
accepts only randomized or arpack. The full tag and its zero-ratio convention
for zero total feature variance are native backend adaptations; they are not
claimed as scikit-learn constructor/output parity. Randomized and ARPACK
ratios follow raw Source sparse-moment and nonfinite zero-denominator behavior.
No new estimator family, optimizer or external integration is added.


## Core spectral biclustering backend adaptation

SpectralCoclustering/SpectralBiclustering retain the pre-existing exact dense
SVD implementation under native svd_method='full', which remains the native
default. This compatibility tag is not a sklearn 1.6.1 constructor value;
Source accepts randomized/arpack and defaults to randomized. The randomized
path has a direct Source counterpart. This is an identified numerical backend
adaptation of existing core estimators, not an additional algorithm family.

ARPACK also has a direct Source counterpart. The optional fit-time
legacy_random_state stream represents SciPy global RNG consumption independently
of the constructor seed. Omitting it uses a native seed-zero continuing
process-local stream; Python instead uses its global RNG, normally initialized
from entropy. This deterministic default and right-vector sign convention are
identified numerical adapters, not additional algorithm families. Use separate
explicit streams for concurrent callers.


The spectral CSR/CSC interfaces are typed adapters for existing core sklearn
algorithms. Native fits copy sparse input and leave caller buffers unchanged;
Source may canonicalize caller-owned CSR during minimum reductions. Native
storage diagnostics and CSR query return types identify this ownership/API
adaptation. The full compatibility tag temporarily densifies sparse data;
randomized and ARPACK use sparse products. No new estimator family is added.


Spectral initial_centers is a typed counterpart of sklearn array-valued init,
not an additional algorithm. With asymmetric numerical centers, the existing
native ARPACK canonical right-vector signs can change local minima and
piecewise errors relative to SciPy's arbitrary signs. This observable backend
adaptation is now documented and validated separately through native-basis
Source replay; direct Source differences remain explicit. Randomized retains
the directly compared Source sign convention. The native full compatibility
tag retains its previously identified status.


FactorAnalysis lapack fitting now uses economy DGESDD from the existing
internal dependency. The previous native Jacobi approximation is removed from
that fit path; rotation now also uses the LAPACK polar SVD. The native lapack
default still differs from sklearn's randomized default. No extra algorithm
family is introduced. Direct ill-conditioned history/stopping differences are
identified in API/COVERAGE/VALIDATION and the raw comparison reports.


The FactorAnalysis polar update now uses LAPACK left/right factors following
Source. Its diagnostic rotation matrix may differ in an unused null space at
rank loss; certificates identify only matrix differences whose action on the
loadings and primary results match. The internal factor_ortho_rotation helper
and iteration diagnostics are typed native adapters, not additional estimator
families or facade algorithms. No new algorithm extension is counted.
