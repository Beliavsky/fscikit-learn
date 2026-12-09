# fscikit-learn

A native Fortran fpm package translating a practical array subset of
scikit-learn: estimators, transformers, splitters, metrics,
kernels, structured, text and image features, synthetic generators, bundled datasets,
and folder dataset loading. This is not a complete
or drop-in translation. Read the current [inventory, coverage and limits](docs/COVERAGE.md) before use.
OpenAI Codex generated the code.

Scikit-learn algorithms are the core scope. Selective public extensions use
separate `fsklearn_extra_*` modules and are listed in the
[extension inventory](docs/EXTENSIONS.md); none are currently implemented.
See the [scope policy](docs/SCOPE.md) for admission and attribution rules.

Full/tied mixture sampling uses an internal divide-and-conquer SVD. See the
[sampling convention](docs/API.md#mixture-covariance-sampling-factor-convention-2026-12-09)
for seeded behavior and remaining numerical differences.

Agglomerative cluster labels and FeatureAgglomeration pooled columns follow
scikit-learn's full-tree heap or partial-tree root order. See the
[ordering contract](docs/API.md#agglomerative-raw-label-and-pooled-column-order-2026-12-09)
when mapping pooled columns back to original features.

Kernel SVMs support typed dense and CSR callable kernels, including classifier
probability predictions. See the [callback interfaces](docs/API.md#callable-kernels-for-svc-and-nusvc)
and the `callable_svm` and `callable_classifiers` examples.

SVC class-weight settings persist through cloning and parameter search.
NuSVC retains the baseline's ignored-weight metadata behavior; see the
[persistent weight API](docs/API.md#persistent-svc-and-nusvc-class-weights).

Count, TF-IDF and hashing vectorizers accept typed preprocessing, tokenizer,
analyzer and accent callbacks; see the [text callback API](docs/API.md#text-preprocessor-tokenizer-analyzer-and-accent-callbacks)
and the `text_callbacks` example.

Gaussian-process regression and classification accept typed custom optimizers.
See the [optimizer API](docs/API.md#callable-gaussian-process-optimizers) and
the `gp_callable_optimizer` example.

LabelPropagation and LabelSpreading accept typed matrix callbacks with dense
or CSR affinities. See the [affinity API](docs/API.md#callable-labelpropagation-and-labelspreading-affinities)
and the `callable_diffusion` example.

IsolationForest supports CSR scoring, decisions and prediction. See the
[CSR query API](docs/API.md#isolationforest-csr-queries) and the `isolation_csr` example.

FunctionTransformer supports CSR callbacks, sparse validation and inverse
checks. See the [CSR callback API](docs/API.md#functiontransformer-csr-callbacks)
and the `function_csr` example.
Dense/CSR conversion callbacks use explicit result-storage methods; see the
[mixed-storage API](docs/API.md#functiontransformer-mixed-densecsr-storage)
and the `function_mixed` example.
FeatureUnion supports dense/CSR branches and nested unions through owned mixed
results; see the [composition API](docs/API.md#featureunion-densecsr-composition)
and the `union_mixed` example.
ColumnTransformer supports dense/CSR selection and fitted density thresholds;
see the [column storage API](docs/API.md#columntransformer-densecsr-composition)
and the `column_mixed` example.

Pipeline carries dense/CSR features between steps, including nested pipelines,
unions and column transformers. Supported estimator tails accept CSR features
through their native interfaces. See the
[mixed Pipeline API](docs/API.md#pipeline-densecsr-composition) and
[example/pipeline_mixed.f90](example/pipeline_mixed.f90).

TransformedTargetRegressor accepts CSR features with supported native regressors,
including joint targets, mixed-storage Pipeline tails and directly nested target
wrappers. Finite signed weights are delegated to the underlying regressor. See the
[CSR target-wrapper API](docs/API.md#transformedtargetregressor-csr-features) and
[example/target_csr.f90](example/target_csr.f90).

Pipeline and TransformedTargetRegressor preserve native OLS/Ridge solver,
positivity and iteration controls, including joint Ridge penalties.
Ridge signed-weight behavior also follows the selected solver, including sparse
automatic selection, sparse-CG and positive L-BFGS. See
[the composition control API](docs/API.md#linear-constructor-controls-in-composition)
and [example/composition_linear_controls.f90](example/composition_linear_controls.f90).

IncrementalPCA exposes generative covariance and precision matrices after
dense, CSR or streamed fitting; see the
[probabilistic model API](docs/API.md#incrementalpca-generative-covariance-and-precision).

PCA, IncrementalPCA and TruncatedSVD provide output feature names based on
their fitted components; see the [naming API](docs/API.md#pca-family-output-feature-names).

FactorAnalysis supports generative precision, posterior transforms and
likelihoods with sklearn's constructor-dependent branches; see the
[generative-model API](docs/API.md#factoranalysis-generative-model-branches).

PLSRegression, PLSCanonical, CCA and PLSSVD accept vector or matrix responses.
The predictive families provide `predict_vector` for one output and weighted
R2 scores; see [the cross-decomposition API](docs/API.md#cross-decomposition-vector-responses-and-weighted-scores).


Joint ElasticNet/Lasso matrix fits work through dense/CSR Pipeline tails and
target wrappers, with dense matrix CV and parameter search. See the
[joint coordinate API](docs/API.md#joint-elasticnet-and-lasso-composition) and
[example/joint_coordinate_composition.f90](example/joint_coordinate_composition.f90).


SVR, NuSVR and LinearSVR support weighted dense/CSR pipelines and target
wrappers, with one-column matrix adapters and precomputed-kernel model
selection. See the [SVR composition API](docs/API.md#svr-composition-and-precomputed-kernels)
and [example/svr_composition.f90](example/svr_composition.f90).

Independent multioutput regressors and regressor chains accept weighted
coordinate-descent and SVM bases with dense/CSR storage. See the
[multioutput base API](docs/API.md#coordinate-and-svm-multioutput-bases) and
[example/multioutput_bases.f90](example/multioutput_bases.f90).

Random-forest and ExtraTrees models support integer or fractional bootstrap
draw counts via `set_max_samples`; see the [API recipe](docs/API.md#package-use).
Trees and forests also support integer, fractional, `sqrt`, `log2`, and all-feature
budgets through `set_max_features`, including typed parameter searches.
Classic regression boosting supports weighted squared, absolute, quantile and
Huber losses, staged outputs, and composition through the shared estimator registry.
Classic regression/classification boosting also accepts CSR/CSC fitting and CSR
queries, including sparse composition; see the [sparse boosting API](docs/API.md#classic-gradient-boosting-sparse-features).
AdaBoost classification and R2 regression support CSR/CSC fitting, CSR staged
queries and scalar sparse pipelines/target wrappers; see the [AdaBoost storage API](docs/API.md#adaboost-sparse-features).
R2 also retains Source IEEE weight/importance states and NumPy-compatible
weighted medians; see the [R2 numerical contract](docs/API.md#adaboostr2-ieee-states-and-prediction-ordering).
Bagging classifiers and regressors accept CSR/CSC fitting and CSR prediction,
including sparse feature/sample draws, warm growth and OOB aggregation; see
[the sparse Bagging API](docs/API.md#bagging-sparse-features).
Bagging classifiers also provide dense/CSR decision scores and stable class log
probabilities; see [the response API](docs/API.md#bagging-classifier-decision-scores-and-log-probabilities).
Configured Bagging estimators work in dense/CSR pipelines, target wrappers and
typed parameter searches; see [the composition API](docs/API.md#bagging-constructor-configuration-and-composition).
Configured Bagging also serves as a dense/CSR base for independent multioutput
estimators and regressor/classifier chains; see [the wrapper API](docs/API.md#bagging-as-a-multioutput-or-chain-base).
TransformedTargetRegressor also accepts a Pipeline as its internal regressor,
including joint targets and nested dense/CSR pipelines. BaggingRegressor now
accepts joint regression targets; use `predict_matrix` for matrix predictions.
Matrix-target cross-validation supports documented native estimator families, with multiple scores,
out-of-fold predictions and probability lists; see [API details](docs/API.md).

## Build and test

Use a modern Fortran compiler and a C99 compiler (for example, GFortran and GCC).
The small filesystem bridge for `load_files` uses C; dataset processing and text
decoding are native Fortran. No Python runtime is required.

With fpm 0.14 or newer, `fpm test -j 4` permits four concurrent build jobs.
See the [fpm 0.14 release notes](https://github.com/fortran-lang/fpm/releases/tag/v0.14.0).

```
fpm build
fpm test
fpm run --example histogram_boosting
fpm run --example weighted_dbscan
fpm run --example joint_tree_regression
fpm run --example joint_tree_classification
fpm run --example joint_forest_regression
fpm run --example joint_forest_classification
fpm run --example warm_start_forests
fpm run --example coordinate_descent_nmf
fpm run --example omp_paths
fpm run --example coordinate_paths
fpm run --example sparse_coordinate_paths
fpm run --example ridge_solvers
fpm run --example ridge_estimator_solvers
fpm run --example ols_sparse_targets
fpm run --example mixture_initialization
fpm run --example qda_svd
fpm run --example smacof_embedding
fpm run --example graphical_function
fpm run --example fastica_sources
fpm run --example ridge_stochastic
fpm run --example optics_graph
fpm run --example blocked_shrinkage
fpm run --example ward_trees
fpm run --example structured_ward
fpm run --example connected_linkage
fpm run --example single_linkage_trees
fpm run --example beta_divergence_nmf
fpm run --example positive_linear_models
fpm run --example image_patches
fpm run --example neighborhood_components
fpm run --example gaussian_process_classification
fpm run --example gaussian_process_regression
fpm run --example gaussian_process_kernels
fpm run --example classification_sample_generators
fpm run --example synthetic_sample_generators
fpm run --example bicluster_consensus
fpm run --example balanced_class_weights
fpm run --example weighted_kmeans_seeds
fpm run --example probability_loss_scores
fpm run --example bootstrap_samples
fpm run --example model_learning_curves
fpm run --example out_of_fold_predictions
fpm run --example parameter_search
fpm run --example model_based_selection
fpm run --example sequential_pipeline
fpm run --example feature_composition
fpm run --example transformed_targets
fpm run --example structured_features
fpm run --example chained_imputation
fpm run --example neighbor_graphs
fpm run --example random_feature_maps
fpm run --example threshold_tuning
fpm run --example logistic_cv
fpm run --example logistic_newton_cholesky
fpm run --example logistic_liblinear
fpm run --example graphical_cv
fpm run --example ordinal_encoding
fpm run --example target_encoding
fpm run --example stacking_ensembles
fpm run --example bagging_ensembles
fpm run --example sparse_tree_paths
fpm run --example cost_complexity_trees
fpm run --example balanced_classification_forests
fpm run --example median_regression_trees
fpm run --example count_regression_forests
fpm run --example count_regression_trees
fpm run --example weighted_extra_trees
fpm run --example classification
fpm run --example polynomial_kernel_features
fpm run --example label_encoding
fpm run --example nonlinear_feature_scoring
fpm run --example clustering_agreement
fpm run --example resampling
fpm run --example nonlinear_embedding
fpm run --example lle_variants
fpm run --example partial_dependence
fpm run --example permutation_importance
fpm run --example voting_ensembles
fpm run --example multiclass_reductions
fpm run --example classifier_chains
fpm run --example regressor_chains
fpm run --example multioutput
fpm run --example weighted_streaming_classifiers
fpm run --example calibrated_probabilities
fpm run --example self_training
fpm run --example ranking_curves
python validation/compare_graphical_cv.py
python validation/compare_ordinal_encoding.py
python validation/compare_target_encoding.py
python validation/compare_stacking.py
python validation/compare_bagging.py
python validation/compare_weighted_trees.py
python validation/compare_cluster_information.py
python validation/compare_resampling.py
python validation/compare_tsne.py
python validation/compare_lle_variants.py
python validation/compare_partial_dependence.py
python validation/compare_inspection.py
python validation/compare_voting.py
python validation/compare_multiclass.py
python validation/compare_classifier_chains.py
python validation/compare_chains.py
python validation/compare_multioutput.py
python validation/compare_weighted_classifiers.py
python validation/compare_calibrated.py
python validation/compare_self_training.py
python validation/compare_ranking.py
python validation/compare_mutual_info.py
python validation/compare_label_binarization.py
python validation/compare_polynomial_count_sketch.py
python validation/compare_univariate_selection.py
python validation/compare_omp_cv.py
python validation/compare_multitask_cv.py
python validation/compare_minibatch_nmf.py
python validation/compare_minibatch_dictionary.py
python validation/compare_lda.py
python validation/compare_rbm.py
python validation/compare_hdbscan.py
python validation/compare_bayesian_mixture.py
python validation/compare_bicluster.py
python validation/compare_minibatch_kmeans.py
python validation/compare_bisecting_kmeans.py
python validation/compare_robust_covariance.py
python validation/compare_isolation_forest.py
python validation/compare_sgd_one_class.py
python validation/compare_nusvc.py
python validation/compare_quantile_regression.py
python validation/compare_adaboost_regression.py
python validation/compare_dictionary_learning.py
python validation/compare_lars_selection.py
python validation/compare_least_angle.py
python validation/compare_lars_gram.py --executable build/<profile>/app/reference_lars_gram_driver.exe --profile checked
python validation/check_lars_gram_invalid_inputs.py --executable build/<profile>/app/reference_lars_gram_driver.exe --profile checked
python validation/compare_recursive_selection.py
python validation/compare_sequential_selection.py
python validation/compare_group_splitters.py
python validation/compare_sklearn.py
python validation/compare_graph_algorithms.py
python validation/compare_isomap_graphs.py --executable build/<profile>/app/reference_isomap_graphs_driver.exe --profile checked --report validation/results/isomap_graphs_checked.json
python validation/compare_regression_projection.py
python validation/compare_robust_glm.py
python validation/compare_modes_density.py
python validation/compare_density_extended.py --executable build/<profile>/app/reference_density_extended_driver.exe --profile checked --report validation/results/density_extended_checked.json
python validation/compare_ica.py
python validation/compare_isotonic_kernel.py
python validation/compare_cross_decomposition.py
python validation/compare_manifold.py
python validation/compare_kernel_svm.py
python validation/compare_power_transform.py
python validation/compare_discretization.py
python validation/compare_graphical_lasso.py
python validation/compare_theil_sen.py
python validation/compare_passive_aggressive.py
python validation/compare_optics.py
python validation/compare_birch.py
python validation/compare_quantile_transform.py
python validation/compare_chi2_samplers.py
python validation/compare_gradient_boosting.py
python validation/compare_ridge_classification.py
python validation/compare_multitask.py
python validation/compare_categorical_nb.py
python validation/compare_knn_impute.py
python validation/compare_gp_classification.py
python validation/compare_spline.py
python validation/compare_linear_svm.py
python validation/compare_incremental_pca.py
python validation/compare_feature_agglomeration.py
python validation/compare_coordinate_cv.py
python validation/compare_adaboost.py
python validation/compare_adaboost_cart.py --executable build/<profile>/app/reference_adaboost_cart_driver.exe --profile checked --report validation/results/adaboost_cart_checked.json
python validation/compare_sgd.py
python validation/compare_sgd_classifier.py
python validation/check_invalid_inputs.py
```

Arrays use `real(real64)` and shape `(n_samples, n_features)`, matching the
mathematical layout used by scikit-learn. Classification targets are integers.
Fitted estimators use type-bound `fit`, `predict`, and/or `transform` methods.
Invalid inputs fail with a diagnostic using `error stop`.

Import a specific module such as `sklearn_linear_model`, or use the convenience
facade `use sklearn`. See [API conventions and examples](docs/API.md).

```fortran
use sklearn
implicit none
type(standard_scaler) :: scaler
type(logistic_regression) :: model
! x is real(dp), shape (n_samples,n_features); y is integer.
call scaler%fit(x)
call model%fit(scaler%transform(x),y)
prediction = model%predict(scaler%transform(x_new))
```

Fit preprocessing only on training data and use its stored transform for the
test data. The example above illustrates API calls; see `example/classification.f90`
for a complete compilable program.

Reference: locally installed scikit-learn 1.6.1 (BSD-3-Clause). The Fortran
implementations are adapted to native arrays and do not invoke Python at runtime.
Python is used only for optional reference validation. See `docs/COVERAGE.md`.

SciFort at `../scifort` is available as a future numerical backend. NCA uses
a vendored, statically linked L-BFGS-B kernel under BSD-3-Clause; its pinned
source and license are in `vendor/lbfgsb`. No network fetch is needed to build.

Original project contributions use the [MIT License](LICENSE).
Scikit-learn-, LIBSVM- and L-BFGS-B-derived portions retain their BSD-3-Clause notices.
The private index-ordering backend retains Intel BSD terms and Microsoft STL
Apache-2.0 with LLVM-exception terms; see
[third-party notices](THIRD_PARTY_NOTICES.md). Recommended external Fortran code
and its attribution requirements are reviewed in [UPSTREAM_REUSE.md](docs/UPSTREAM_REUSE.md).

The internal sparse-multilabel ordering shim retains the
[Python Software Foundation license](LICENSES/Python-3.13.3-LICENSE).
It is native Fortran and adds no Python runtime dependency.

The scalar masked-dot reduction retains [OpenBLAS BSD terms](LICENSES/OpenBLAS-LICENSE)
and adds no BLAS runtime dependency.

Learning/validation curves and permutation significance tests are available through
`sklearn_validation` and the facade; see [API details](docs/API.md) and
[the example](example/model_learning_curves.f90).

Gaussian process classification supports independent one-vs-one pair fits and
confidence-based voting; see [the example](example/gaussian_process_ovo.f90).

Gaussian process regression supports seeded prior/posterior sampling, including
independent multiple targets; see [the example](example/gaussian_process_sampling.f90).

Factor analysis supports randomized SVD and varimax/quartimax rotation; see
[the example](example/factor_analysis_rotation.f90).

PCA supports variance-fraction and Minka dimension selection, covariance,
precision and Gaussian likelihoods; see [the example](example/probabilistic_pca.f90).

PCA offers full, randomized, covariance and automatic solver selection; see
[the example](example/pca_solver_selection.f90).

NearestNeighbors and fixed-count KNeighborsClassifier/KNeighborsRegressor accept
CSR fitting and mixed dense/CSR queries. KNN supports joint targets, distance
weights and classification probabilities; see [the CSR KNN example](example/sparse_knn.f90)
and [the input contract](docs/API.md#csr-fixed-count-supervised-neighbors).
Run it with `fpm run --example sparse_knn`.

RadiusNeighborsRegressor and RadiusNeighborsClassifier also accept CSR fitting
and mixed storage queries. Empty regression neighborhoods return NaN; classifier
outlier settings control empty-neighborhood labels. See
[the CSR radius example](example/sparse_radius_neighbors.f90) and
[the API contract](docs/API.md#csr-radius-neighbor-estimators).
Run it with `fpm run --example sparse_radius_neighbors`.

KNeighborsTransformer and RadiusNeighborsTransformer accept CSR feature fitting
and mixed dense/CSR queries, returning owned CSR graphs. Distance-mode KNN
returns `n_neighbors + 1` entries per query, following sklearn. See
[the sparse graph-transformer example](example/sparse_neighbor_transformers.f90)
and [the query contract](docs/API.md#csr-neighbor-graph-transformers).
Run it with `fpm run --example sparse_neighbor_transformers`.

The standalone `validation/check_sparse_knn_boundaries.py` checker accepts
`--executable PATH_TO_REFERENCE_SPARSE_KNN_DRIVER --results-dir OUTPUT_DIR`
and optional repeatable `--seed` arguments to compare neighbor-count boundaries
with the installed scikit-learn reference.


Randomized TruncatedSVD accepts dense and CSR input without densifying the sparse
matrix; see [the latent semantic example](example/sparse_latent_semantics.f90).
TruncatedSVD also supports dense/CSR ARPACK fitting with tolerance controls; see
[the ARPACK example](example/truncated_arpack.f90) and
[its numerical contract](docs/API.md#dense-and-csr-truncatedsvd-arpack).

KernelPCA supports dense, randomized and ARPACK eigensolvers plus explicit auto
selection; see [the ARPACK example](example/kernel_arpack.f90).
It can learn an approximate inverse using kernel ridge regression; see
[the reconstruction example](example/kernel_preimage.f90).

LinearDiscriminantAnalysis offers SVD classification and discriminant projection
for wide or rank-deficient data; see [the example](example/discriminant_projection.f90).

LDA also supports the generalized eigen solver with scalar shrinkage; see
[the regularized projection example](example/shrunk_discriminant_projection.f90).

LDA supports automatic standardized Ledoit-Wolf shrinkage; see
[the example](example/automatic_discriminant_shrinkage.f90).

LDA and QDA accept custom class priors, including zero-weight classes; see
[the example](example/prior_weighted_discriminants.f90).

Multinomial, Bernoulli and Complement Naive Bayes support weighted streaming; see
[the example](example/streaming_document_nb.f90).

CategoricalNB supports zero smoothing and `force_alpha`; see
[the example](example/unsmoothed_categories.f90).

NearestCentroid supports empirical/custom priors and Euclidean probabilities; see
[the example](example/prior_weighted_centroids.f90).

Discrete Naive Bayes supports zero smoothing and `force_alpha`; Multinomial and
Complement NB also support feature-wise smoothing. See
[the example](example/feature_smoothed_nb.f90).

Multinomial, Bernoulli and Complement Naive Bayes accept CSR input, including
weighted streaming and mixed dense/CSR updates. See
[the sparse document example](example/sparse_document_nb.f90).

NMF supports dense coordinate descent with L1/L2 regularization, seeded shuffling
and random/custom/NNDSVD initialization. Select `solver='cd'`; see
[the example](example/coordinate_descent_nmf.f90) and
[the API contract](docs/API.md#coordinate-descent-nmf).

NMF's multiplicative-update solver also supports KL, Itakura-Saito and general
beta divergences with regularization and shared initialization controls. See
[the KL example](example/beta_divergence_nmf.f90) and
[the MU contract](docs/API.md#beta-divergence-nmf-multiplicative-updates).

LinearRegression, Ridge, ElasticNet/Lasso and their native coordinate-CV wrappers
support nonnegative coefficients with `positive=.true.`. Supported composition
and weighted OLS/Ridge adapters preserve the option. See
[the example](example/positive_linear_models.f90) and
[the contract and numerical differences](docs/API.md#positive-linear-model-coefficients).

The free `non_negative_factorization` API fits both factors or solves for W
with H fixed, returning both factors and the iteration count. See
[the fixed-component example](example/fixed_component_factorization.f90) and
[the function contract](docs/API.md#free-nonnegative-matrix-factorization).

`HashingVectorizer` supplies stateless word/character n-gram features as CSR,
with stop words, signed collisions, binary mode and L1/L2 normalization. Text
analysis currently accepts ASCII; see [the API contract](docs/API.md#hashingvectorizer-text-features)
and [the CSR classification example](example/hashed_text_documents.f90).

`Normalizer` and `Binarizer` provide dense/CSR estimator APIs and integrate with
dense pipelines and feature compositions. Their free functions also support
CSR input, and normalization supports both axes and returned norms. See
[the contract](docs/API.md#normalizer-binarizer-and-sparse-preprocessing-functions)
and [the weighted classification example](example/stateless_feature_preprocessing.f90).

`PolynomialFeatures` now provides an estimator API with degree ranges, lazy
powers/names, CSR expansion and dense pipeline support. The existing
`polynomial_features(x, ...)` call remains available and its degree-12 cap is
removed. See [the contract and source corrections](docs/API.md#polynomialfeatures-estimator-and-retained-array-api)
and [the quadratic pipeline example](example/polynomial_feature_pipeline.f90).

Image/grid graph builders now provide sparse axis connectivity and pixel/voxel
contrast weights, including masks and explicit zero edges. See
[the graph API](docs/API.md#image-and-grid-graph-builders) and
[the example](example/image_graphs.f90).

`tsne` now defaults to Barnes-Hut, with one through three embedding dimensions,
an adjustable tree angle and CSR precomputed distances. The dense exact solver
remains available with `method='exact'`. See [the example](example/barnes_hut_tsne.f90)
and [the API contract](docs/API.md#exact-and-barnes-hut-t-sne-and-trustworthiness).

SGD regression and classification now support L1/elastic-net penalties,
optimal/adaptive learning rates, source-compatible lazy averaging and seeded
shuffling. See [the example](example/regularized_sgd.f90) and
[the SGD controls](docs/API.md#streaming-sgd-classification).

SGD also supports warm fits, explicit coefficient/intercept initialization,
all nine classifier losses and log probabilities. See
[the warm-start example](example/warm_started_sgd.f90).


SGD regression and classification also accept CSR training, streaming batches
and queries, including unsorted/duplicate storage and source sparse intercept
updates. See [the sparse text SGD example](example/sparse_sgd_text.f90) and
[the CSR contract](docs/API.md#csr-sgd-input-and-queries).

MLP classification and regression use seeded minibatch Adam or SGD, with
momentum/Nesterov updates and constant, inverse-scaling or adaptive SGD rates.
See [the XOR example](example/stochastic_mlp.f90) and
[the MLP controls](docs/API.md#stochastic-multilayer-perceptrons).


MLPs also support full-data `solver='lbfgs'`, with iteration/evaluation limits
and optimizer diagnostics. See [the L-BFGS XOR example](example/lbfgs_mlp.f90)
and [the solver contract](docs/API.md#l-bfgs-multilayer-perceptrons), including
long-fit numerical differences from SciPy.


MLP `warm_start` reuses fitted parameters and accumulates training history across
fits, with fresh stochastic optimizer state per call. See
[the warm-start MLP example](example/warm_started_mlp.f90) and
[the warm-start contract](docs/API.md#warm-start-multilayer-perceptrons).


MLPs now support joint multioutput regression and multilabel indicator targets.
Use the matrix prediction methods and target-rank score overloads shown in
[the example](example/mlp_matrix_targets.f90) and
[the API recipe](docs/API.md#mlp-matrix-targets).


MLP `partial_fit` now retains Adam moments or SGD velocities across one-epoch
calls, with declared-class streaming and matrix targets. See
[the streaming example](example/incremental_mlp.f90) and
[the incremental contract](docs/API.md#incremental-multilayer-perceptrons).

MLP `early_stopping=.true.` holds out a seeded validation partition, records
validation scores and restores the best checkpoint. Binary targets use a
stratified holdout. See [the example](example/early_stopping_mlp.f90) and
[the early-stopping contract](docs/API.md#mlp-validation-set-early-stopping).

MLP fits, partial fits, predictions and scores also accept the native
`csr_matrix`, including warm transitions between dense and CSR input. The
first layer uses sparse products; parameters and later activations remain
dense. See [the CSR example](example/sparse_mlp.f90) and
[the input contract](docs/API.md#csr-multilayer-perceptrons).

MLP classifiers also support a single observed or declared class, with dense
or CSR input, including warm/incremental fits and validation stopping. See
[the example](example/single_class_mlp.f90) and
[the single-class contract](docs/API.md#single-class-mlp-classifiers).

`frozen_estimator` reuses a fitted estimator through a live reference. Its fit
checks fitted state and leaves the underlying model untouched, including inside
pipelines. See [the example](example/frozen_pipeline.f90) and
[the lifetime and API contract](docs/API.md#frozen-estimators). This adapter uses
Fortran 2018 assumed-rank arguments.


MeanShift supports frequency-filtered grid seeding and reproducible bandwidth
subsampling. See [the example](example/mean_shift_bins.f90) and
[the API contract](docs/API.md#mode-seeking-spectral-methods-and-kernel-density).


`make_low_rank_matrix` generates prescribed singular-value profiles.
`make_regression` now supports NumPy-compatible seeded draws, joint targets,
low-rank features and sample/feature shuffling. See
[the example](example/low_rank_regression.f90) and
[the API contract](docs/API.md#low-rank-matrices-and-regression-generators).


Blob, moon and circle generators support NumPy-compatible seeded output and
unequal class counts, including empty classes and singleton curves. Blobs also
accept per-cluster scales and return center locations. See
[the example](example/geometric_samples.f90) and
[the API contract](docs/API.md#seeded-blobs-moons-and-circles).


`make_multilabel_classification` generates seeded document counts and binary or
label-set targets, with dense/CSR output and optional generating distributions.
See [the training example](example/multilabel_samples.f90) and
[the API contract](docs/API.md#multilabel-classification-samples).

`make_biclusters` and `make_checkerboard` produce seeded block matrices with
logical membership masks. See [the example](example/bicluster_samples.f90)
and [the API contract](docs/API.md#bicluster-sample-generators).

`make_sparse_coded_signal` generates normalized dictionaries, sparse codes and
their signals. `make_sparse_spd_matrix` provides seeded dense/CSR matrices with
sparse factors. See [the example](example/structured_samples.f90) and
[the API contract](docs/API.md#dictionary-signal-and-sparse-spd-generators).

Multilabel ranking metrics now include coverage error, label-ranking average
precision and label-ranking loss, with tied scores and sample weights. See
[the MLP scoring example](example/multilabel_rank_scores.f90) and
[the API contract](docs/API.md#multilabel-ranking-measures).

Regression scoring now includes weighted pinball loss, Tweedie deviance and D?
scores, D? absolute-error score, and multioutput RMSLE. See
[the quantile-model example](example/regression_loss_scores.f90) and
[the API contract](docs/API.md#quantile-deviance-and-logarithmic-regression-measures).

Classification and relevance ranking include hinge loss, top-k accuracy, DCG
and NDCG, with weights, class-order rules and tie-averaged cutoffs. See
[the example](example/classification_rank_scores.f90) and
[the API contract](docs/API.md#classification-margins-and-discounted-ranking).

The public `pairwise_distances` dispatcher supports optional self inputs,
dense/CSR combinations, row procedures, precomputed matrices and the supported
SciPy metrics. Sparse precomputed results use `pairwise_distances_csr` to retain
CSR storage. See [the distance API](docs/API.md#additional-pairwise-distances-and-kernels)
for metric parameters and Fortran binding limits.

Pairwise measures include NaN-aware Euclidean and haversine distances, cosine
and paired distances, and Laplacian/chi-squared kernels, with supported dense/CSR
forms. See [the example](example/distance_kernel_measures.f90) and
[the API contract](docs/API.md#additional-pairwise-distances-and-kernels).

Classification summaries support weighted/multilabel precision, recall, F1,
F-beta and Jaccard scores, raw support summaries and multilabel confusion
tensors, including CSR targets. See
[the example](example/classification_summary_scores.f90) and
[the API contract](docs/API.md#weighted-classification-and-multilabel-summaries).

Bicluster sets can be compared with `consensus_score`, using Jaccard overlap
or a callback and optimal rectangular matching. See
[the example](example/bicluster_consensus.f90) and
[the API contract](docs/API.md#bicluster-consensus).

`compute_class_weight` and `compute_sample_weight` provide balanced and mapped
class weights, with subsample and multioutput support and sparse targets.
See [the weighted-fit example](example/balanced_class_weights.f90) and
[the API contract](docs/API.md#class-and-sample-weight-utilities).

Public `kmeans_plusplus` supports weighted dense/CSR initialization, supplied
squared norms and local trial controls. See
[the initialization example](example/weighted_kmeans_seeds.f90) and
[the API contract](docs/API.md#public-k-means-initialization).

Probability scoring includes weighted/summed `log_loss` and
`d2_log_loss_score`, with binary probability vectors and dense indicator
targets. See [the example](example/probability_loss_scores.f90) and
[the API contract](docs/API.md#probability-log-loss-and-d2-scoring).

`resample` and `shuffle` support bootstrap/subsample indices and dense or CSR
row copies, including stratified resampling. See
[the example](example/bootstrap_samples.f90) and
[the API contract](docs/API.md#array-bootstrap-and-shuffle).

CART, ExtraTree, random-forest and ExtraTrees models support best-first growth
with `max_leaf_nodes`, alongside pruning and sparse decision paths. See
[the example](example/best_first_trees.f90) and
[the API contract](docs/API.md#best-first-trees-and-leaf-budgets).

Gaussian and sparse random projections reproduce scikit-learn's seeded
component matrices using NumPy-compatible draws. See
[the example](example/seeded_projections.f90) and
[the API contract](docs/API.md#numpy-compatible-seeded-random-projections).

Random projections also accept CSR inputs. SparseRandomProjection offers
explicit CSR-returning fit/transform methods that avoid dense projected data.
See [the example](example/csr_projections.f90) and
[the API contract](docs/API.md#csr-inputs-and-sparse-projection-outputs).

RBFSampler reproduces scikit-learn's seeded Fourier weights and offsets and
accepts CSR inputs, including scaled gamma. See
[the example](example/seeded_rbf_features.f90) and
[the API contract](docs/API.md#source-seeded-dense-and-csr-rbf-features).

SkewedChi2Sampler also reproduces scikit-learn's seeded weights and phases,
including shifted-domain and IEEE behavior. See
[the example](example/seeded_skewed_features.f90) and
[the API contract](docs/API.md#source-seeded-skewed-chi-square-features).

Nystroem now uses source-seeded landmark rows and full SVD normalization, with
all built-in kernels, typed callbacks and source precomputed-kernel behavior.
See [the example](example/nystroem_kernels.f90) and
[the API contract](docs/API.md#source-seeded-nystroem-kernels-and-full-svd).

AdditiveChi2Sampler accepts CSR input and returns CSR feature maps while
preserving source storage order, duplicates, explicit zeros and IEEE outcomes.
See [the example](example/additive_csr_features.f90) and
[the API contract](docs/API.md#additive-chi-square-csr-feature-maps).

Nystroem also accepts CSR fits and mixed dense/CSR queries, retaining sparse
landmarks while emitting dense features. See the [CSR API](docs/API.md#nystroem-csr-inputs)
and [coverage details](docs/COVERAGE.md#nystroem-csr-landmarks-and-mixed-queries).

PolynomialCountSketch accepts CSR fitting and mixed dense/CSR queries, with
seeded hashes, sparse duplicate arithmetic and dense TensorSketch output.
See the [CSR example](example/polynomial_csr_features.f90) and
[API contract](docs/API.md#polynomialcountsketch-csr-inputs).

MaxAbsScaler supports dense/CSR streaming batches, NaNs, fitted metadata and
sparse-preserving maps. The maxabs_scale function covers both axes and vectors.
See the [streaming example](example/maxabs_streaming.f90) and
[API contract](docs/API.md#maxabsscaler-streaming-and-sparse-inputs).

MinMaxScaler supports streaming dense batches, NaNs, fitted range metadata and
live clipping controls. minmax_scale handles matrices/vectors on either axis.
See the [example](example/minmax_streaming.f90) and
[API contract](docs/API.md#minmaxscaler-streaming-and-free-maps).

RobustScaler supports NaNs, CSR maps, optional fitted statistics and normal
unit-variance adjustment. robust_scale covers vectors/matrices/CSR on both axes.
See the [example](example/robust_kernel_inputs.f90) and
[API contract](docs/API.md#robustscaler-sparse-inputs-and-optional-statistics).

StandardScaler supports weighted dense/CSR fitting and incremental batches,
missing observations, fitted count metadata and sparse-preserving transforms.
See the [example](example/standard_streaming.f90) and
[API contract](docs/API.md#standardscaler-weighted-streaming-and-csr-inputs).

The free `scale` function supports matrix axes, vectors and CSR input, including
source centering corrections and distinct near-zero rules. See the
[example](example/scale_axes.f90) and
[API contract](docs/API.md#free-standard-scaling-on-matrices-vectors-and-csr).

QuantileTransformer supports source-seeded dense/CSR sampling and sparse maps.
The free `quantile_transform` covers both matrix axes. See the
[example](example/quantile_sparse.f90) and
[API contract](docs/API.md#source-seeded-quantile-transforms-and-csr-inputs).

SimpleImputer supports numeric missing markers, empty-feature rules, dense/CSR
maps, callable statistics, indicators, names and dense inverse reconstruction.
See the [example](example/simple_imputer.f90) and
[API contract](docs/API.md#simpleimputer-numeric-missing-values-csr-and-indicators).


PowerTransformer and the free `power_transform` provide dense Yeo-Johnson and
Box-Cox maps with source likelihood optimization, live query controls and
inverse NaN/infinity boundaries. See the
[example](example/power_transforms.f90) and [API contract](docs/API.md#power-transforms).


SplineTransformer supports weighted knot placement, degree-zero and repeated
basis knots, feature names and owned CSR output with source zero slots.
See the [sparse example](example/spline_sparse.f90) and
[API contract](docs/API.md#b-spline-features). Portable native index ordering
now resolves the previously reported signed-weight tie differences.


KBinsDiscretizer supports seeded subsampling, named fits, owned CSR one-hot
maps and source inverse semantics for soft, signed and fractional inputs.
See the [example](example/kbins_sparse.f90) and
[API contract](docs/API.md#discretization).

OneHotEncoder supports numeric category selection, infrequent grouping, dropped
categories, named fits, owned CSR output and typed dense/CSR inverse results.
See the [example](example/onehot_categories.f90) and
[API contract](docs/API.md#numeric-onehotencoder).

The free `label_binarize` function supports explicit integer classes and dense
indicator matrices, with owned CSR output through `label_binarize_csr`.
See [the example](example/label_codes.f90) and
[API contract](docs/API.md#free-label-binarization).

The label-binarization functions also accept CSR targets, preserving duplicate
slots and explicit-zero recoding. See the [CSR target example](example/label_codes_sparse_targets.f90)
and [dtype/API contract](docs/API.md#csr-targets-for-label_binarize).

MultiLabelBinarizer supports owned CSR output and CSR inverse indicators,
including source raw-index order, duplicate slots and stored zeros.
See [the example](example/multilabel_sparse.f90) and
[API contract](docs/API.md#sparse-multilabelbinarizer).

`accuracy_score` supports normalization controls, sample weights and dense/CSR
multilabel subset matching. `zero_one_loss` provides the corresponding loss.
See [the example](example/subset_accuracy.f90) and
[API contract](docs/API.md#accuracy-and-zero-one-subset-metrics).

`class_likelihood_ratios` returns positive and negative binary classification
likelihood ratios, with explicit class ordering and sample weights.
See [the example](example/likelihood_ratios.f90) and
[API contract](docs/API.md#binary-class-likelihood-ratios).

Balanced accuracy, Matthews correlation and Cohen kappa support sample weights
and mixed numeric targets. Balanced accuracy includes chance adjustment;
kappa includes class selection/order and linear/quadratic ordinal weights.
See [the example](example/categorical_scores.f90) and
[API contract](docs/API.md#weighted-categorical-classification-scores).

`confusion_matrix` supports mixed numeric targets, class selection, sample
weights and true-row/predicted-column/all normalization. Existing unweighted
calls retain default-integer matrices; weighted/normalized calls return real64.
See [the example](example/confusion_matrix.f90) and
[API contract](docs/API.md#weighted-and-normalized-confusion-matrices).

`hamming_loss` supports mixed numeric targets, dense/CSR multilabel data and
sample weights, counting individual label errors without densifying sparse
targets. See [the example](example/hamming_loss.f90) and
[API contract](docs/API.md#weighted-dense-and-sparse-hamming-loss).


`r2_score` and `explained_variance_score` support sample weights, matrix targets,
uniform/variance/custom output weighting and `force_finite`. Owned per-output
vectors are available through `r2_score_raw` and `explained_variance_score_raw`.
See [the example](example/variance_scores.f90) and
[API contract](docs/API.md#weighted-multioutput-r2-and-explained-variance).


MSE, RMSE, MAE and MAPE support sample weights, matrix targets, custom output
weighting and owned per-output vectors. See [the example](example/error_metrics.f90)
and [API contract](docs/API.md#weighted-multioutput-regression-errors), including
sklearn's distinct RMSE aggregation and output-weight rules.


`median_absolute_error` supports sample weights, matrix targets, custom output
weighting and owned raw results. `max_error` accepts vector/one-column pairs
and propagates overflow quietly. See [the example](example/order_errors.f90)
and [API contract](docs/API.md#weighted-median-absolute-error-and-column-max-error).


MSLE/RMSLE support sample weights, matrix targets, custom aggregation and owned
raw results, including valid targets between -1 and zero. Poisson/Gamma deviance
support weights and vector/one-column pairs. See
[the example](example/distribution_errors.f90) and
[API contract](docs/API.md#weighted-logarithmic-errors-and-poissongamma-deviance).


General Tweedie deviance and D2 support sample weighting and vector/column pairs,
including source-compatible nonfinite weights and D2's one-sample shortcut.
See [the example](example/tweedie_scores.f90) and
[API contract](docs/API.md#general-weighted-tweedie-deviance-and-d2).


Pinball loss and D2 quantile/absolute scores support matrix rank pairs, modern
multioutput selection, legacy weight keywords and owned raw helpers. See
[the example](example/quantile_losses.f90) and
[API contract](docs/API.md#pinball-loss-and-d2-quantile-scores).


Streaming nearest-pair searches are available as `pairwise_distances_argmin`
and `pairwise_distances_argmin_min`, with dense/CSR inputs, axis selection,
common named distances and row callbacks. See [the API](docs/API.md#streaming-nearest-pair-reductions)
and [example/nearest_pairs.f90](example/nearest_pairs.f90).

## Weighted KernelRidge

KernelRidge supports dense/CSR features, multiple targets, sample weights and
per-target penalties through the shared named, callback and GP kernels. See
[the API](docs/API.md#weighted-multioutput-kernelridge) for supported combinations
and singular-system numerical limits, and run
`fpm run --example weighted_kernel_ridge` for an example.

## Dummy baselines

Dummy baselines support sample weights, multiple outputs, CSR features and
NumPy-compatible integer-seeded uniform/stratified classification. See
[the API](docs/API.md#weighted-multioutput-dummy-baselines) and
[the weighted example](example/weighted_dummy.f90).

## Bernoulli feature modes

Set `bernoulli_nb%binarize=.false.` to retain raw dense/CSR feature values,
matching sklearn's `binarize=None`, including streaming fits. See
[the API](docs/API.md#bernoullinb-raw-feature-mode) and
[the example](example/raw_bernoulli.f90).

## Covariance functions

Array calls to `empirical_covariance`, `shrunk_covariance`, `ledoit_wolf` and
`oas` complement the existing estimator constructors. Shrinkage accepts
square-matrix batches through rank 15. See [the API](docs/API.md#covariance-functions)
and [the example](example/covariance_functions.f90).

## One-way ANOVA

`f_oneway` computes per-feature F statistics and p-values for unequal-sized
dense or CSR sample groups. See [the API](docs/API.md#one-way-anova) and
[example/anova.f90](example/anova.f90).

## Dictionary-learning functions

`dict_learning` and `dict_learning_online` return owned factorization results.
Both support mutable typed callbacks. See [the API](docs/API.md#dictionary-learning-functions-and-callbacks)
and [example/dictionary_functions.f90](example/dictionary_functions.f90), including
numerical limits for zero-tolerance stopping and null-space initialization.

## Dummy columns and covariance likelihood

`add_dummy_feature` prepends a constant column to dense or CSR data.
`log_likelihood` evaluates the normalized covariance-model likelihood.
See [the API](docs/API.md#dummy-feature-and-covariance-likelihood-functions) and
[example/dummy_likelihood.f90](example/dummy_likelihood.f90).

## Weighted Lloyd and Elkan KMeans

`kmeans` now supports weighted dense/CSR Lloyd and Elkan fitting, private sklearn-compatible
seeded initialization, restarts and dense/CSR queries. The `k_means` function
returns owned centers, labels, inertia and iteration metadata. See
[the API](docs/API.md#weighted-lloyd-and-elkan-kmeans) and
[example/weighted_kmeans.f90](example/weighted_kmeans.f90) and
[example/elkan_kmeans.f90](example/elkan_kmeans.f90).

## Classification reports

`classification_report` returns owned per-class and aggregate metrics plus
sklearn-style formatted text for numeric classification and dense/CSR
multilabel targets. See [the API](docs/API.md#classification-reports) and
[example/classification_report.f90](example/classification_report.f90).

## Chunked pairwise distances

`pairwise_distances_chunked` streams dense distance blocks from dense/CSR
features, with named or callable metrics and typed reductions. See
[the API](docs/API.md#chunked-pairwise-distances) and
[example/pairwise_chunks.f90](example/pairwise_chunks.f90).

KNN and radius-neighbor regression also accept joint matrix targets, weighted
R2 scoring, dense precomputed distances and self-excluding training queries.
See [the API](docs/API.md#joint-neighbor-regression) and
[example/neighbor_outputs.f90](example/neighbor_outputs.f90). Fixed-count
distance ties can differ from scikit-learn's selected neighbors.

KNN classification supports shared-search joint integer targets, per-output
class probabilities, weighted subset accuracy and self-excluding queries. See
[the API](docs/API.md#joint-knn-classification) and
[example/neighbor_classification_outputs.f90](example/neighbor_classification_outputs.f90).

Radius classification supports joint targets, per-output outlier labels and
most-frequent-class fallback. See [the API](docs/API.md#joint-radius-neighbor-classification)
and [example/radius_classification_outputs.f90](example/radius_classification_outputs.f90).

Functional KNN/radius CSR graphs and stable CSR value sorting are available for
dense/CSR data and supported fitted neighbor estimators. See
[the API](docs/API.md#functional-neighbor-graphs-and-csr-value-sorting) and
[example/functional_neighbor_graphs.f90](example/functional_neighbor_graphs.f90).
