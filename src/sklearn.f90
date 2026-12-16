! Convenience facade; individual sklearn_* modules may also be imported.
module sklearn
  use sklearn_birch_estimators,only:make_clusterer,clusterer_box
  use sklearn_finiteness,only:assert_all_finite
  use sklearn_symmetry,only:check_symmetric
  use sklearn_batches,only:index_slice,gen_batches,gen_even_slices
  use sklearn_sparse_medians,only:csc_median_axis_0
  use sklearn_csc,only:csc_matrix,csc_from_arrays,csc_from_dense,csc_from_csr,csr_from_csc,csr_active_prefix
  use sklearn_sparse_permutations,only:inplace_swap_row,inplace_swap_column,inplace_swap_row_csr,inplace_swap_row_csc
  use sklearn_graph,only:single_source_shortest_path_length
  use sklearn_murmurhash,only:murmurhash3_32
  use sklearn_scorers,only:named_scorer,get_scorer,get_scorer_names,make_scorer,metric_scorer,metric_response
  use sklearn_extmath,only:weighted_mode,weighted_mode_result,randomized_range_finder
  use sklearn_extmath,only:randomized_svd,randomized_svd_result
  use sklearn_extmath,only:randomized_eigsh,randomized_eigsh_result
  use sklearn_extmath,only:safe_sparse_dot
  use sklearn_extmath,only:row_norms,squared_norm,softmax,softmax_inplace
  use sklearn_extmath,only:svd_flip,density
  use sklearn_extmath,only:stable_cumsum
  use sklearn_extmath,only:fast_logdet
  use sklearn_extmath,only:make_nonnegative
  use sklearn_extmath,only:safe_sqr,safe_sqr_inplace
  use sklearn_extmath,only:cartesian,cartesian_axis,cartesian_into
  use sklearn_sparse_counts,only:count_nonzero
  use sklearn_sparse_operations,only:min_max_axis,inplace_column_scale,inplace_row_scale
  use sklearn_sparse_operations,only:inplace_csr_column_scale,inplace_csr_row_scale
  use sklearn_sparse_moments,only:mean_variance_axis,incr_mean_variance_axis
  use sklearn_random,only:sample_without_replacement
  use sklearn_common, only: dp
  use sklearn_resampling, only: resample,shuffle
  use sklearn_class_weight, only: class_weight_map,compute_class_weight,compute_sample_weight
  use sklearn_preprocessing
  use sklearn_metrics
  use sklearn_image
  use sklearn_compose
  use sklearn_pipeline
  use sklearn_feature_composition,only:composition_matrix
  use sklearn_inspection
  use sklearn_calibration
  use sklearn_linear_model
  use sklearn_naive_bayes
  use sklearn_neighbors
  use sklearn_cluster
  use sklearn_decomposition
  use sklearn_tree
  use sklearn_ensemble
  use sklearn_model_selection
  use sklearn_search
  use sklearn_validation, only: cross_validate,cross_val_predict,cross_val_predict_class, &
    matrix_cv_prediction,cv_validation_score=>cross_val_score,cv_score_real_matrix_adapter=>score_real_matrix, &
    cv_score_integer_matrix_adapter=>score_integer_matrix,cv_score_logical_matrix_adapter=>score_logical_matrix, &
    cross_validation_options,cross_validation_result,cv_estimator,learning_curve,validation_curve, &
    permutation_test_score,learning_curve_options,learning_curve_result,validation_curve_result,permutation_score_result
  use sklearn_threshold
  use sklearn_feature_selection
  use sklearn_dummy
  use sklearn_kernel_ridge
  use sklearn_discriminant_analysis
  use sklearn_svm
  use sklearn_mixture
  use sklearn_neural_network
  use sklearn_datasets
  use sklearn_gaussian_process
  use sklearn_gp_kernels,only:gp_kernel,gp_kernel_parameter,rbf_covariance,matern_covariance, &
    rational_quadratic_covariance,periodic_covariance,dot_product_covariance, &
    constant_covariance,white_covariance,operator(+),operator(*),operator(**)
  use sklearn_gp_pairwise,only:pairwise_covariance
  use sklearn_gp_compound
  use sklearn_covariance
  use sklearn_feature_extraction
  use sklearn_feature_extraction_text
  use sklearn_kernel_pca
  use sklearn_manifold
  use sklearn_outlier
  use sklearn_semi_supervised
  use sklearn_random_projection
  use sklearn_isotonic
  use sklearn_kernel_approximation
  use sklearn_cross_decomposition
  use sklearn_multiclass
  use sklearn_multioutput
  use sklearn_frozen, only: frozen_estimator,frozen_parameters
  implicit none
  interface cross_val_score
    procedure::cv_vector_real_options
    procedure::cv_mlp_classifier_real
    procedure::cv_mlp_regressor_real
    procedure::cv_pipeline_real
    procedure::cv_vector_integer_options
    procedure::cv_mlp_classifier_integer
    procedure::cv_mlp_regressor_integer
    procedure::cv_pipeline_integer
    procedure::cv_score_real_matrix_adapter,cv_score_integer_matrix_adapter,cv_score_logical_matrix_adapter
  end interface
  public
  private::lle_neighbor_input
  private::fit_huber_column_subset
  private::cv_score_real_matrix_adapter,cv_score_integer_matrix_adapter,cv_score_logical_matrix_adapter
  private::cv_validation_score
  private::cv_vector_real_options
  private::cv_mlp_classifier_real
  private::cv_mlp_regressor_real
  private::cv_pipeline_real
  private::cv_vector_integer_options
  private::cv_mlp_classifier_integer
  private::cv_mlp_regressor_integer
  private::cv_pipeline_integer
contains
  function cv_vector_real_options(estimator,x,y,options,sample_weight)result(scores)
    class(*),intent(in)::estimator
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    type(cross_validation_options),intent(in)::options
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::scores(:)
    scores=cv_validation_score(estimator,x,y,options,sample_weight)
  end function
  function cv_mlp_classifier_real(estimator,x,y)result(scores)
    class(mlp_classifier),intent(in)::estimator
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),allocatable::scores(:)
    scores=cv_validation_score(estimator,x,y)
  end function
  function cv_mlp_regressor_real(estimator,x,y)result(scores)
    class(mlp_regressor),intent(in)::estimator
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),allocatable::scores(:)
    scores=cv_validation_score(estimator,x,y)
  end function
  function cv_pipeline_real(estimator,x,y)result(scores)
    class(pipeline),intent(in)::estimator
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),allocatable::scores(:)
    scores=cv_validation_score(estimator,x,y)
  end function
  function cv_vector_integer_options(estimator,x,y,options,sample_weight)result(scores)
    class(*),intent(in)::estimator
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    type(cross_validation_options),intent(in)::options
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::scores(:)
    scores=cv_validation_score(estimator,x,y,options,sample_weight)
  end function
  function cv_mlp_classifier_integer(estimator,x,y)result(scores)
    class(mlp_classifier),intent(in)::estimator
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),allocatable::scores(:)
    scores=cv_validation_score(estimator,x,y)
  end function
  function cv_mlp_regressor_integer(estimator,x,y)result(scores)
    class(mlp_regressor),intent(in)::estimator
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),allocatable::scores(:)
    scores=cv_validation_score(estimator,x,y)
  end function
  function cv_pipeline_integer(estimator,x,y)result(scores)
    class(pipeline),intent(in)::estimator
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),allocatable::scores(:)
    scores=cv_validation_score(estimator,x,y)
  end function
end module
