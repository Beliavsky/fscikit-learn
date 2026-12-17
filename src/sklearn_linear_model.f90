module sklearn_linear_model
  use sklearn_ols_prediction,only:ols_prediction_product
  use sklearn_theil_spatial_median,only:theil_spatial_median
  use sklearn_theil_least_squares,only:theil_lstsq
  use sklearn_numpy_matvec,only:numpy_matvec
  use sklearn_forest_core,only:random_forest_regressor,clone_forest_regression
  use sklearn_tree,only:decision_tree_regressor,clone_tree_regression
  use sklearn_neighbors,only:kneighbors_regressor,radius_neighbors_regressor
  use sklearn_kernel_ridge,only:kernel_ridge
  use sklearn_dummy,only:dummy_regressor
  use sklearn_kernel_svm,only:svr,nu_svr
  use sklearn_linear_svm,only:linear_svr
  use sklearn_svm_clone,only:reset_svm_regression_clone
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_perceptron,only:perceptron
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_exceptions,only:ieee_all,ieee_get_flag,ieee_set_flag,ieee_get_halting_mode,ieee_set_halting_mode,ieee_status_type,ieee_get_status,ieee_set_status
  use sklearn_ard_core,only:ard_solve
  use sklearn_bayesian_ridge_core,only:bayesian_ridge_solve,bayesian_posterior_std
  use sklearn_ols_core,only:fit_ols_estimator,ols_solution
  use sklearn_ridge_estimator_core,only:fit_ridge_estimator
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_bagging_sampling,only:sample_indices
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use sklearn_huber_solver,only:huber_solve
  use sklearn_glm_lbfgs,only:glm_lbfgs_solve,glm_suspend_ieee,glm_restore_ieee,glm_raw_prediction
  use sklearn_logistic_lbfgs,only:logistic_lbfgs_solve
  use sklearn_logistic_newton_cg,only:logistic_newton_cg_solve
  use sklearn_logistic_newton_cholesky,only:logistic_newton_cholesky_solve
  use sklearn_logistic_liblinear,only:logistic_liblinear_solve
  use sklearn_logistic_sag,only:logistic_sag_state,logistic_sag_solve
  use sklearn_kernel_dispatch,only:sag_row_norm=>kernel_dense_norm_squared
  use sklearn_glm_newton,only:glm_newton_solve
  use sklearn_class_weight,only:class_weight_map,compute_class_weight
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_ridge_solver,only:ridge_regression,ridge_solver_options,ridge_solution
  use sklearn_csc,only:csc_matrix,csr_from_csc,csr_active_prefix
  use sklearn_sparse_moments,only:mean_variance_axis
  use sklearn_coordinate_paths,only:enet_path,lasso_path,coordinate_path_options,coordinate_path_result
  use sklearn_omp_paths,only:orthogonal_mp,orthogonal_mp_gram,omp_result
  use sklearn_nnls, only: positive_least_squares
  use sklearn_resampling, only: index_split,shuffle_split,stratified_shuffle_split
  use sklearn_composite_scores, only: score_weights
  use sklearn_ieee_math, only: ieee_mean,ieee_quotient,ieee_product,ieee_total,ieee_difference
  use sklearn_omp_cv, only: orthogonal_matching_pursuit_cv
  use sklearn_least_angle, only: lars,lasso_lars,lars_path,lars_path_gram,lars_path_result, &
    lars_cv,lasso_lars_cv,lasso_lars_ic
  use sklearn_sgd_one_class, only: sgd_one_class_svm
  use sklearn_quantile, only: quantile_regressor
  use sklearn_sgd, only: sgd_regressor,sgd_classifier
  use sklearn_multitask, only: multi_task_elastic_net,multi_task_lasso,multi_task_elastic_net_cv,multi_task_lasso_cv
  use sklearn_ridge_classification, only: ridge_classifier,ridge_classifier_cv
  use sklearn_common
  use sklearn_metrics, only: r2_score,accuracy_score,roc_auc_score
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_negative_inf,ieee_positive_inf,ieee_fma
  implicit none
  private
  public::ridge_regression,ridge_solver_options,ridge_solution
  public :: orthogonal_matching_pursuit_cv
  public :: orthogonal_mp,orthogonal_mp_gram,omp_result
  public :: enet_path,lasso_path,coordinate_path_options,coordinate_path_result
  public :: lars,lasso_lars,lars_path,lars_path_gram,lars_path_result,lars_cv,lasso_lars_cv,lasso_lars_ic
  public :: sgd_one_class_svm
  public :: quantile_regressor
  public :: sgd_regressor,sgd_classifier
  public :: multi_task_elastic_net,multi_task_lasso,multi_task_elastic_net_cv,multi_task_lasso_cv
  public :: ridge_classifier,ridge_classifier_cv
  public :: elastic_net_cv,lasso_cv
  public :: linear_regression, ridge, lasso, elastic_net, logistic_regression, perceptron
  public :: logistic_regression_cv
  public :: bayesian_ridge, ard_regression, orthogonal_matching_pursuit
  public :: reset_ransac_fit,regressor_prediction_rank
  public :: fit_huber_column_subset
  public :: huber_regressor,ransac_regressor,tweedie_regressor,poisson_regressor,gamma_regressor
  public :: theil_sen_regressor
  public :: passive_aggressive_classifier,passive_aggressive_regressor
  type :: pa_state
    real(dp),allocatable::standard(:),average(:)
    real(dp)::standard_bias=0,average_bias=0
    logical::has_average=.false.,public_average=.false.
  end type
  type :: pa_config
    real(dp) :: c=1,tol=1.e-3_dp,epsilon=0.1_dp
    integer :: max_iter=1000,n_iter_no_change=5,average=0,random_state=0
    logical :: shuffle=.true.,fit_intercept=.true.,classification=.false.,pa_two=.false.
    logical::early_stopping=.false.
  end type
  type :: linear_regression
    logical :: fit_intercept=.true.,positive=.false.
    real(dp), allocatable :: coef_(:)
    real(dp) :: intercept_=0
    integer :: rank_=0,n_features_in_=0,n_targets_=0
    real(dp),allocatable::coef_matrix_(:,:),intercepts_(:),singular_(:)
    integer,allocatable::lsqr_iterations_(:),lsqr_stop_code_(:)
    logical::matrix_target_=.false.
    character(8)::least_squares_solver_=''
  contains
    procedure :: fit_dense=>ols_fit
    procedure :: fit_dense_weighted=>ols_fit_dw,fit_sparse=>ols_fit_sv,fit_matrix=>ols_fit_dm
    procedure :: fit_sparse_matrix=>ols_fit_sm
    procedure :: fit_scalar_dw=>ols_fit_dws,fit_scalar_dm=>ols_fit_dms
    procedure :: fit_scalar_sv=>ols_fit_svs,fit_scalar_sm=>ols_fit_sms
    generic :: fit=>fit_dense,fit_dense_weighted,fit_sparse,fit_matrix,fit_sparse_matrix, &
      fit_scalar_dw,fit_scalar_dm,fit_scalar_sv,fit_scalar_sm
    procedure :: predict_dense=>linear_predict,predict_sparse=>ols_predict_sparse
    generic :: predict=>predict_dense,predict_sparse
    procedure :: predict_matrix_dense=>ols_predict_dm,predict_matrix_sparse=>ols_predict_sm
    generic :: predict_matrix=>predict_matrix_dense,predict_matrix_sparse
    procedure :: score_dense=>linear_score,score_dw=>ols_score_dw,score_sv=>ols_score_sv
    procedure :: score_dm=>ols_score_dm,score_sm=>ols_score_sm
    generic :: score=>score_dense,score_dw,score_sv,score_dm,score_sm
  end type
  type, extends(linear_regression) :: ridge
    real(dp) :: alpha=1,tol=1.e-4_dp
    integer :: max_iter=-1,random_state=0
    character(16) :: solver='auto',solver_=''
    real(dp),allocatable::alpha_per_target(:)
    integer,allocatable::n_iter_(:),native_iterations_(:),stop_code_(:)
    logical,allocatable::converged_per_target_(:)
    logical::converged_=.false.
  contains
    procedure :: fit_dense=>ridge_fit
    procedure :: fit_dense_weighted=>ridge_fit_dw,fit_sparse=>ridge_fit_sv,fit_matrix=>ridge_fit_dm
    procedure :: fit_sparse_matrix=>ridge_fit_sm
    procedure :: fit_scalar_dw=>ridge_fit_dws,fit_scalar_dm=>ridge_fit_dms
    procedure :: fit_scalar_sv=>ridge_fit_svs,fit_scalar_sm=>ridge_fit_sms
    procedure :: predict_dense=>ridge_predict_dense,predict_sparse=>ridge_predict_sparse
    procedure :: predict_matrix_dense=>ridge_predict_dm,predict_matrix_sparse=>ridge_predict_sm
    procedure :: score_dense=>ridge_score_dense,score_dw=>ridge_score_dw,score_sv=>ridge_score_sv
    procedure :: score_dm=>ridge_score_dm,score_sm=>ridge_score_sm
  end type
  type, extends(linear_regression) :: elastic_net
    real(dp) :: alpha=1, l1_ratio=0.5_dp,tol=1.e-8_dp
    integer :: max_iter=10000,n_iter_=0
    logical :: converged_=.false.,warm_start=.false.
    integer::random_state=0
    character(16)::selection='cyclic',precompute_mode='false'
    real(dp)::dual_gap_=0
    real(dp),allocatable::dual_gaps_(:)
    integer,allocatable::n_iter_per_target_(:)
    logical,allocatable::converged_per_target_(:)
  contains
    procedure :: fit_dense=>elastic_fit,fit_dense_weighted=>elastic_fit_dw,fit_scalar_dw=>elastic_fit_dws
    procedure :: fit_matrix=>elastic_fit_dm,fit_scalar_dm=>elastic_fit_dms
    procedure :: fit_sparse=>elastic_fit_sv,fit_scalar_sv=>elastic_fit_svs
    procedure :: fit_sparse_matrix=>elastic_fit_sm,fit_scalar_sm=>elastic_fit_sms
    procedure::elastic_fit_cv,elastic_fit_cm,elastic_fit_cvs,elastic_fit_cms
    generic::fit=>elastic_fit_cv,elastic_fit_cm,elastic_fit_cvs,elastic_fit_cms
    procedure::predict_sparse=>elastic_predict_sparse,predict_matrix_dense=>elastic_predict_dm,predict_matrix_sparse=>elastic_predict_sm
    procedure::score_dw=>elastic_score_dw,score_sv=>elastic_score_sv,score_dm=>elastic_score_dm,score_sm=>elastic_score_sm
    procedure::elastic_predict_cv,elastic_predict_cm,elastic_score_cv,elastic_score_cm
    generic::predict=>elastic_predict_cv
    generic::predict_matrix=>elastic_predict_cm
    generic::score=>elastic_score_cv,elastic_score_cm
  end type
  type, extends(elastic_net) :: lasso
  contains
    procedure :: fit_dense=>lasso_fit
  end type
  ! CV contracts: sklearn 1.6.1 linear_model/_coordinate_descent.py (BSD).
  type, extends(elastic_net) :: elastic_net_cv
    integer :: cv=5,n_alphas=100
    real(dp) :: eps=1.e-3_dp,alpha_=0,l1_ratio_=0,best_mse_=0
    real(dp), allocatable :: alphas(:),l1_ratios(:),alphas_(:,:),mse_path_(:,:,:)
    logical :: all_cv_converged_=.false.
    character(16)::precompute='auto'
    type(index_split),allocatable::splits(:)
  contains
    procedure :: fit_dense=>elastic_cv_fit,fit_dense_weighted=>coordinate_cv_dw,fit_scalar_dw=>coordinate_cv_dws
    procedure :: fit_matrix=>coordinate_cv_dm,fit_scalar_dm=>coordinate_cv_dms
    procedure :: fit_sparse=>coordinate_cv_sv,fit_scalar_sv=>coordinate_cv_svs
    procedure :: fit_sparse_matrix=>coordinate_cv_sm,fit_scalar_sm=>coordinate_cv_sms
    procedure :: elastic_fit_cv=>coordinate_cv_cv,elastic_fit_cvs=>coordinate_cv_cvs
    procedure :: elastic_fit_cm=>coordinate_cv_cm,elastic_fit_cms=>coordinate_cv_cms
  end type
  type, extends(elastic_net_cv) :: lasso_cv
  contains
    procedure :: fit_dense=>lasso_cv_fit
  end type
  type :: logistic_regression
    logical :: fit_intercept=.true., converged_=.false.,warm_start=.false.
    logical :: dual=.false.
    real(dp) :: c=1, tol=1.e-4_dp
    real(dp) :: intercept_scaling=1
    real(dp) :: l1_ratio=-1
    integer :: max_iter=100,n_iter_=0
    integer :: random_state=0
    integer, allocatable :: classes_(:)
    real(dp), allocatable :: coef_(:,:),intercept_(:)
    character(16)::solver='lbfgs',solver_used_=''
    character(16)::penalty='l2'
    character(128)::optimization_message_=''
    character(16)::multi_class='auto',multi_class_used_=''
    character(8)::class_weight_mode='none'
    type(class_weight_map)::class_weights
    integer,allocatable::n_iter_per_class_(:)
    logical,allocatable::converged_per_class_(:)
    character(128),allocatable::optimization_messages_(:)
  contains
    procedure::set_weight_mode=>logistic_set_weight_mode,set_weight_map=>logistic_set_weight_map
    generic::set_class_weight=>set_weight_mode,set_weight_map
    procedure :: fit_dense=>logistic_fit,fit_csr=>logistic_fit_csr
    generic :: fit=>fit_dense,fit_csr
    procedure :: decision_dense=>logistic_decision,decision_csr=>logistic_decision_csr
    generic :: decision_function=>decision_dense,decision_csr
    procedure :: proba_dense=>logistic_proba,proba_csr=>logistic_proba_csr
    generic :: predict_proba=>proba_dense,proba_csr
    procedure,private::log_proba_dense=>logistic_log_proba_dense,log_proba_csr=>logistic_log_proba_csr
    generic::predict_log_proba=>log_proba_dense,log_proba_csr
    procedure :: predict_dense=>logistic_predict,predict_csr=>logistic_predict_csr
    generic :: predict=>predict_dense,predict_csr
    procedure :: score_dense=>logistic_score,score_csr=>logistic_score_csr
    generic :: score=>score_dense,score_csr
  end type
  ! Dense L2 LogisticRegressionCV (sklearn 1.6.1 _logistic.py, BSD-3-Clause).
  type, extends(logistic_regression) :: logistic_regression_cv
    integer :: cv=5,n_cs=10,n_features_in_=0
    logical :: refit=.true.,class_weight_balanced=.false.,all_cv_converged_=.false.
    character(20) :: scoring='accuracy'
    real(dp), allocatable :: cs(:),cs_(:),c_(:),class_weight(:),class_weight_(:),scores_(:,:)
    real(dp), allocatable :: coefs_paths_(:,:,:,:),refit_init_(:,:)
    integer, allocatable :: path_classes_(:),best_c_indices_(:),n_iter_path_(:,:)
    logical, allocatable :: converged_path_(:,:)
    type(index_split), allocatable :: splits(:),cv_splits_(:)
    real(dp),allocatable::score_paths_(:,:,:)
    integer,allocatable::n_iter_paths_(:,:,:),best_c_indices_by_class_(:,:)
    logical,allocatable::converged_paths_(:,:,:)
    real(dp),allocatable::l1_ratios(:),l1_ratio_(:),l1_ratios_(:)
    real(dp),allocatable::elastic_coefs_paths_(:,:,:,:,:),elastic_score_paths_(:,:,:,:)
    integer,allocatable::elastic_n_iter_paths_(:,:,:,:),best_l1_indices_by_class_(:,:)
    logical,allocatable::elastic_converged_paths_(:,:,:,:)
  contains
    procedure :: fit_dense=>logistic_cv_fit,fit_csr=>logistic_cv_fit_csr
    procedure :: score_dense=>logistic_cv_score,score_csr=>logistic_cv_score_csr
  end type
  type :: passive_aggressive_classifier
    real(dp) :: c=1,tol=1.e-3_dp,t_=1
    integer :: max_iter=1000,n_iter_no_change=5,average=0,random_state=0,n_iter_=0,n_features_in_=0
    character(16) :: loss='hinge'
    logical :: fit_intercept=.true.,shuffle=.true.,class_weight_balanced=.false.,converged_=.false.,warm_start=.false.
    integer, allocatable :: classes_(:),n_iter_per_class_(:)
    real(dp), allocatable :: coef_(:,:),intercept_(:),loss_(:)
    type(pa_state),allocatable,private::states_(:)
    integer,private::bias_public_=0
    logical,private::bias_standard_average_=.false.
    logical::early_stopping=.false.
    real(dp)::validation_fraction=.1_dp
    logical,allocatable::validation_mask_(:)
  contains
    procedure,private::fit_dense=>pa_classifier_fit,fit_csr=>pa_classifier_fit_csr
    generic::fit=>fit_dense,fit_csr
    procedure,private::partial_dense=>pa_classifier_partial,partial_csr=>pa_classifier_partial_csr
    generic::partial_fit=>partial_dense,partial_csr
    procedure,private::decision_dense=>pa_classifier_decision,decision_csr=>pa_classifier_decision_csr
    generic::decision_function=>decision_dense,decision_csr
    procedure,private::predict_dense=>pa_classifier_predict,predict_csr=>pa_classifier_predict_csr
    generic::predict=>predict_dense,predict_csr
    procedure,private::score_dense=>pa_classifier_score,score_csr=>pa_classifier_score_csr
    generic::score=>score_dense,score_csr
  end type
  type, extends(linear_regression) :: passive_aggressive_regressor
    real(dp) :: c=1,tol=1.e-3_dp,epsilon=0.1_dp,t_=1,loss_=0
    integer :: max_iter=1000,n_iter_no_change=5,average=0,random_state=0,n_iter_=0
    character(32) :: loss='epsilon_insensitive'
    logical :: shuffle=.true.,converged_=.false.,warm_start=.false.
    type(pa_state),private::state_
    logical::early_stopping=.false.
    real(dp)::validation_fraction=.1_dp
    logical,allocatable::validation_mask_(:)
  contains
    procedure :: fit_dense=>pa_regressor_fit,fit_sparse=>pa_regressor_fit_csr
    procedure :: predict_sparse=>pa_regressor_predict_csr,score_sv=>pa_regressor_score_csr
    procedure,private::partial_dense=>pa_regressor_partial,partial_csr=>pa_regressor_partial_csr
    generic::partial_fit=>partial_dense,partial_csr
  end type
  type, extends(linear_regression) :: bayesian_ridge
    integer :: max_iter=300,n_iter_=0
    real(dp) :: tol=1.e-3_dp,alpha_1=1.e-6_dp,alpha_2=1.e-6_dp
    real(dp) :: lambda_1=1.e-6_dp,lambda_2=1.e-6_dp,alpha_init=-1,lambda_init=1
    real(dp) :: alpha_=0,lambda_=0
    logical :: converged_=.false.
    real(dp), allocatable :: sigma_(:,:),scores_(:),x_offset_(:),x_scale_(:)
    logical::compute_score=.false.
  contains
    procedure :: fit_dense=>bayesian_fit
    procedure :: fit_dense_weighted=>bayesian_fit_dw,fit_scalar_dw=>bayesian_fit_dws
    procedure :: fit_matrix=>bayesian_fit_dm,fit_scalar_dm=>bayesian_fit_dms
    procedure :: score_dw=>bayesian_score_dw,score_dm=>bayesian_score_dm
    procedure :: predict_std=>bayesian_std
  end type
  type, extends(linear_regression) :: ard_regression
    integer :: max_iter=300,n_iter_=0
    real(dp) :: tol=1.e-3_dp,alpha_1=1.e-6_dp,alpha_2=1.e-6_dp
    real(dp) :: lambda_1=1.e-6_dp,lambda_2=1.e-6_dp,threshold_lambda=1.e4_dp,alpha_=0
    logical :: converged_=.false.
    real(dp), allocatable :: lambda_(:),sigma_(:,:),scores_(:),x_offset_(:),x_scale_(:)
    logical::compute_score=.false.
  contains
    procedure :: fit_dense=>ard_fit
    procedure :: fit_matrix=>ard_fit_dm
    procedure :: predict_std=>ard_std
  end type
  type, extends(linear_regression) :: orthogonal_matching_pursuit
    integer :: n_nonzero_coefs=0,n_iter_=0
    real(dp) :: tol=-1
  contains
    procedure :: fit_dense=>omp_fit
  end type
  type, extends(linear_regression) :: huber_regressor
    real(dp) :: epsilon=1.35_dp,alpha=1.e-4_dp,tol=1.e-5_dp,scale_=1,loss_=0
    integer :: max_iter=100,n_iter_=0
    logical :: converged_=.false.,warm_start=.false.
    character(60)::optimization_message_=''
    logical, allocatable :: outliers_(:)
  contains
    procedure :: fit_dense=>huber_fit
    procedure :: fit_dense_weighted=>huber_fit_dw,fit_scalar_dw=>huber_fit_dws
    procedure :: fit_sparse=>huber_fit_sv,fit_scalar_sv=>huber_fit_svs
    procedure :: fit_matrix=>huber_fit_dm,fit_scalar_dm=>huber_fit_dms
    procedure :: fit_sparse_matrix=>huber_fit_sm,fit_scalar_sm=>huber_fit_sms
    procedure :: predict_sparse=>huber_predict_sparse
    procedure :: score_dw=>huber_score_dw,score_sv=>huber_score_sv
    procedure :: score_dm=>huber_score_dm,score_sm=>huber_score_sm
    procedure::huber_fit_csc,huber_fit_csc_scalar,huber_fit_csc_matrix,huber_fit_csc_matrix_scalar
    generic::fit=>huber_fit_csc,huber_fit_csc_scalar,huber_fit_csc_matrix,huber_fit_csc_matrix_scalar
    procedure::huber_predict_csc,huber_score_csc,huber_score_csc_matrix
    generic::predict=>huber_predict_csc
    generic::score=>huber_score_csc,huber_score_csc_matrix
  end type
  type, extends(linear_regression) :: ransac_regressor
    integer :: min_samples=0,max_trials=100,random_state=0,stop_n_inliers=huge(1),max_skips=huge(1)
    integer :: n_trials_=0,n_skips_no_inliers_=0,n_skips_invalid_data_=0,n_skips_invalid_model_=0
    integer :: min_samples_=0
    real(dp) :: residual_threshold=-1,stop_probability=.99_dp,stop_score=huge(1._dp),residual_threshold_=0
    character(20) :: loss='absolute_error'
    logical, allocatable :: inlier_mask_(:)
    logical::skips_exceeded_=.false.
    type(linear_regression)::estimator_
    class(*),allocatable::base_estimator,base_estimator_
    logical,private::fractional_min_samples_=.false.,explicit_min_samples_=.false.
    real(dp),private::min_samples_fraction_=0
    procedure(ransac_data_check),pointer,nopass::is_data_valid=>null()
    procedure(ransac_model_check),pointer,nopass::is_model_valid=>null()
    procedure(ransac_estimator_check),pointer,nopass::is_estimator_valid=>null()
    procedure(ransac_loss_callback),pointer,nopass::loss_callback=>null()
  contains
    procedure :: fit_dense=>ransac_fit
    procedure :: fit_dense_weighted=>ransac_fit_dw,fit_scalar_dw=>ransac_fit_dws
    procedure :: fit_sparse=>ransac_fit_sv,fit_scalar_sv=>ransac_fit_svs
    procedure :: fit_matrix=>ransac_fit_dm,fit_scalar_dm=>ransac_fit_dms
    procedure :: fit_sparse_matrix=>ransac_fit_sm,fit_scalar_sm=>ransac_fit_sms
    procedure :: predict_dense=>ransac_predict_d,predict_sparse=>ransac_predict_sv
    procedure :: score_dense=>ransac_score_d
    procedure :: predict_matrix_dense=>ransac_predict_dm,predict_matrix_sparse=>ransac_predict_sm
    procedure :: score_dw=>ransac_score_dw,score_sv=>ransac_score_sv
    procedure :: score_dm=>ransac_score_dm,score_sm=>ransac_score_sm
    procedure,private::ransac_set_min_integer,ransac_set_min_fraction
    generic::set_min_samples=>ransac_set_min_integer,ransac_set_min_fraction
    procedure::clear_min_samples=>ransac_clear_min
    procedure::ransac_fit_csc,ransac_fit_csc_scalar,ransac_fit_csc_matrix,ransac_fit_csc_matrix_scalar
    generic::fit=>ransac_fit_csc,ransac_fit_csc_scalar,ransac_fit_csc_matrix,ransac_fit_csc_matrix_scalar
    procedure::ransac_predict_csc,ransac_predict_csc_matrix,ransac_score_csc,ransac_score_csc_matrix
    generic::predict=>ransac_predict_csc
    generic::predict_matrix=>ransac_predict_csc_matrix
    generic::score=>ransac_score_csc,ransac_score_csc_matrix
  end type
  type, extends(linear_regression) :: theil_sen_regressor
    integer :: n_subsamples=0,max_subpopulation=10000,max_iter=300,random_state=0
    integer :: n_subsamples_=0,n_subpopulation_=0,n_iter_=0
    real(dp) :: tol=1.e-3_dp,breakdown_=0
    logical :: exhaustive_=.false.,converged_=.false.
    integer, allocatable :: subsets_(:,:)
  contains
    procedure :: fit_dense=>theil_sen_fit
    procedure :: predict_dense=>theil_sen_predict
    procedure :: fit_stream=>theil_sen_fit_stream
    generic :: fit=>fit_stream
    procedure :: fit_matrix=>theil_sen_fit_column
    procedure :: fit_column_stream=>theil_sen_fit_column_stream
    generic :: fit=>fit_column_stream
    procedure :: predict_sparse=>theil_sen_predict_csr,predict_csc=>theil_sen_predict_csc
    generic :: predict=>predict_csc
    procedure :: score_dw=>theil_sen_score_dw,score_sv=>theil_sen_score_csr
    procedure :: score_dm=>theil_sen_score_column,score_sm=>theil_sen_score_csr_column
    procedure :: score_csc=>theil_sen_score_csc,score_csc_column=>theil_sen_score_csc_column
    generic :: score=>score_csc,score_csc_column
  end type
  type, extends(linear_regression) :: tweedie_regressor
    real(dp) :: power=0,power_=0,alpha=1,tol=1.e-4_dp
    integer :: max_iter=100,n_iter_=0
    character(12) :: link='auto',link_='identity'
    character(16)::solver='lbfgs'
    character(60)::optimization_message_=''
    logical :: converged_=.false.,warm_start=.false.
  contains
    procedure :: fit_dense=>tweedie_fit
    procedure :: fit_dense_weighted=>glm_fit_dw,fit_scalar_dw=>glm_fit_dws
    procedure :: fit_matrix=>glm_fit_dm,fit_scalar_dm=>glm_fit_dms
    procedure :: score_dw=>glm_score_dw,score_dm=>glm_score_dm
    procedure :: fit_sparse=>glm_fit_sv,fit_scalar_sv=>glm_fit_svs
    procedure :: fit_sparse_matrix=>glm_fit_sm,fit_scalar_sm=>glm_fit_sms
    procedure :: predict_sparse=>glm_predict_sparse,score_sv=>glm_score_sv,score_sm=>glm_score_sm
    procedure :: predict_dense=>glm_predict
    procedure :: score_dense=>glm_score
    procedure::glm_fit_csc,glm_fit_csc_scalar,glm_fit_csc_matrix,glm_fit_csc_matrix_scalar
    generic::fit=>glm_fit_csc,glm_fit_csc_scalar,glm_fit_csc_matrix,glm_fit_csc_matrix_scalar
    procedure::glm_predict_csc,glm_score_csc,glm_score_csc_matrix
    generic::predict=>glm_predict_csc
    generic::score=>glm_score_csc,glm_score_csc_matrix
    procedure::glm_score_dense_scalar,glm_score_dense_matrix_scalar,glm_score_csr_scalar,glm_score_csr_matrix_scalar
    procedure::glm_score_csc_scalar,glm_score_csc_matrix_scalar
    generic::score=>glm_score_dense_scalar,glm_score_dense_matrix_scalar,glm_score_csr_scalar,glm_score_csr_matrix_scalar, &
      glm_score_csc_scalar,glm_score_csc_matrix_scalar
  end type
  type, extends(tweedie_regressor) :: poisson_regressor
  contains
    procedure :: fit_dense=>poisson_fit
  end type
  type, extends(tweedie_regressor) :: gamma_regressor
  contains
    procedure :: fit_dense=>gamma_fit
  end type
  abstract interface
    logical function ransac_data_check(x,y)
      import dp
      real(dp),intent(in)::x(:,:),y(:,:)
    end function
    logical function ransac_model_check(model,x,y)
      import dp,linear_regression
      type(linear_regression),intent(in)::model
      real(dp),intent(in)::x(:,:),y(:,:)
    end function
    logical function ransac_estimator_check(model,x,y)
      import dp
      class(*),intent(in)::model
      real(dp),intent(in)::x(:,:),y(:,:)
    end function
    function ransac_loss_callback(y_true,y_pred)result(residual)
      import dp
      real(dp),intent(in)::y_true(:,:),y_pred(:,:)
      real(dp)::residual(size(y_true,1))
    end function
  end interface

contains
  subroutine check_positive_regression(self)
    class(linear_regression), intent(in) :: self
    if(.not.self%positive) return
    select type(self)
    type is(linear_regression)
    type is(ridge)
    class is(elastic_net)
    class default
      call require(.false.,'positive coefficients are unsupported for this regressor')
    end select
  end subroutine
  subroutine positive_data_check(x,y)
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp) :: limit
    call check_xy(x,size(y));call check_x(reshape(y,[size(y),1]))
    limit=sqrt(huge(1._dp))/(256*real(max(size(x,1),size(x,2)),dp))
    call require(maxval(abs(x))<=limit.and.maxval(abs(y))<=limit,'positive linear data exceeds working range')
  end subroutine
  real(dp) function positive_dot(a,b) result(value)
    real(dp), intent(in) :: a(:),b(:)
    real(dp) :: products(size(a))
    integer :: j
    do j=1,size(a)
      products(j)=ieee_product(a(j),b(j))
    end do
    value=ieee_total(products)
    call require(ieee_is_finite(value),'positive linear product exceeds working range')
  end function
  ! sklearn 1.6.1 linear_model/_passive_aggressive.py, _stochastic_gradient.py
  ! and _sgd_fast.pyx.tp. Retained BSD terms: LICENSES/scikit-learn-COPYING.
  function pa_settings(c,tol,max_iter,patience,average,shuffle,fit_intercept,random_state) result(options)
    real(dp), intent(in) :: c,tol
    integer, intent(in) :: max_iter,patience,average,random_state
    logical, intent(in) :: shuffle,fit_intercept
    type(pa_config) :: options
    call require(all(ieee_is_finite([c,tol])),'nonfinite passive-aggressive controls')
    call require(c>0,'passive-aggressive C must be positive')
    call require(tol>=0.or.tol== -1,'passive-aggressive tol must be nonnegative or -1')
    call require(max_iter>0.and.patience>0,'invalid passive-aggressive iteration controls')
    call require(average>=0,'passive-aggressive average must be nonnegative')
    call require(random_state>=0,'passive-aggressive random_state must be nonnegative')
    options%random_state=random_state
    options%c=c; options%tol=tol; options%max_iter=max_iter; options%n_iter_no_change=patience
    options%average=average; options%shuffle=shuffle; options%fit_intercept=fit_intercept
  end function

  function pa_validation_mask(n,early,fraction,seed,labels)result(mask)
    integer,intent(in)::n,seed
    logical,intent(in)::early
    real(dp),intent(in)::fraction
    integer,optional,intent(in)::labels(:)
    logical::mask(n)
    type(shuffle_split)::random
    type(stratified_shuffle_split)::stratified
    type(index_split),allocatable::folds(:)
    call require(ieee_is_finite(fraction),'nonfinite PA validation_fraction')
    call require(fraction>0.and.fraction<1,'PA validation_fraction must lie in (0,1)')
    mask=.false.
    if(.not.early)return
    if(present(labels))then
      stratified%n_splits=1;stratified%test_size=fraction;stratified%random_state=seed
      folds=stratified%split(labels)
    else
      random%n_splits=1;random%test_size=fraction;random%random_state=seed
      folds=random%split(n)
    end if
    mask(folds(1)%test)=.true.
  end function

  subroutine pa_run(x,y,options,weight_pos,weight_neg,coef,intercept,n_iter,converged,last_loss,sparse_x,saved,start_t,validation_mask)
    real(dp), intent(in) :: x(:,:),y(:),weight_pos,weight_neg
    type(pa_config), intent(in) :: options
    real(dp), intent(inout) :: coef(:),intercept
    real(dp),intent(out)::last_loss
    integer, intent(out) :: n_iter
    type(csr_matrix),optional,intent(in)::sparse_x
    type(pa_state),intent(inout)::saved
    logical,intent(in)::validation_mask(:)
    real(dp),intent(in)::start_t
    logical, intent(out) :: converged
    real(dp) :: current(size(coef)),average_coef(size(coef)),bias,average_bias,prediction,loss,update,norm
    real(dp) :: sumloss,best_loss,seen,average_count,average_a,average_b,mu,intercept_decay
    type(legacy_random_state)::rng
    integer(int64)::state
    integer::seed
    real(dp)::best_score,validation_score
    real(dp),allocatable::validation_prediction(:)
    integer,allocatable::validation_indices(:)
    integer :: order(size(y)),i,j,it,pick,tmp,stale,n,k,feature,previous_stale
    n=size(y);current=0;average_coef=0;bias=0;average_bias=0
    if(allocated(saved%standard))then
      if(options%average>0)then
        call require(saved%has_average,'PA cannot enable averaging without existing average buffers')
        current=saved%standard;average_coef=saved%average
        bias=saved%standard_bias;average_bias=saved%average_bias
      else
        current=coef;bias=intercept
      end if
    else
      saved%standard=spread(0._dp,1,size(coef));saved%has_average=options%average>0
      if(saved%has_average)saved%average=saved%standard
    end if
    if(options%early_stopping)then
      validation_indices=pack([(i,i=1,n)],validation_mask)
      allocate(validation_prediction(size(validation_indices)))
    end if
    best_score=ieee_value(0._dp,ieee_negative_inf)
    average_a=0;average_b=1;intercept_decay=1
    if(present(sparse_x))intercept_decay=.01_dp
    best_loss=huge(1._dp); stale=0; seen=start_t; converged=.false.; order=[(i,i=1,n)]
    call rng%seed(options%random_state)
    ! fit_binary draws its dataset seed before its shuffle seed. Regression
    ! draws the shuffle seed first. Both use a private scalar-seeded MT19937.
    if(options%classification)tmp=rng%integer_index(2147483646)
    seed=rng%integer_index(2147483647)-1
    do it=1,options%max_iter
      if(options%shuffle) then
        state=int(seed,int64)
        do j=1,n-1
          pick=j+modulo(pa_next_random(state),n-j+1)
          tmp=order(j);order(j)=order(pick);order(pick)=tmp
        end do
      end if
      sumloss=0
      do j=1,n
        i=order(j)
        if(validation_mask(i))cycle
        prediction=0;norm=0
        if(present(sparse_x))then
          do k=sparse_x%indptr(i),sparse_x%indptr(i+1)-1
            feature=sparse_x%indices(k)
            prediction=prediction+current(feature)*sparse_x%data(k)
          end do
          norm=pa_squared_norm(sparse_x%data(sparse_x%indptr(i):sparse_x%indptr(i+1)-1))
        else
          prediction=dot_product(current,x(i,:));norm=pa_squared_norm(x(i,:))
        end if
        prediction=prediction+bias
        if(options%classification) then
          loss=max(0._dp,1-y(i)*prediction)
        else
          loss=max(0._dp,abs(y(i)-prediction)-options%epsilon)
        end if
        if(.not.options%early_stopping)sumloss=sumloss+loss
        if(options%pa_two) then
          update=loss/(norm+0.5_dp/options%c)
        else
          ! sklearn PA-I skips zero-norm rows, including intercept/averaging.
          if(norm==0) cycle
          update=min(options%c,loss/norm)
        end if
        if(options%classification) then
          update=update*y(i)
        else
          if(y(i)-prediction<0) update=-update
        end if
        if(y(i)>0) then
          update=update*weight_pos
        else
          update=update*weight_neg
        end if
        if(update/=0)then
          if(present(sparse_x))then
            do k=sparse_x%indptr(i),sparse_x%indptr(i+1)-1
              feature=sparse_x%indices(k);current(feature)=current(feature)+update*sparse_x%data(k)
            end do
          else
            current=current+update*x(i,:)
          end if
        end if
        if(options%fit_intercept) bias=bias+update*intercept_decay
        if(options%average>0.and.seen>=options%average) then
          average_count=seen-options%average+1
          ! Source WeightVector.add_average: touch only stored entries, then
          ! combine the lazy accumulated standard vector once at finalization.
          if(present(sparse_x))then
            do k=sparse_x%indptr(i),sparse_x%indptr(i+1)-1
              feature=sparse_x%indices(k)
              average_coef(feature)=average_coef(feature)+average_a*sparse_x%data(k)*(-update)
            end do
          else
            average_coef=average_coef+average_a*x(i,:)*(-update)
          end if
          mu=1/average_count
          if(average_count>1)average_b=average_b/(1-mu)
          average_a=average_a+mu*average_b
          average_bias=average_bias+(bias-average_bias)/average_count
        end if
        seen=seen+1
      end do
      call require(all(ieee_is_finite(current)).and.ieee_is_finite(bias), &
        'passive-aggressive fit overflow; scale the inputs')
      if(options%early_stopping)then
        do j=1,size(validation_indices)
          i=validation_indices(j);prediction=0
          if(present(sparse_x))then
            do k=sparse_x%indptr(i),sparse_x%indptr(i+1)-1
              prediction=prediction+current(sparse_x%indices(k))*sparse_x%data(k)
            end do
          else
            prediction=dot_product(current,x(i,:))
          end if
          validation_prediction(j)=prediction+bias
        end do
        if(options%classification)then
          validation_score=sum(merge(1._dp,0._dp, &
            merge(1._dp,-1._dp,validation_prediction>0)==y(validation_indices)))/size(validation_indices)
        else
          validation_score=r2_score(y(validation_indices),validation_prediction)
        end if
        previous_stale=stale;stale=0
        if(.not.ieee_is_nan(validation_score))then
          if(options%tol>=0)then
            if(validation_score<best_score+options%tol)stale=previous_stale+1
          end if
          if(validation_score>best_score)best_score=validation_score
        end if
      else
        if(options%tol>=0) then
          if(sumloss>best_loss-options%tol*n) then
            stale=stale+1
          else
            stale=0
          end if
        end if
        best_loss=min(best_loss,sumloss)
      end if
      if(stale>=options%n_iter_no_change) then
        converged=.true.; exit
      end if
    end do
    n_iter=min(it,options%max_iter); last_loss=sumloss/n; coef=current; intercept=bias
    if(options%average>0)then
      saved%standard=current;saved%standard_bias=bias;saved%average_bias=average_bias
      ! Installed Source BLAS uses fused DAXPY, then DSCAL by a rounded
      ! reciprocal. Warm fits feed these published averages back into training.
      mu=1/average_b
      do k=1,size(current)
        saved%average(k)=ieee_fma(average_a,current(k),average_coef(k))*mu
      end do
      saved%public_average=real(options%average,dp)<=start_t-1+real(n_iter,dp)*n
      if(saved%public_average)then
        coef=saved%average;intercept=average_bias
      end if
    else if(saved%public_average)then
      saved%average=current
    else
      saved%standard=current
    end if
  end subroutine

  real(dp) function pa_squared_norm(values)result(value)
    real(dp),intent(in)::values(:)
    logical::halting(size(ieee_all)),raised(size(ieee_all)),exceptional
    integer::i
    value=0
    if(size(values)==0)return
    ! Most rows cannot overflow. For extreme finite rows, reproduce Source's
    ! raw-node sum (including infinity) without changing caller IEEE modes or
    ! flags. Do not replace it with a scaled finite norm: that changes PA steps.
    exceptional=maxval(abs(values))>sqrt(huge(1._dp)/(4*real(size(values),dp)))
    if(exceptional)then
      call ieee_get_flag(ieee_all,raised);call ieee_get_halting_mode(ieee_all,halting)
      call ieee_set_halting_mode(ieee_all,.false.)
    end if
    do i=1,size(values)
      value=value+values(i)*values(i)
    end do
    if(exceptional)then
      call ieee_set_flag(ieee_all,raised);call ieee_set_halting_mode(ieee_all,halting)
    end if
  end function

  integer function pa_next_random(state)result(value)
    ! sklearn utils/_random.pxd our_rand_r (BSD-3-Clause).
    integer(int64),intent(inout)::state
    if(state==0)state=1
    state=iand(ieor(state,ishft(state,13)),4294967295_int64)
    state=ieor(state,ishft(state,-17))
    state=iand(ieor(state,ishft(state,5)),4294967295_int64)
    value=int(iand(state,2147483647_int64))
  end function

  subroutine pa_regressor_fit(self,x,y)
    class(passive_aggressive_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call pa_regressor_train(self,x,y,.false.)
  end subroutine
  subroutine pa_regressor_partial(self,x,y)
    class(passive_aggressive_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call pa_regressor_train(self,x,y,.true.)
  end subroutine
  subroutine pa_regressor_partial_csr(self,x,y)
    class(passive_aggressive_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp)::empty(0,0)
    call pa_regressor_train(self,empty,y,.true.,x)
  end subroutine
  subroutine pa_regressor_train(self,x,y,incremental,sparse_x)
    class(passive_aggressive_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    logical,intent(in)::incremental
    type(csr_matrix),optional,intent(in)::sparse_x
    type(pa_config)::options
    integer::p
    real(dp)::start_t
    call require(.not.(incremental.and.self%early_stopping),'early_stopping must be false with PA partial_fit')
    call check_positive_regression(self)
    if(present(sparse_x))then
      call pa_check_csr(sparse_x,size(y));p=sparse_x%n_cols
    else
      call check_xy(x,size(y));p=size(x,2)
    end if
    call check_x(reshape(y,[size(y),1]))
    options=pa_settings(self%c,self%tol,self%max_iter,self%n_iter_no_change,self%average,self%shuffle,self%fit_intercept,self%random_state)
    call require(ieee_is_finite(self%epsilon),'nonfinite passive-aggressive epsilon')
    call require(self%epsilon>=0,'passive-aggressive epsilon must be nonnegative')
    call require(self%loss=='epsilon_insensitive'.or.self%loss=='squared_epsilon_insensitive', &
      'invalid passive-aggressive regression loss')
    options%epsilon=self%epsilon;options%pa_two=self%loss=='squared_epsilon_insensitive'
    options%early_stopping=self%early_stopping
    self%validation_mask_=pa_validation_mask(size(y),self%early_stopping,self%validation_fraction,self%random_state)
    if(.not.allocated(self%state_%standard))then
      self%state_=pa_state();self%coef_=spread(0._dp,1,p);self%intercept_=0;self%t_=1
    else if(.not.incremental.and..not.self%warm_start)then
      self%state_=pa_state();self%coef_=spread(0._dp,1,p);self%intercept_=0;self%t_=1
    else
      call require(p==self%n_features_in_,'PA partial_fit feature count mismatch')
      call require(size(self%coef_)==p,'PA public coefficient shape mismatch')
      if(.not.incremental)then
        self%t_=1
        if(self%average==0)call require(all(ieee_is_finite(self%coef_)).and.ieee_is_finite(self%intercept_), &
          'nonfinite PA warm regression initializer')
      end if
    end if
    if(incremental)then
      options%max_iter=1;options%tol=-1
    end if
    start_t=self%t_
    call pa_run(x,y,options,1._dp,1._dp,self%coef_,self%intercept_,self%n_iter_,self%converged_,self%loss_, &
      sparse_x,self%state_,start_t,self%validation_mask_)
    self%t_=start_t+real(self%n_iter_,dp)*size(y);self%rank_=0
    self%n_features_in_=p;self%n_targets_=1;self%matrix_target_=.false.
  end subroutine

  subroutine pa_classifier_fit(self,x,y,class_weight,sparse_x,incremental,classes)
    class(passive_aggressive_classifier), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp),optional,intent(in)::class_weight(:)
    type(csr_matrix),optional,intent(in)::sparse_x
    logical,optional,intent(in)::incremental
    integer,optional,intent(in)::classes(:)
    logical::partial,fresh,above
    integer,allocatable::declared(:)
    integer::p,old_public_bias
    real(dp)::start_t,old_standard_bias,old_average_bias,returned_bias
    type(legacy_random_state)::rng
    integer,allocatable::seeds(:)
    type(pa_config) :: options
    real(dp) :: target(size(y)),positive_weight,negative_weight
    real(dp), allocatable :: weights(:),initial_coef(:,:),initial_bias(:)
    integer :: k,heads,j,positive
    logical :: converged
    if(present(sparse_x))then
      call pa_check_csr(sparse_x,size(y));p=sparse_x%n_cols
    else
      call check_xy(x,size(y));p=size(x,2)
    end if
    options=pa_settings(self%c,self%tol,self%max_iter,self%n_iter_no_change,self%average,self%shuffle,self%fit_intercept,self%random_state)
    call require(self%loss=='hinge'.or.self%loss=='squared_hinge','invalid passive-aggressive classification loss')
    partial=.false.;if(present(incremental))partial=incremental
    call require(.not.(partial.and.self%early_stopping),'early_stopping must be false with PA partial_fit')
    options%early_stopping=self%early_stopping
    self%validation_mask_=pa_validation_mask(size(y),self%early_stopping,self%validation_fraction,self%random_state,y)
    fresh=.not.partial.or..not.allocated(self%states_)
    if(fresh)then
      if(partial)then
        call require(present(classes),'PA first partial_fit requires classes')
        self%classes_=unique_labels(classes)
        call require(.not.self%class_weight_balanced,'balanced PA class weights require fit or explicit weights')
      else
        self%classes_=unique_labels(y)
      end if
    else
      call require(p==self%n_features_in_,'PA partial_fit feature count mismatch')
      if(present(classes))then
        declared=unique_labels(classes)
        call require(size(declared)==size(self%classes_),'PA partial_fit classes changed')
        call require(all(declared==self%classes_),'PA partial_fit classes changed')
      end if
    end if
    do j=1,size(y)
      call require(any(self%classes_==y(j)),'PA target is outside declared classes')
    end do
    k=size(self%classes_)
    call require(k>=2,'passive-aggressive classification requires at least two classes')
    heads=k; if(k==2) heads=1
    if(fresh)then
      if(.not.partial.and.self%warm_start.and.allocated(self%coef_))then
        call require(all(shape(self%coef_)==[heads,p]),'PA warm classifier coefficient shape mismatch')
        call require(allocated(self%intercept_),'PA warm classifier intercept is unallocated')
        call require(size(self%intercept_)==heads,'PA warm classifier intercept shape mismatch')
        call require(all(ieee_is_finite(self%coef_)).and.all(ieee_is_finite(self%intercept_)), &
          'nonfinite PA warm classifier initializer')
        initial_coef=self%coef_;initial_bias=self%intercept_
      end if
      if(allocated(self%states_))deallocate(self%states_)
      allocate(self%states_(heads));self%bias_public_=0;self%bias_standard_average_=.false.;self%t_=1
      self%coef_=spread(spread(0._dp,1,heads),2,p);self%intercept_=spread(0._dp,1,heads)
      if(allocated(initial_coef))then
        self%coef_=initial_coef;self%intercept_=initial_bias
        do j=1,heads
          self%states_(j)%standard=initial_coef(j,:);self%states_(j)%standard_bias=initial_bias(j)
          self%states_(j)%has_average=self%average>0
          if(self%average>0)self%states_(j)%average=spread(0._dp,1,p)
        end do
      end if
    else
      call require(all(shape(self%coef_)==[heads,p]).and.size(self%intercept_)==heads,'PA public parameter shape mismatch')
    end if
    self%n_iter_per_class_=spread(0,1,heads);self%loss_=spread(0._dp,1,heads)
    options%classification=.true.; options%pa_two=self%loss=='squared_hinge'
    weights=spread(1._dp,1,k)
    if(present(class_weight))then
      call require(.not.self%class_weight_balanced,'choose balanced or explicit passive-aggressive class weights')
      call require(size(class_weight)==k,'passive-aggressive class weight count mismatch')
      call require(all(ieee_is_finite(class_weight)),'nonfinite passive-aggressive class weights')
      weights=class_weight
    else if(self%class_weight_balanced) then
      do j=1,k
        call require(count(y==self%classes_(j))>0,'balanced PA weights require every declared class in the batch')
        weights(j)=real(size(y),dp)/(real(k,dp)*count(y==self%classes_(j)))
      end do
    end if
    allocate(seeds(heads));seeds=self%random_state
    if(k>2)then
      call rng%seed(self%random_state)
      do j=1,heads
        seeds(j)=rng%integer_index(2147483647)-1
      end do
    end if
    if(partial)then
      options%max_iter=1;options%tol=-1
    end if
    start_t=self%t_;old_public_bias=self%bias_public_
    self%n_features_in_=p
    self%converged_=.true.
    do j=1,heads
      positive=j; if(k==2) positive=2
      target=merge(1._dp,-1._dp,y==self%classes_(positive))
      positive_weight=weights(positive); negative_weight=1
      if(k==2) negative_weight=weights(1)
      options%random_state=seeds(j)
      old_standard_bias=self%states_(j)%standard_bias;old_average_bias=self%states_(j)%average_bias
      if(self%average>0.and.self%bias_standard_average_)self%states_(j)%standard_bias=old_average_bias
      call pa_run(x,target,options,positive_weight,negative_weight,self%coef_(j,:),self%intercept_(j), &
        self%n_iter_per_class_(j),converged,self%loss_(j),sparse_x,self%states_(j),start_t,self%validation_mask_)
      returned_bias=self%intercept_(j)
      if(self%average>0)returned_bias=self%states_(j)%standard_bias
      self%states_(j)%standard_bias=old_standard_bias
      if(self%average==0)self%states_(j)%average_bias=old_average_bias
      if(k==2)then
        above=self%average>0.and.real(self%average,dp)<=start_t-1+real(self%n_iter_per_class_(j),dp)*size(y)
        if(self%average>0.and..not.above)self%states_(j)%standard_bias=returned_bias
      else
        ! Source writes returned scalar intercepts through the previous public
        ! intercept array before selecting standard or averaged publication.
        if(old_public_bias==0)self%states_(j)%standard_bias=returned_bias
        if(old_public_bias==1)self%states_(j)%average_bias=returned_bias
      end if
      self%converged_=self%converged_.and.converged
    end do
    self%n_iter_=maxval(self%n_iter_per_class_);self%t_=start_t+real(self%n_iter_,dp)*size(y)
    above=self%average>0.and.real(self%average,dp)<=self%t_-1
    if(self%average>0)then
      if(k==2)then
        self%bias_public_=merge(1,0,above);self%bias_standard_average_=.false.
      else if(above)then
        self%bias_public_=1
      else
        self%bias_standard_average_=old_public_bias==1;self%bias_public_=old_public_bias
      end if
      do j=1,heads
        self%states_(j)%public_average=above
        if(above)then
          self%coef_(j,:)=self%states_(j)%average
        else
          self%coef_(j,:)=self%states_(j)%standard
        end if
        if(self%bias_public_==1)then
          self%intercept_(j)=self%states_(j)%average_bias
        else
          self%intercept_(j)=self%states_(j)%standard_bias
        end if
      end do
    else if(k==2)then
      self%bias_public_=2
    end if
  end subroutine

  subroutine pa_classifier_partial(self,x,y,classes,class_weight)
    class(passive_aggressive_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::class_weight(:)
    call pa_classifier_fit(self,x,y,class_weight,incremental=.true.,classes=classes)
  end subroutine
  subroutine pa_classifier_partial_csr(self,x,y,classes,class_weight)
    class(passive_aggressive_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::class_weight(:)
    real(dp)::empty(0,0)
    call pa_classifier_fit(self,empty,y,class_weight,x,.true.,classes)
  end subroutine

  subroutine pa_check_csr(x,n)
    type(csr_matrix),intent(in)::x
    integer,optional,intent(in)::n
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'passive-aggressive CSR input must be nonempty')
    call require(all(ieee_is_finite(x%data)),'nonfinite passive-aggressive CSR data')
    if(present(n))call require(x%n_rows==n,'passive-aggressive CSR target count mismatch')
  end subroutine
  subroutine pa_classifier_fit_csr(self,x,y,class_weight)
    class(passive_aggressive_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::class_weight(:)
    real(dp)::empty(0,0)
    call pa_classifier_fit(self,empty,y,class_weight,x)
  end subroutine
  subroutine pa_regressor_fit_csr(self,x,y,sample_weight)
    class(passive_aggressive_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp)::empty(0,0)
    call require(.not.present(sample_weight),'passive-aggressive fit does not accept sample weights')
    call pa_regressor_train(self,empty,y,.false.,x)
  end subroutine
  function pa_regressor_predict_csr(self,x)result(y)
    class(passive_aggressive_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    real(dp),allocatable::z(:,:)
    call require(allocated(self%coef_),'passive-aggressive regressor is not fitted')
    call pa_check_csr(x)
    call require(x%n_cols==size(self%coef_),'passive-aggressive query feature count mismatch')
    z=x%matmul(reshape(self%coef_,[size(self%coef_),1]));y=z(:,1)+self%intercept_
  end function
  real(dp) function pa_regressor_score_csr(self,x,y,sample_weight)result(value)
    class(passive_aggressive_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  function pa_classifier_decision_csr(self,x)result(z)
    class(passive_aggressive_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::z(:,:)
    call require(allocated(self%coef_),'passive-aggressive classifier is not fitted')
    call pa_check_csr(x)
    call require(x%n_cols==size(self%coef_,2),'passive-aggressive query feature count mismatch')
    z=x%matmul(transpose(self%coef_))+spread(self%intercept_,1,x%n_rows)
  end function
  function pa_classifier_predict_csr(self,x)result(y)
    class(passive_aggressive_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::y(x%n_rows),i
    real(dp),allocatable::z(:,:)
    z=self%decision_function(x)
    if(size(self%classes_)==2)then
      y=merge(self%classes_(2),self%classes_(1),z(:,1)>0)
    else
      do i=1,x%n_rows
        y(i)=self%classes_(maxloc(z(i,:),dim=1))
      end do
    end if
  end function
  real(dp) function pa_classifier_score_csr(self,x,y,sample_weight)result(value)
    class(passive_aggressive_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function

  function pa_classifier_decision(self,x) result(z)
    class(passive_aggressive_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call require(allocated(self%coef_),'passive-aggressive classifier is not fitted')
    call check_xy(transpose(x),size(self%coef_,2))
    z=matmul(x,transpose(self%coef_))+spread(self%intercept_,1,size(x,1))
  end function

  function pa_classifier_predict(self,x) result(y)
    class(passive_aggressive_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: y(size(x,1)),i
    real(dp), allocatable :: z(:,:)
    z=self%decision_function(x)
    if(size(self%classes_)==2) then
      y=merge(self%classes_(2),self%classes_(1),z(:,1)>0)
    else
      do i=1,size(y)
        y(i)=self%classes_(maxloc(z(i,:),dim=1))
      end do
    end if
  end function

  real(dp) function pa_classifier_score(self,x,y) result(value)
    class(passive_aggressive_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    value=accuracy_score(y,self%predict(x))
  end function

  ! sklearn 1.6.1 linear_model/_theil_sen.py, BSD-3-Clause.
  ! See LICENSES/scikit-learn-COPYING and THIRD_PARTY_NOTICES.md.
  subroutine theil_sen_fit(self,x,y)
    class(theil_sen_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    type(legacy_random_state)::rng
    call rng%seed(self%random_state)
    call theil_sen_fit_core(self,x,y,rng)
  end subroutine

  subroutine theil_sen_fit_stream(self,x,y,random_state)
    class(theil_sen_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    type(legacy_random_state),intent(inout)::random_state
    call theil_sen_fit_core(self,x,y,random_state)
  end subroutine

  subroutine theil_sen_fit_core(self,x,y,rng)
    class(theil_sen_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    type(legacy_random_state),intent(inout)::rng
    real(dp), allocatable :: weights(:,:),center(:)
    real(dp) :: combinations
    integer :: n,p,q,m,i,j,h,pick,tmp,first
    integer, allocatable :: subset(:),pool(:)
    call check_positive_regression(self)
    call check_xy(x,size(y)); call check_x(reshape(y,[size(y),1]))
    call require(ieee_is_finite(self%tol),'nonfinite TheilSen tolerance')
    call require(self%tol>0.and.self%max_iter>0,'invalid TheilSen iteration controls')
    call require(self%max_subpopulation>0,'TheilSen max_subpopulation must be positive')
    call require(self%n_subsamples>=0,'invalid TheilSen n_subsamples')
    n=size(x,1); p=size(x,2); q=p+merge(1,0,self%fit_intercept); m=self%n_subsamples
    if(m==0) then
      m=min(q,n)
    else
      call require(m<=n,'TheilSen n_subsamples exceeds sample count')
      if(n>=p) then
        call require(m>=q,'TheilSen n_subsamples is smaller than design dimension')
      else
        call require(m==n,'underdetermined TheilSen requires all samples')
      end if
    end if
    self%n_features_in_=p;self%n_targets_=1
    self%n_subsamples_=m
    self%breakdown_=1-(0.5_dp**(1._dp/m)*(n-m+1)+m-1)/n
    ! Bound the binomial count before integer conversion to avoid overflow.
    combinations=1
    do j=1,min(m,n-m)
      combinations=combinations*real(n-min(m,n-m)+j,dp)/j
      if(combinations>real(self%max_subpopulation,dp)+0.5_dp) exit
    end do
    self%exhaustive_=combinations<=real(self%max_subpopulation,dp)+0.5_dp
    self%n_subpopulation_=self%max_subpopulation
    if(self%exhaustive_) self%n_subpopulation_=max(1,nint(combinations))
    if(allocated(self%subsets_)) deallocate(self%subsets_)
    allocate(self%subsets_(self%n_subpopulation_,m),subset(m),pool(n))
    if(self%exhaustive_) then
      subset=[(i,i=1,m)]
      do i=1,self%n_subpopulation_
        self%subsets_(i,:)=subset
        if(i==self%n_subpopulation_) exit
        j=m
        do while(j>0)
          if(subset(j)<n-m+j) exit
          j=j-1
        end do
        call require(j>0,'TheilSen combination enumeration failed')
        subset(j)=subset(j)+1
        do h=j+1,m
          subset(h)=subset(h-1)+1
        end do
      end do
    else
      do i=1,self%n_subpopulation_
        pool=[(j,j=1,n)]
        ! RandomState.choice(replace=False) shuffles the complete population.
        ! Retain draws for the discarded tail to match subsequent subsets/state.
        do j=n,2,-1
          pick=rng%integer_index(j)
          tmp=pool(j); pool(j)=pool(pick); pool(pick)=tmp
        end do
        self%subsets_(i,:)=pool(:m)
      end do
    end if
    call theil_lstsq(x,y,self%subsets_,self%fit_intercept,weights)
    allocate(center(q));first=merge(2,1,self%fit_intercept)
    call theil_spatial_median(weights,self%max_iter,self%tol,center,self%n_iter_,self%converged_)
    self%intercept_=0; self%coef_=center(first:); self%rank_=0
    if(self%fit_intercept) self%intercept_=center(1)
  end subroutine

  function theil_sen_predict(self,x)result(y)
    class(theil_sen_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp)::y(size(x,1))
    call check_positive_regression(self)
    call require(.not.self%matrix_target_,'matrix-target TheilSen prediction is unavailable')
    call require(allocated(self%coef_),'TheilSen estimator is not fitted')
    call check_xy(transpose(x),size(self%coef_))
    y=numpy_matvec(x,self%coef_,c_order=.true.)+self%intercept_
  end function

  ! sklearn 1.6.1 validate_data(column_or_1d), LinearModel prediction and
  ! RegressorMixin.score contracts (BSD-3-Clause); typed adapters are MIT.
  subroutine theil_sen_fit_column(self,x,y,sample_weight)
    class(theil_sen_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(.not.present(sample_weight),'TheilSen fit does not accept sample_weight')
    call require(size(y,2)==1,'TheilSen fit requires one target column')
    call self%fit(x,y(:,1))
  end subroutine

  subroutine theil_sen_fit_column_stream(self,x,y,random_state)
    class(theil_sen_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    type(legacy_random_state),intent(inout)::random_state
    call require(size(y,2)==1,'TheilSen fit requires one target column')
    call self%fit(x,y(:,1),random_state=random_state)
  end subroutine

  function theil_sen_predict_csr(self,x)result(y)
    class(theil_sen_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    type(csr_matrix)::active
    real(dp),allocatable::pred(:,:)
    call check_positive_regression(self)
    call require(allocated(self%coef_),'TheilSen estimator is not fitted')
    call require(x%n_rows>0.and.x%n_cols==size(self%coef_),'TheilSen query shape differs')
    active=csr_active_prefix(x)
    call require(all(ieee_is_finite(x%data)),'TheilSen query data must be finite')
    pred=active%matmul(reshape(self%coef_,[size(self%coef_),1]))
    y=pred(:,1)+self%intercept_
  end function

  function theil_sen_predict_csc(self,x)result(y)
    class(theil_sen_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    ! Conversion preserves column traversal and duplicate order within each row.
    ! It neither merges duplicate entries nor forms a dense query matrix.
    call check_positive_regression(self)
    call require(allocated(self%coef_),'TheilSen estimator is not fitted')
    call x%validate()
    call require(all(ieee_is_finite(x%data)),'TheilSen query data must be finite')
    y=self%predict(csr_from_csc(x))
  end function

  real(dp)function theil_sen_score_dw(self,x,y,sample_weight)result(value)
    class(theil_sen_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function

  real(dp)function theil_sen_score_csr(self,x,y,sample_weight)result(value)
    class(theil_sen_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function

  real(dp)function theil_sen_score_csc(self,x,y,sample_weight)result(value)
    class(theil_sen_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function

  real(dp)function theil_sen_score_column(self,x,y,sample_weight)result(value)
    class(theil_sen_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'TheilSen score requires one target column')
    value=r2_score(y(:,1),self%predict(x),sample_weight=sample_weight)
  end function

  real(dp)function theil_sen_score_csr_column(self,x,y,sample_weight)result(value)
    class(theil_sen_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'TheilSen score requires one target column')
    value=r2_score(y(:,1),self%predict(x),sample_weight=sample_weight)
  end function

  real(dp)function theil_sen_score_csc_column(self,x,y,sample_weight)result(value)
    class(theil_sen_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'TheilSen score requires one target column')
    value=r2_score(y(:,1),self%predict(x),sample_weight=sample_weight)
  end function

  ! sklearn 1.6.1 _huber.py, _ransac.py and _glm/glm.py are the references
  ! for these objectives and estimator contracts. See THIRD_PARTY_NOTICES.md.
  subroutine huber_fit(self,x,y)
    class(huber_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call huber_fit_common(self,y,dense=x)
  end subroutine
  subroutine huber_fit_dw(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    call huber_fit_common(self,y,sample_weight,dense=x)
  end subroutine
  subroutine huber_fit_dws(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight
    call huber_fit_common(self,y,spread(sample_weight,1,size(y)),dense=x)
  end subroutine
  subroutine huber_fit_sv(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call huber_fit_common(self,y,sample_weight,sparse=x)
  end subroutine
  subroutine huber_fit_svs(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    call huber_fit_common(self,y,spread(sample_weight,1,size(y)),sparse=x)
  end subroutine
  subroutine huber_fit_dm(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'Huber requires one target column')
    call huber_fit_common(self,y(:,1),sample_weight,dense=x)
  end subroutine
  subroutine huber_fit_dms(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:),sample_weight
    call require(size(y,2)==1,'Huber requires one target column')
    call huber_fit_common(self,y(:,1),spread(sample_weight,1,size(y,1)),dense=x)
  end subroutine
  subroutine huber_fit_sm(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'Huber requires one target column')
    call huber_fit_common(self,y(:,1),sample_weight,sparse=x)
  end subroutine
  subroutine huber_fit_sms(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call require(size(y,2)==1,'Huber requires one target column')
    call huber_fit_common(self,y(:,1),spread(sample_weight,1,size(y,1)),sparse=x)
  end subroutine
  subroutine huber_fit_csc(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call huber_fit_common(self,y,sample_weight,sparse=csr_from_csc(x))
  end subroutine
  subroutine huber_fit_csc_scalar(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    call huber_fit_common(self,y,spread(sample_weight,1,size(y)),sparse=csr_from_csc(x))
  end subroutine
  subroutine huber_fit_csc_matrix(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'Huber requires one target column')
    call huber_fit_common(self,y(:,1),sample_weight,sparse=csr_from_csc(x))
  end subroutine
  subroutine huber_fit_csc_matrix_scalar(self,x,y,sample_weight)
    class(huber_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call require(size(y,2)==1,'Huber requires one target column')
    call huber_fit_common(self,y(:,1),spread(sample_weight,1,size(y,1)),sparse=csr_from_csc(x))
  end subroutine
  function huber_predict_csc(self,x)result(y)
    class(huber_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call x%validate();call require(all(ieee_is_finite(x%data)),'Huber CSC query data must be finite')
    y=self%predict(csr_from_csc(x))
    call ieee_set_status(status)
  end function
  real(dp)function huber_score_csc(self,x,y,sample_weight)result(value)
    class(huber_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
    call ieee_set_status(status)
  end function
  real(dp)function huber_score_csc_matrix(self,x,y,sample_weight)result(value)
    class(huber_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'Huber score requires one target column')
    value=self%huber_score_csc(x,y(:,1),sample_weight)
  end function
  ! Internal bagging adapter: NumPy advanced column indexing produces an
  ! F-contiguous dense design, which changes BLAS reduction order.
  subroutine fit_huber_column_subset(self,x,y,sample_weight)
    type(huber_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    call huber_fit_common(self,y,sample_weight,dense=x,dense_fortran=.true.)
  end subroutine
  subroutine huber_fit_common(self,y,sample_weight,dense,sparse,dense_fortran)
    class(huber_regressor),intent(inout)::self
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    logical,optional,intent(in)::dense_fortran
    real(dp),allocatable::point(:),weight(:),pred(:,:)
    integer::p,q
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call check_positive_regression(self)
    p=0;if(present(dense))p=size(dense,2)
    if(present(sparse))p=sparse%n_cols
    if(self%warm_start.and.allocated(self%coef_))then
      ! Source always includes the previous intercept in a warm initial point,
      ! even when the public fit_intercept flag is false.
      point=[self%coef_,self%intercept_,self%scale_]
    else
      q=p+1;if(self%fit_intercept)q=q+1
      allocate(point(q));point=0;point(q)=1
    end if
    allocate(weight(size(y)));weight=1
    if(present(sample_weight))then
      call require(size(sample_weight)==size(y),'Huber sample_weight length mismatch');weight=sample_weight
    end if
    call huber_solve(y,self%epsilon,self%alpha,self%tol,self%max_iter,point,weight,self%n_iter_, &
      self%loss_,self%converged_,self%optimization_message_,dense,sparse,dense_fortran)
    self%coef_=point(:p);self%scale_=point(size(point));self%intercept_=0
    if(self%fit_intercept)self%intercept_=point(size(point)-1)
    self%n_features_in_=p;self%n_targets_=1;self%matrix_target_=.false.;self%rank_=0
    if(present(dense))then
      self%outliers_=abs(y-matmul(dense,self%coef_)-self%intercept_)>self%epsilon*self%scale_
    else
      pred=sparse%matmul(reshape(self%coef_,[p,1]))
      self%outliers_=abs(y-pred(:,1)-self%intercept_)>self%epsilon*self%scale_
    end if
    call ieee_set_status(status)
  end subroutine
  function huber_predict_sparse(self,x)result(y)
    class(huber_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    real(dp),allocatable::pred(:,:)
    call require(allocated(self%coef_),'HuberRegressor is not fitted')
    call x%validate();call require(x%n_rows>0.and.x%n_cols==size(self%coef_),'Huber query shape differs')
    call require(all(ieee_is_finite(x%data)),'Huber query data must be finite')
    pred=x%matmul(reshape(self%coef_,[size(self%coef_),1]));y=pred(:,1)+self%intercept_
  end function
  real(dp)function huber_score_dw(self,x,y,sample_weight)result(value)
    class(huber_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function huber_score_sv(self,x,y,sample_weight)result(value)
    class(huber_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function huber_score_dm(self,x,y,sample_weight)result(value)
    class(huber_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'Huber score requires one target column')
    value=r2_score(y(:,1),self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function huber_score_sm(self,x,y,sample_weight)result(value)
    class(huber_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'Huber score requires one target column')
    value=r2_score(y(:,1),self%predict(x),sample_weight=sample_weight)
  end function
  real(dp) function sample_median(values) result(median)
    real(dp), intent(in) :: values(:)
    integer :: order(size(values)),n
    n=size(values); order=argsort(values)
    median=0.5_dp*(values(order((n+1)/2))+values(order(n/2+1)))
  end function
  subroutine ransac_set_min_integer(self,value)
    class(ransac_regressor),intent(inout)::self
    integer,intent(in)::value
    self%min_samples=value;self%explicit_min_samples_=.true.;self%fractional_min_samples_=.false.
  end subroutine
  subroutine ransac_set_min_fraction(self,value)
    class(ransac_regressor),intent(inout)::self
    real(dp),intent(in)::value
    self%min_samples=0;self%explicit_min_samples_=.true.;self%fractional_min_samples_=.true.
    self%min_samples_fraction_=value
  end subroutine
  subroutine ransac_clear_min(self)
    class(ransac_regressor),intent(inout)::self
    self%min_samples=0;self%explicit_min_samples_=.false.;self%fractional_min_samples_=.false.
  end subroutine
  recursive subroutine ransac_fit(self,x,y)
    class(ransac_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call ransac_fit_common(self,reshape(y,[size(y),1]),.false.,dense=x)
  end subroutine
  recursive subroutine ransac_fit_dw(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    call ransac_fit_common(self,reshape(y,[size(y),1]),.false.,sample_weight,dense=x)
  end subroutine
  recursive subroutine ransac_fit_dws(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight
    call ransac_fit_common(self,reshape(y,[size(y),1]),.false.,spread(sample_weight,1,size(y)),dense=x)
  end subroutine
  recursive subroutine ransac_fit_sv(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ransac_fit_common(self,reshape(y,[size(y),1]),.false.,sample_weight,sparse=x)
  end subroutine
  recursive subroutine ransac_fit_svs(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    call ransac_fit_common(self,reshape(y,[size(y),1]),.false.,spread(sample_weight,1,size(y)),sparse=x)
  end subroutine
  recursive subroutine ransac_fit_dm(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ransac_fit_common(self,y,.true.,sample_weight,dense=x)
  end subroutine
  recursive subroutine ransac_fit_dms(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:),sample_weight
    call ransac_fit_common(self,y,.true.,spread(sample_weight,1,size(y,1)),dense=x)
  end subroutine
  recursive subroutine ransac_fit_sm(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ransac_fit_common(self,y,.true.,sample_weight,sparse=x)
  end subroutine
  recursive subroutine ransac_fit_sms(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call ransac_fit_common(self,y,.true.,spread(sample_weight,1,size(y,1)),sparse=x)
  end subroutine
  recursive subroutine ransac_fit_csc(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ransac_fit_common(self,reshape(y,[size(y),1]),.false.,sample_weight,sparse=csr_from_csc(x))
  end subroutine
  recursive subroutine ransac_fit_csc_scalar(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    call ransac_fit_common(self,reshape(y,[size(y),1]),.false.,spread(sample_weight,1,size(y)),sparse=csr_from_csc(x))
  end subroutine
  recursive subroutine ransac_fit_csc_matrix(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ransac_fit_common(self,y,.true.,sample_weight,sparse=csr_from_csc(x))
  end subroutine
  recursive subroutine ransac_fit_csc_matrix_scalar(self,x,y,sample_weight)
    class(ransac_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call ransac_fit_common(self,y,.true.,spread(sample_weight,1,size(y,1)),sparse=csr_from_csc(x))
  end subroutine
  recursive subroutine ransac_validate_csc_query(self,x)
    class(ransac_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    call x%validate()
    ! Converting CSC to CSR discards unused capacity. Direct linear bases
    ! inspect that capacity at query time, unlike the outer RANSAC fit check.
    if(allocated(self%base_estimator_))then
      select type(model=>self%base_estimator_)
      type is(ransac_regressor)
        call ransac_validate_csc_query(model,x)
      type is(kernel_ridge)
        call require(all(ieee_is_finite(x%data)),'KernelRidge CSC query data must be finite')
      type is(linear_svr)
        call require(all(ieee_is_finite(x%data)),'LinearSVR CSC query data must be finite')
      type is(quantile_regressor)
        call require(all(ieee_is_finite(x%data)),'QuantileRegressor CSC query data must be finite')
      class is(elastic_net)
        ! Coordinate estimators convert query storage to CSR before validation.
        continue
      class is(linear_regression)
        call require(all(ieee_is_finite(x%data)),'linear RANSAC base CSC query data must be finite')
      end select
    else
      call require(all(ieee_is_finite(x%data)),'LinearRegression CSC query data must be finite')
    endif
  end subroutine
  recursive function ransac_predict_csc(self,x)result(y)
    class(ransac_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call ransac_validate_csc_query(self,x)
    y=self%predict(csr_from_csc(x));call ieee_set_status(status)
  end function
  recursive function ransac_predict_csc_matrix(self,x)result(y)
    class(ransac_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call ransac_validate_csc_query(self,x)
    y=self%predict_matrix(csr_from_csc(x));call ieee_set_status(status)
  end function
  recursive real(dp)function ransac_score_csc(self,x,y,sample_weight)result(value)
    class(ransac_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call ransac_validate_csc_query(self,x)
    value=self%score(csr_from_csc(x),y,sample_weight);call ieee_set_status(status)
  end function
  recursive real(dp)function ransac_score_csc_matrix(self,x,y,sample_weight)result(value)
    class(ransac_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call ransac_validate_csc_query(self,x)
    value=self%score(csr_from_csc(x),y,sample_weight);call ieee_set_status(status)
  end function
  recursive function ransac_csr_rows(x,rows)result(subset)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::rows(:)
    type(csr_matrix)::subset
    integer::i,k,first,last,total
    subset%n_rows=size(rows);subset%n_cols=x%n_cols
    allocate(subset%indptr(size(rows)+1));subset%indptr(1)=1;total=0
    do i=1,size(rows)
      total=total+x%indptr(rows(i)+1)-x%indptr(rows(i));subset%indptr(i+1)=total+1
    end do
    allocate(subset%indices(total),subset%data(total));k=1
    do i=1,size(rows)
      first=x%indptr(rows(i));last=x%indptr(rows(i)+1)-1
      subset%indices(k:k+last-first)=x%indices(first:last)
      subset%data(k:k+last-first)=x%data(first:last);k=k+last-first+1
    end do
  end function
  recursive integer function regressor_prediction_rank(model)result(rank)
    class(*),intent(in)::model
    rank=0
    select type(model)
    type is(ridge)
      rank=1;if(model%n_targets_>1)rank=2
    class is(elastic_net)
      rank=1;if(model%n_targets_>1)rank=2
    class is(random_forest_regressor)
      rank=1;if(model%n_outputs_>1)rank=2
    class is(decision_tree_regressor)
      rank=1;if(model%n_outputs_>1)rank=2
    type is(kneighbors_regressor)
      rank=1;if(model%matrix_target_)rank=2
    type is(radius_neighbors_regressor)
      rank=1;if(model%matrix_target_)rank=2
    type is(kernel_ridge)
      rank=1;if(model%matrix_target_)rank=2
    type is(dummy_regressor)
      rank=1;if(model%n_outputs_>1)rank=2
    type is(svr);rank=1
    type is(nu_svr);rank=1
    type is(linear_svr);rank=1
    type is(quantile_regressor);rank=1
    type is(bayesian_ridge);rank=1
    type is(ard_regression);rank=1
    class is(tweedie_regressor);rank=1
    type is(ransac_regressor)
      rank=1
      if(allocated(model%base_estimator_))then
        rank=regressor_prediction_rank(model%base_estimator_)
      else
        if(model%matrix_target_)rank=2
      endif
    class is(dense_transformer)
      rank=model%bridge_prediction_rank()
    class is(linear_regression)
      rank=1;if(model%matrix_target_)rank=2
    end select
  end function
  subroutine ransac_clear_linear_state(model)
    class(ransac_regressor),intent(inout)::model
    if(allocated(model%coef_))deallocate(model%coef_)
    if(allocated(model%coef_matrix_))deallocate(model%coef_matrix_)
    if(allocated(model%intercepts_))deallocate(model%intercepts_)
    if(allocated(model%singular_))deallocate(model%singular_)
    if(allocated(model%lsqr_iterations_))deallocate(model%lsqr_iterations_)
    if(allocated(model%lsqr_stop_code_))deallocate(model%lsqr_stop_code_)
    model%intercept_=0;model%rank_=0;model%n_features_in_=0;model%n_targets_=0
    model%matrix_target_=.false.;model%least_squares_solver_=''
  end subroutine
  recursive subroutine reset_ransac_fit(model)
    class(*),intent(inout)::model
    select type(model)
    type is(ransac_regressor)
      if(allocated(model%base_estimator_))deallocate(model%base_estimator_)
      if(allocated(model%inlier_mask_))deallocate(model%inlier_mask_)
      model%estimator_=linear_regression()
      call ransac_clear_linear_state(model)
      model%n_trials_=0;model%n_skips_no_inliers_=0;model%n_skips_invalid_data_=0;model%n_skips_invalid_model_=0
      model%min_samples_=0;model%residual_threshold_=0;model%skips_exceeded_=.false.
    end select
  end subroutine
  subroutine ransac_copy_coordinate_options(source,target)
    class(elastic_net),intent(in)::source
    class(elastic_net),intent(inout)::target
    target%alpha=source%alpha;target%l1_ratio=source%l1_ratio;target%tol=source%tol
    target%max_iter=source%max_iter;target%positive=source%positive
    target%fit_intercept=source%fit_intercept;target%warm_start=source%warm_start
    target%selection=source%selection;target%random_state=source%random_state
    target%precompute_mode=source%precompute_mode
  end subroutine
  recursive subroutine ransac_clone_base(prototype,model)
    class(*),intent(in)::prototype
    class(*),allocatable,intent(out)::model
    type(linear_regression)::ols
    type(ridge)::fresh
    type(bayesian_ridge)::bayes
    type(ard_regression)::ard
    type(huber_regressor)::huber
    type(theil_sen_regressor)::theil
    type(quantile_regressor)::quantile
    type(kneighbors_regressor)::knn
    type(radius_neighbors_regressor)::radius
    type(kernel_ridge)::kernel_model
    type(dummy_regressor)::dummy
    select type(prototype)
    type is(linear_regression)
      ols%fit_intercept=prototype%fit_intercept;ols%positive=prototype%positive;allocate(model,source=ols)
    type is(ridge)
      fresh%fit_intercept=prototype%fit_intercept;fresh%positive=prototype%positive;fresh%alpha=prototype%alpha
      fresh%solver=prototype%solver;fresh%tol=prototype%tol;fresh%max_iter=prototype%max_iter;fresh%random_state=prototype%random_state
      if(allocated(prototype%alpha_per_target))fresh%alpha_per_target=prototype%alpha_per_target
      allocate(model,source=fresh)
    class is(elastic_net)
      select type(prototype)
      type is(elastic_net);allocate(model,source=elastic_net())
      type is(lasso);allocate(model,source=lasso())
      class default;call require(.false.,'RANSAC direct coordinate base requires ElasticNet or Lasso')
      end select
      select type(model)
      class is(elastic_net);call ransac_copy_coordinate_options(prototype,model)
      end select
    type is(bayesian_ridge)
      bayes%fit_intercept=prototype%fit_intercept;bayes%positive=prototype%positive
      bayes%max_iter=prototype%max_iter;bayes%tol=prototype%tol
      bayes%alpha_1=prototype%alpha_1;bayes%alpha_2=prototype%alpha_2
      bayes%lambda_1=prototype%lambda_1;bayes%lambda_2=prototype%lambda_2
      bayes%alpha_init=prototype%alpha_init;bayes%lambda_init=prototype%lambda_init
      bayes%compute_score=prototype%compute_score;allocate(model,source=bayes)
    type is(ard_regression)
      ard%fit_intercept=prototype%fit_intercept;ard%positive=prototype%positive
      ard%max_iter=prototype%max_iter;ard%tol=prototype%tol
      ard%alpha_1=prototype%alpha_1;ard%alpha_2=prototype%alpha_2
      ard%lambda_1=prototype%lambda_1;ard%lambda_2=prototype%lambda_2
      ard%threshold_lambda=prototype%threshold_lambda;ard%compute_score=prototype%compute_score
      allocate(model,source=ard)
    type is(huber_regressor)
      huber%fit_intercept=prototype%fit_intercept;huber%positive=prototype%positive
      huber%epsilon=prototype%epsilon;huber%alpha=prototype%alpha;huber%tol=prototype%tol
      huber%max_iter=prototype%max_iter;huber%warm_start=prototype%warm_start
      allocate(model,source=huber)
    type is(theil_sen_regressor)
      theil%fit_intercept=prototype%fit_intercept;theil%n_subsamples=prototype%n_subsamples
      theil%max_subpopulation=prototype%max_subpopulation;theil%max_iter=prototype%max_iter
      theil%tol=prototype%tol;theil%random_state=prototype%random_state
      allocate(model,source=theil)
    class is(tweedie_regressor)
      allocate(model,mold=prototype)
      select type(model)
      class is(tweedie_regressor)
        model%fit_intercept=prototype%fit_intercept;model%positive=prototype%positive
        model%power=prototype%power;model%link=prototype%link;model%solver=prototype%solver
        model%alpha=prototype%alpha;model%tol=prototype%tol;model%max_iter=prototype%max_iter
        model%warm_start=prototype%warm_start
      end select
    class is(random_forest_regressor)
      call clone_forest_regression(prototype,model)
    class is(decision_tree_regressor)
      call clone_tree_regression(prototype,model)
    type is(kneighbors_regressor)
      knn%n_neighbors=prototype%n_neighbors;knn%weights=prototype%weights
      knn%metric=prototype%metric;knn%p=prototype%p;allocate(model,source=knn)
    type is(radius_neighbors_regressor)
      radius%radius=prototype%radius;radius%weights=prototype%weights
      radius%metric=prototype%metric;radius%p=prototype%p;allocate(model,source=radius)
    type is(kernel_ridge)
      kernel_model%alpha=prototype%alpha;kernel_model%gamma=prototype%gamma
      kernel_model%coef0=prototype%coef0;kernel_model%degree=prototype%degree
      kernel_model%kernel=prototype%kernel;kernel_model%kernel_object=prototype%kernel_object
      kernel_model%kernel_function=>prototype%kernel_function
      if(allocated(prototype%alpha_values))kernel_model%alpha_values=prototype%alpha_values
      allocate(model,source=kernel_model)
    type is(dummy_regressor)
      dummy%strategy=prototype%strategy;dummy%constant=prototype%constant;dummy%quantile=prototype%quantile
      if(allocated(prototype%constant_values))dummy%constant_values=prototype%constant_values
      allocate(model,source=dummy)
    type is(svr)
      allocate(model,source=prototype);call reset_svm_regression_clone(model)
    type is(nu_svr)
      allocate(model,source=prototype);call reset_svm_regression_clone(model)
    type is(linear_svr)
      allocate(model,source=prototype);call reset_svm_regression_clone(model)
    type is(quantile_regressor)
      quantile%quantile=prototype%quantile;quantile%alpha=prototype%alpha
      quantile%fit_intercept=prototype%fit_intercept;quantile%tol=prototype%tol
      quantile%max_iter=prototype%max_iter;allocate(model,source=quantile)
    class is(dense_transformer)
      call require(prototype%bridge_kind()==2.and.prototype%bridge_supports('fit_regression'),'RANSAC base must be a supervised regressor')
      allocate(model,source=prototype)
      select type(model)
      class is(dense_transformer);call model%bridge_reset()
      end select
    class default
      call require(.false.,'RANSAC base is unsupported; use a supervised Pipeline')
    end select
  end subroutine
  recursive subroutine ransac_train_base(model,x,y,matrix_target,weights,rng_state)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::matrix_target
    real(dp),optional,intent(in)::weights(:)
    type(legacy_random_state),optional,target,intent(inout)::rng_state
    select type(model)
    class is(random_forest_regressor)
      ! Source forests normalize vector/column/multiple targets to one matrix.
      if(allocated(x%dense))then
        if(present(rng_state))then
          call model%fit_with_rng(x%dense,y,rng_state,weights)
        else
          call model%fit(x%dense,y,weights)
        end if
      else
        if(present(rng_state))then
          call model%fit_with_rng(x%sparse,y,rng_state,weights)
        else
          call model%fit(x%sparse,y,weights)
        end if
      end if
    class is(decision_tree_regressor)
      ! Source CART normalizes vector/column/multiple targets to one matrix.
      if(allocated(x%dense))then
        if(present(rng_state))then
          call model%fit_with_rng(x%dense,y,rng_state,weights)
        else
          call model%fit(x%dense,y,weights)
        end if
      else
        if(present(rng_state))then
          call model%fit_with_rng(x%sparse,y,rng_state,weights)
        else
          call model%fit(x%sparse,y,weights)
        end if
      end if
    type is(kneighbors_regressor)
      call require(.not.present(weights),'RANSAC neighbor base does not accept sample weights')
      if(allocated(x%dense))then
        if(matrix_target)then
          call model%fit(x%dense,y)
        else
          call model%fit(x%dense,y(:,1))
        endif
      else
        if(matrix_target)then
          call model%fit(x%sparse,y)
        else
          call model%fit(x%sparse,y(:,1))
        endif
      endif
    type is(radius_neighbors_regressor)
      call require(.not.present(weights),'RANSAC neighbor base does not accept sample weights')
      if(allocated(x%dense))then
        if(matrix_target)then
          call model%fit(x%dense,y)
        else
          call model%fit(x%dense,y(:,1))
        endif
      else
        if(matrix_target)then
          call model%fit(x%sparse,y)
        else
          call model%fit(x%sparse,y(:,1))
        endif
      endif
    type is(kernel_ridge)
      if(allocated(x%dense))then
        if(matrix_target)then
          call model%fit(x%dense,y,weights)
        else
          call model%fit(x%dense,y(:,1),weights)
        endif
      else
        if(matrix_target)then
          call model%fit(x%sparse,y,weights)
        else
          call model%fit(x%sparse,y(:,1),weights)
        endif
      endif
    type is(dummy_regressor)
      if(allocated(x%dense))then
        if(matrix_target)then
          call model%fit(x%dense,y,weights)
        else
          call model%fit(x%dense,y(:,1),weights)
        endif
      else
        if(matrix_target)then
          call model%fit(x%sparse,y,weights)
        else
          call model%fit(x%sparse,y(:,1),weights)
        endif
      endif
    type is(svr)
      call require(size(y,2)==1,'RANSAC base requires a single target')
      if(allocated(x%dense))then
        call model%fit(x%dense,y(:,1),weights)
      else
        call model%fit(x%sparse,y(:,1),weights)
      endif
    type is(nu_svr)
      call require(size(y,2)==1,'RANSAC base requires a single target')
      if(allocated(x%dense))then
        call model%fit(x%dense,y(:,1),weights)
      else
        call model%fit(x%sparse,y(:,1),weights)
      endif
    type is(linear_svr)
      call require(size(y,2)==1,'RANSAC base requires a single target')
      if(allocated(x%dense))then
        call model%fit(x%dense,y(:,1),weights,rng_state)
      else
        call model%fit(x%sparse,y(:,1),weights,rng_state)
      endif
    type is(quantile_regressor)
      call require(size(y,2)==1,'RANSAC base requires a single target')
      if(allocated(x%dense))then
        call model%fit(x%dense,y(:,1),weights)
      else
        call model%fit(x%sparse,y(:,1),weights)
      endif
    type is(ridge)
      if(allocated(x%dense))then
        call ridge_fit_common(model,y,matrix_target,weights,dense=x%dense,rng_state=rng_state)
      else
        call ridge_fit_common(model,y,matrix_target,weights,sparse=x%sparse,rng_state=rng_state)
      endif
    class is(elastic_net)
      if(allocated(x%dense))then
        call elastic_estimator_fit(model,y,size(y,2)>1,weights,dense=x%dense,rng_state=rng_state)
      else
        call elastic_estimator_fit(model,y,size(y,2)>1,weights,sparse=x%sparse,rng_state=rng_state)
      endif
    type is(bayesian_ridge)
      call require(allocated(x%dense),'BayesianRidge RANSAC base requires dense features')
      call model%fit(x%dense,y,weights)
    type is(ard_regression)
      call require(allocated(x%dense),'ARDRegression RANSAC base requires dense features')
      call require(.not.present(weights),'ARDRegression RANSAC base does not accept sample weights')
      call model%fit(x%dense,y,weights)
    type is(theil_sen_regressor)
      call require(allocated(x%dense),'TheilSen RANSAC base requires dense features')
      call require(size(y,2)==1,'TheilSen RANSAC base requires one target column')
      call require(.not.present(weights),'TheilSen RANSAC base does not accept sample weights')
      ! Source replaces the base seed with RANSAC's shared RandomState object.
      if(present(rng_state))then
        call model%fit(x%dense,y,random_state=rng_state)
      else
        call model%fit(x%dense,y)
      endif
    class is(dense_transformer)
      call model%bridge_fit_regression(x,y,.not.matrix_target,weights)
    class is(linear_regression)
      if(allocated(x%dense))then
        if(matrix_target)then
          call model%fit(x%dense,y,weights)
        else if(present(weights))then
          call model%fit(x%dense,y(:,1),weights)
        else
          call model%fit(x%dense,y(:,1))
        endif
      else
        if(matrix_target)then
          call model%fit(x%sparse,y,weights)
        else
          call model%fit(x%sparse,y(:,1),weights)
        endif
      endif
    end select
  end subroutine
  recursive function ransac_scalar_prediction(model,x)result(values)
    class(linear_regression),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    if(allocated(x%dense))then
      values=reshape(model%predict(x%dense),[size(x%dense,1),1])
    else
      values=reshape(model%predict(x%sparse),[x%sparse%n_rows,1])
    endif
  end function
  recursive real(dp)function ransac_scalar_r2(model,x,y,weights)result(value)
    class(linear_regression),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::weights(:)
    real(dp),allocatable::prediction(:,:)
    call require(size(y,2)==1,'single-output RANSAC base score requires one target column')
    prediction=ransac_scalar_prediction(model,x)
    value=r2_score(y(:,1),prediction(:,1),sample_weight=weights)
  end function
  recursive function ransac_neighbor_prediction_mutable(model,x)result(values)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    if(allocated(x%dense))then
      select type(model)
      type is(kneighbors_regressor);values=model%predict_matrix(x%dense)
      type is(radius_neighbors_regressor);values=model%predict_matrix(x%dense)
      end select
    else
      select type(model)
      type is(kneighbors_regressor);values=model%predict_matrix(x%sparse)
      type is(radius_neighbors_regressor);values=model%predict_matrix(x%sparse)
      end select
    endif
  end function
  recursive real(dp)function ransac_neighbor_score_mutable(model,x,y)result(value)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),allocatable::prediction(:,:)
    prediction=ransac_neighbor_prediction_mutable(model,x)
    value=r2_score(y,prediction)
  end function
  recursive function ransac_other_prediction(model,x)result(values)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    if(allocated(x%dense))then
      select type(model)
      type is(kneighbors_regressor);values=model%predict_matrix(x%dense)
      type is(radius_neighbors_regressor);values=model%predict_matrix(x%dense)
      class is(random_forest_regressor);values=model%predict_multi(x%dense)
      class is(decision_tree_regressor);values=model%predict_multi(x%dense)
      type is(kernel_ridge);values=model%predict_multi(x%dense)
      type is(dummy_regressor);values=model%predict_multi(x%dense)
      type is(svr);values=reshape(model%predict(x%dense),[size(x%dense,1),1])
      type is(nu_svr);values=reshape(model%predict(x%dense),[size(x%dense,1),1])
      type is(linear_svr);values=reshape(model%predict(x%dense),[size(x%dense,1),1])
      type is(quantile_regressor);values=reshape(model%predict(x%dense),[size(x%dense,1),1])
      end select
    else
      select type(model)
      type is(kneighbors_regressor)
        block
          type(kneighbors_regressor)::copy
          copy=model;values=copy%predict_matrix(x%sparse)
        end block
      type is(radius_neighbors_regressor)
        block
          type(radius_neighbors_regressor)::copy
          copy=model;values=copy%predict_matrix(x%sparse)
        end block
      class is(random_forest_regressor);values=model%predict_multi(x%sparse)
      class is(decision_tree_regressor);values=model%predict_multi(x%sparse)
      type is(kernel_ridge);values=model%predict_multi(x%sparse)
      type is(dummy_regressor);values=model%predict_multi(x%sparse)
      type is(svr);values=reshape(model%predict(x%sparse),[x%sparse%n_rows,1])
      type is(nu_svr);values=reshape(model%predict(x%sparse),[x%sparse%n_rows,1])
      type is(linear_svr);values=reshape(model%predict(x%sparse),[x%sparse%n_rows,1])
      type is(quantile_regressor);values=reshape(model%predict(x%sparse),[x%sparse%n_rows,1])
      end select
    endif
  end function
  recursive real(dp)function ransac_matrix_r2(model,x,y,weights)result(value)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::weights(:)
    real(dp),allocatable::prediction(:,:)
    prediction=ransac_other_prediction(model,x)
    value=r2_score(y,prediction,sample_weight=weights)
  end function
  recursive real(dp)function ransac_other_r2(model,x,y,weights)result(value)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::weights(:)
    real(dp),allocatable::prediction(:,:)
    call require(size(y,2)==1,'single-output RANSAC base score requires one target column')
    prediction=ransac_other_prediction(model,x)
    value=r2_score(y(:,1),prediction(:,1),sample_weight=weights)
  end function
  recursive function ransac_base_prediction(model,x)result(values)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(matrix_prediction)::response
    select type(model)
    type is(kneighbors_regressor);values=ransac_other_prediction(model,x)
    type is(radius_neighbors_regressor);values=ransac_other_prediction(model,x)
    class is(random_forest_regressor);values=ransac_other_prediction(model,x)
    class is(decision_tree_regressor);values=ransac_other_prediction(model,x)
    type is(kernel_ridge);values=ransac_other_prediction(model,x)
    type is(dummy_regressor);values=ransac_other_prediction(model,x)
    type is(svr);values=ransac_other_prediction(model,x)
    type is(nu_svr);values=ransac_other_prediction(model,x)
    type is(linear_svr);values=ransac_other_prediction(model,x)
    type is(quantile_regressor);values=ransac_other_prediction(model,x)
    type is(bayesian_ridge);values=ransac_scalar_prediction(model,x)
    type is(ard_regression);values=ransac_scalar_prediction(model,x)
    type is(huber_regressor);values=ransac_scalar_prediction(model,x)
    type is(theil_sen_regressor);values=ransac_scalar_prediction(model,x)
    class is(tweedie_regressor);values=ransac_scalar_prediction(model,x)
    class is(dense_transformer)
      response=model%bridge_response_readonly(x,'predict');values=response%values
    class is(linear_regression)
      if(allocated(x%dense))then
        values=model%predict_matrix(x%dense)
      else
        values=model%predict_matrix(x%sparse)
      endif
    end select
  end function
  recursive function ransac_base_prediction_mutable(model,x)result(values)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(matrix_prediction)::response
    select type(model)
    type is(kneighbors_regressor);values=ransac_neighbor_prediction_mutable(model,x)
    type is(radius_neighbors_regressor);values=ransac_neighbor_prediction_mutable(model,x)
    class is(dense_transformer)
      response=model%bridge_response_mutable(x,'predict');values=response%values
    class default
      values=ransac_base_prediction(model,x)
    end select
  end function
  recursive real(dp) function ransac_base_score_mutable(model,x,y,matrix_target)result(value)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::matrix_target
    select type(model)
    type is(kneighbors_regressor);value=ransac_neighbor_score_mutable(model,x,y)
    type is(radius_neighbors_regressor);value=ransac_neighbor_score_mutable(model,x,y)
    class is(dense_transformer)
      value=model%bridge_score_mutable(x,y,vector_target=.not.matrix_target)
    class default
      value=ransac_base_score(model,x,y,matrix_target)
    end select
  end function
  recursive real(dp) function ransac_base_score(model,x,y,matrix_target,weights)result(value)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::matrix_target
    real(dp),optional,intent(in)::weights(:)
    select type(model)
    type is(kneighbors_regressor);value=ransac_matrix_r2(model,x,y,weights)
    type is(radius_neighbors_regressor);value=ransac_matrix_r2(model,x,y,weights)
    class is(random_forest_regressor);value=ransac_matrix_r2(model,x,y,weights)
    class is(decision_tree_regressor);value=ransac_matrix_r2(model,x,y,weights)
    type is(kernel_ridge);value=ransac_matrix_r2(model,x,y,weights)
    type is(dummy_regressor);value=ransac_matrix_r2(model,x,y,weights)
    type is(svr);value=ransac_other_r2(model,x,y,weights)
    type is(nu_svr);value=ransac_other_r2(model,x,y,weights)
    type is(linear_svr);value=ransac_other_r2(model,x,y,weights)
    type is(quantile_regressor);value=ransac_other_r2(model,x,y,weights)
    type is(bayesian_ridge);value=ransac_scalar_r2(model,x,y,weights)
    type is(ard_regression);value=ransac_scalar_r2(model,x,y,weights)
    type is(huber_regressor);value=ransac_scalar_r2(model,x,y,weights)
    type is(theil_sen_regressor);value=ransac_scalar_r2(model,x,y,weights)
    class is(dense_transformer)
      value=model%bridge_score_readonly(x,y,weights,.not.matrix_target)
    class is(linear_regression)
      if(allocated(x%dense))then
        if(matrix_target)then
          value=model%score(x%dense,y,weights)
        else if(present(weights))then
          value=model%score(x%dense,y(:,1),weights)
        else
          value=model%score(x%dense,y(:,1))
        endif
      else
        if(matrix_target)then
          value=model%score(x%sparse,y,weights)
        else
          value=model%score(x%sparse,y(:,1),weights)
        endif
      endif
    end select
  end function
  recursive subroutine ransac_fit_common(self,y,matrix_target,sample_weight,dense,sparse)
    class(ransac_regressor),intent(inout)::self
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::matrix_target
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(linear_regression)::candidate
    class(*),allocatable::worker
    type(composition_matrix)::design
    type(legacy_random_state)::rng
    type(csr_matrix)::subset
    integer::n,p,m,i,best_count,n_inliers,cap
    integer,allocatable::ids(:),inliers(:)
    real(dp),allocatable::callback_x(:,:),prediction(:,:),residual(:),weights(:)
    logical,allocatable::mask(:)
    real(dp)::threshold,score,best_score,nom,den,bound
    logical::found,found_model,scalar_broadcast
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call check_positive_regression(self)
    call require(present(dense).neqv.present(sparse),'RANSAC requires one feature representation')
    n=size(y,1);call check_x(y)
    if(present(dense))then
      p=size(dense,2)
      call require(size(dense,1)==n.and.n>0.and.p>0,'invalid RANSAC dense shape')
    else
      call sparse%validate();p=sparse%n_cols
      call require(sparse%n_rows==n.and.n>0.and.p>0,'invalid RANSAC CSR shape')
    end if
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'RANSAC sample_weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'RANSAC sample_weight must be finite')
    end if
    if(allocated(self%base_estimator_))deallocate(self%base_estimator_)
    if(allocated(self%base_estimator))then
      call ransac_clone_base(self%base_estimator,worker)
      select type(worker)
      type is(kneighbors_regressor)
        call require(.not.present(sample_weight),'RANSAC neighbor base does not accept sample weights')
      type is(radius_neighbors_regressor)
        call require(.not.present(sample_weight),'RANSAC neighbor base does not accept sample weights')
      type is(ard_regression)
        call require(.not.present(sample_weight),'ARDRegression RANSAC base does not accept sample weights')
      type is(theil_sen_regressor)
        call require(.not.present(sample_weight),'TheilSen RANSAC base does not accept sample weights')
      end select
      select type(worker)
      type is(linear_regression)
      class default
        call require(self%min_samples/=0.or.self%fractional_min_samples_,'RANSAC custom estimator requires explicit min_samples')
      end select
      call require(.not.associated(self%is_model_valid),'RANSAC configured bases use is_estimator_valid callback')
    endif
    m=self%min_samples
    if(m==0)then
      if(self%fractional_min_samples_)then
        call require(ieee_is_finite(self%min_samples_fraction_),'RANSAC min_samples must be finite')
        call require(self%min_samples_fraction_>0.and.self%min_samples_fraction_<=1, &
          'RANSAC min_samples fraction must be in (0,1]')
        m=1
        if(self%min_samples_fraction_<1)m=ceiling(self%min_samples_fraction_*n)
      else
        call require(.not.self%explicit_min_samples_,'RANSAC integer min_samples must be positive')
        m=p+1
      end if
    end if
    call require(m>=1.and.m<=n.and.self%max_trials>=0.and.self%max_skips>=0,'invalid RANSAC sample/trial controls')
    call require(ieee_is_finite(self%stop_probability),'RANSAC probability must be finite')
    call require(self%stop_probability>=0.and.self%stop_probability<=1.and.self%stop_n_inliers>=0, &
      'invalid RANSAC stopping controls')
    call require(.not.ieee_is_nan(self%stop_score),'RANSAC stop_score must not be NaN')
    call require(ieee_is_finite(self%residual_threshold),'RANSAC threshold must be finite')
    call require(self%residual_threshold>=0.or.self%residual_threshold==-1,'invalid RANSAC residual threshold')
    call require(associated(self%loss_callback).or.self%loss=='absolute_error'.or.self%loss=='squared_error', &
      'invalid RANSAC loss')
    threshold=self%residual_threshold
    if(threshold==-1)threshold=sample_median(abs(reshape(y,[size(y)])-sample_median(reshape(y,[size(y)]))))
    self%min_samples_=m;self%residual_threshold_=threshold
    self%n_trials_=0;self%n_skips_no_inliers_=0;self%n_skips_invalid_data_=0;self%n_skips_invalid_model_=0
    self%inlier_mask_=spread(.false.,1,n);self%skips_exceeded_=.false.
    allocate(mask(n))
    cap=self%max_trials;best_count=1;best_score=ieee_value(0._dp,ieee_negative_inf);found=.false.
    candidate%fit_intercept=self%fit_intercept;call rng%seed(self%random_state)
    do while(self%n_trials_<cap)
      self%n_trials_=self%n_trials_+1
      if(self%n_skips_no_inliers_+self%n_skips_invalid_data_+self%n_skips_invalid_model_>self%max_skips)exit
      ids=sample_indices(rng,n,m,.false.)
      if(present(sparse))subset=ransac_csr_rows(sparse,ids)
      if(associated(self%is_data_valid).or.associated(self%is_model_valid).or.associated(self%is_estimator_valid))then
        if(present(dense))then
          callback_x=dense(ids,:)
        else
          callback_x=subset%to_dense()
        end if
      end if
      if(associated(self%is_data_valid))then
        if(.not.self%is_data_valid(callback_x,y(ids,:)))then
          self%n_skips_invalid_data_=self%n_skips_invalid_data_+1;cycle
        end if
      end if
      call fit_candidate(ids)
      if(associated(self%is_model_valid))then
        if(.not.self%is_model_valid(candidate,callback_x,y(ids,:)))then
          self%n_skips_invalid_model_=self%n_skips_invalid_model_+1;cycle
        end if
      end if
      if(associated(self%is_estimator_valid))then
        if(allocated(worker))then
          found_model=self%is_estimator_valid(worker,callback_x,y(ids,:))
        else
          found_model=self%is_estimator_valid(candidate,callback_x,y(ids,:))
        endif
        if(.not.found_model)then
          self%n_skips_invalid_model_=self%n_skips_invalid_model_+1;cycle
        endif
      endif
      if(allocated(worker))then
        if(present(dense))then
          design%dense=dense
        else
          design%sparse=sparse
        endif
        prediction=ransac_base_prediction_mutable(worker,design)
      else if(present(dense))then
        prediction=candidate%predict_matrix(dense)
      else
        prediction=candidate%predict_matrix(sparse)
      end if
      if(associated(self%loss_callback))then
        residual=self%loss_callback(y,prediction)
        call require(size(residual)==n,'RANSAC loss callback shape mismatch')
      else
        allocate(residual(n))
        do i=1,n
          scalar_broadcast=.false.
          if(allocated(worker).and.matrix_target.and.size(y,2)==1)then
            scalar_broadcast=regressor_prediction_rank(worker)==1
          endif
          if(scalar_broadcast)then
            if(self%loss=='absolute_error')then
              residual(i)=numpy_sum(abs(y(i,1)-prediction(:,1)))
            else
              residual(i)=numpy_sum((y(i,1)-prediction(:,1))**2)
            endif
          else if(self%loss=='absolute_error')then
            residual(i)=numpy_sum(abs(y(i,:)-prediction(i,:)))
          else
            residual(i)=numpy_sum((y(i,:)-prediction(i,:))**2)
          end if
        end do
      end if
      mask=.false.
      do i=1,n
        if(.not.ieee_is_nan(residual(i)))mask(i)=residual(i)<=threshold
      end do
      deallocate(residual);n_inliers=count(mask)
      if(n_inliers<best_count)then
        self%n_skips_no_inliers_=self%n_skips_no_inliers_+1;cycle
      end if
      inliers=pack([(i,i=1,n)],mask)
      if(allocated(worker))then
        if(present(dense))then
          design%dense=dense(inliers,:)
        else
          design%sparse=ransac_csr_rows(sparse,inliers)
        endif
        score=ransac_base_score_mutable(worker,design,y(inliers,:),matrix_target)
      else if(present(dense))then
        score=candidate%score(dense(inliers,:),y(inliers,:))
      else
        subset=ransac_csr_rows(sparse,inliers);score=candidate%score(subset,y(inliers,:))
      end if
      if(n_inliers==best_count)then
        if(.not.ieee_is_nan(score).and..not.ieee_is_nan(best_score))then
          if(score<best_score)cycle
        end if
      end if
      best_count=n_inliers;best_score=score;self%inlier_mask_=mask;found=.true.
      nom=max(epsilon(1._dp),1-self%stop_probability)
      den=max(epsilon(1._dp),1-(real(n_inliers,dp)/n)**m)
      if(nom==1)then
        cap=0
      else if(den/=1)then
        bound=abs(log(nom)/log(den))
        if(bound<cap)cap=ceiling(bound)
      end if
      if(n_inliers>=self%stop_n_inliers)exit
      if(.not.ieee_is_nan(score))then
        if(score>=self%stop_score)exit
      end if
    end do
    self%skips_exceeded_=self%n_skips_no_inliers_+self%n_skips_invalid_data_+self%n_skips_invalid_model_>self%max_skips
    call require(found,'RANSAC could not find a valid consensus set')
    inliers=pack([(i,i=1,n)],self%inlier_mask_);call fit_candidate(inliers)
    if(allocated(worker))then
      allocate(self%base_estimator_,source=worker)
      self%estimator_=linear_regression()
      call ransac_clear_linear_state(self)
      self%n_features_in_=p;self%n_targets_=size(y,2);self%matrix_target_=matrix_target
    else
      self%estimator_=candidate;self%linear_regression=candidate
    endif
    call ieee_set_status(status)
  contains
    recursive subroutine fit_candidate(rows)
      integer,intent(in)::rows(:)
      if(allocated(weights))deallocate(weights)
      if(present(sample_weight))weights=sample_weight(rows)
      if(allocated(worker))then
        if(present(dense))then
          design%dense=dense(rows,:)
        else
          design%sparse=ransac_csr_rows(sparse,rows)
        endif
        call ransac_train_base(worker,design,y(rows,:),matrix_target,weights,rng);return
      endif
      if(present(dense))then
        if(matrix_target)then
          call candidate%fit(dense(rows,:),y(rows,:),weights)
        else
          if(allocated(weights))then
            call candidate%fit(dense(rows,:),y(rows,1),weights)
          else
            call candidate%fit(dense(rows,:),y(rows,1))
          end if
        end if
      else
        subset=ransac_csr_rows(sparse,rows)
        if(matrix_target)then
          call candidate%fit(subset,y(rows,:),weights)
        else
          call candidate%fit(subset,y(rows,1),weights)
        end if
      end if
    end subroutine
  end subroutine
  subroutine ransac_query_shape(self,n,p)
    class(ransac_regressor),intent(in)::self
    integer,intent(in)::n,p
    call require(allocated(self%inlier_mask_).and.self%n_features_in_>0,'RANSAC is not fitted')
    call require(n>0.and.p==self%n_features_in_,'RANSAC query shape or feature count differs')
  end subroutine
  recursive function ransac_predict_d(self,x)result(y)
    class(ransac_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp)::y(size(x,1))
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::design
    call ransac_query_shape(self,size(x,1),size(x,2))
    if(allocated(self%base_estimator_))then
      design%dense=x;values=ransac_base_prediction(self%base_estimator_,design)
      call require(size(values,2)==1,'vector RANSAC prediction requires one output');y=values(:,1)
    else
      y=self%estimator_%predict(x)
    endif
  end function
  recursive function ransac_predict_sv(self,x)result(y)
    class(ransac_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::design
    call ransac_query_shape(self,x%n_rows,x%n_cols)
    if(allocated(self%base_estimator_))then
      design%sparse=x;values=ransac_base_prediction(self%base_estimator_,design)
      call require(size(values,2)==1,'vector RANSAC prediction requires one output');y=values(:,1)
    else
      y=self%estimator_%predict(x)
    endif
  end function
  recursive function ransac_predict_dm(self,x)result(y)
    class(ransac_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    type(composition_matrix)::design
    call ransac_query_shape(self,size(x,1),size(x,2))
    if(allocated(self%base_estimator_))then
      design%dense=x;y=ransac_base_prediction(self%base_estimator_,design)
    else
      y=self%estimator_%predict_matrix(x)
    endif
  end function
  recursive function ransac_predict_sm(self,x)result(y)
    class(ransac_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    type(composition_matrix)::design
    call ransac_query_shape(self,x%n_rows,x%n_cols)
    if(allocated(self%base_estimator_))then
      design%sparse=x;y=ransac_base_prediction(self%base_estimator_,design)
    else
      y=self%estimator_%predict_matrix(x)
    endif
  end function
  recursive real(dp)function ransac_score_d(self,x,y)result(value)
    class(ransac_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:)
    type(composition_matrix)::design
    call ransac_query_shape(self,size(x,1),size(x,2))
    if(allocated(self%base_estimator_))then
      design%dense=x;value=ransac_base_score(self%base_estimator_,design,reshape(y,[size(y),1]),.false.)
    else
      value=self%estimator_%score(x,y)
    endif
  end function
  recursive real(dp)function ransac_score_dw(self,x,y,sample_weight)result(value)
    class(ransac_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    type(composition_matrix)::design
    call ransac_query_shape(self,size(x,1),size(x,2))
    if(allocated(self%base_estimator_))then
      design%dense=x;value=ransac_base_score(self%base_estimator_,design,reshape(y,[size(y),1]),.false.,sample_weight)
    else
      value=self%estimator_%score(x,y,sample_weight)
    endif
  end function
  recursive real(dp)function ransac_score_sv(self,x,y,sample_weight)result(value)
    class(ransac_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::design
    call ransac_query_shape(self,x%n_rows,x%n_cols)
    if(allocated(self%base_estimator_))then
      design%sparse=x;value=ransac_base_score(self%base_estimator_,design,reshape(y,[size(y),1]),.false.,sample_weight)
    else
      value=self%estimator_%score(x,y,sample_weight)
    endif
  end function
  recursive real(dp)function ransac_score_dm(self,x,y,sample_weight)result(value)
    class(ransac_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::design
    call ransac_query_shape(self,size(x,1),size(x,2))
    if(allocated(self%base_estimator_))then
      design%dense=x;value=ransac_base_score(self%base_estimator_,design,y,.true.,sample_weight)
    else
      value=self%estimator_%score(x,y,sample_weight)
    endif
  end function
  recursive real(dp)function ransac_score_sm(self,x,y,sample_weight)result(value)
    class(ransac_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::design
    call ransac_query_shape(self,x%n_rows,x%n_cols)
    if(allocated(self%base_estimator_))then
      design%sparse=x;value=ransac_base_score(self%base_estimator_,design,y,.true.,sample_weight)
    else
      value=self%estimator_%score(x,y,sample_weight)
    endif
  end function
  subroutine poisson_fit(self,x,y)
    class(poisson_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    self%power=1; self%link='log'; call tweedie_fit(self,x,y)
  end subroutine
  subroutine gamma_fit(self,x,y)
    class(gamma_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    self%power=2; self%link='log'; call tweedie_fit(self,x,y)
  end subroutine
  subroutine glm_objective(design,y,w,p,power,link,alpha,loss,g,h,valid,weight)
    real(dp), intent(in) :: design(:,:),y(:),w(:),power,alpha,weight(:)
    character(*), intent(in) :: link
    integer, intent(in) :: p
    real(dp), intent(out) :: loss,g(:),h(:,:)
    logical, intent(out) :: valid
    real(dp) :: eta(size(y)),mu(size(y)),gradient(size(y)),curvature(size(y)),a(size(y))
    integer :: j
    eta=matmul(design,w); valid=.true.; g=0; h=0; loss=huge(1._dp)
    if(link=='log') then
      valid=maxval(abs(eta))<0.25_dp*log(huge(1._dp))
      if(.not.valid) return
      mu=exp(eta)
    else
      mu=eta
    end if
    if(link=='identity'.and.power/=0) then
      valid=all(mu>0)
      if(.not.valid)return
    end if
    if(power/=0)then
      valid=maxval(abs(log(mu)))<0.25_dp*log(huge(1._dp))/max(2._dp,abs(2-power),abs(-power-1))
      if(.not.valid)return
    end if
    if(power==0) then
      a=0.5_dp*(mu-y)**2; gradient=mu-y; curvature=1
      if(link=='log')then
        gradient=gradient*mu;curvature=(2*mu-y)*mu
      end if
    else if(power==1) then
      a=mu-y*log(mu);gradient=(mu-y)/mu;curvature=y/mu**2
      if(link=='log')then
        gradient=mu-y;curvature=mu
      end if
    else if(power==2) then
      a=y/mu+log(mu);gradient=(1-y/mu)/mu;curvature=(2*y/mu-1)/mu**2
      if(link=='log')then
        gradient=1-y/mu;curvature=y/mu
      end if
    else
      ! Eta-independent constants do not change the optimum. expm1 keeps
      ! the objective well conditioned at powers close to one and two.
      a=exponential_minus_one((2-power)*log(mu))/(2-power) &
        -y*exponential_minus_one((1-power)*log(mu))/(1-power)
      gradient=(mu-y)*mu**(-power)
      curvature=mu**(-power)*(1-power*(1-y/mu))
      if(link=='log')then
        gradient=mu**(2-power)-y*mu**(1-power)
        curvature=(2-power)*mu**(2-power)+(power-1)*y*mu**(1-power)
      end if
    end if
    loss=numpy_sum(weight*a)/numpy_sum(weight)
    gradient=gradient*weight/numpy_sum(weight);curvature=curvature*weight/numpy_sum(weight)
    loss=loss+0.5_dp*alpha*sum(w(:p)**2)
    g=matmul(transpose(design),gradient); g(:p)=g(:p)+alpha*w(:p)
    h=matmul(transpose(design),design*spread(curvature,2,size(w)))
    do j=1,p
      h(j,j)=h(j,j)+alpha
    end do
  end subroutine
  elemental real(dp) function exponential_minus_one(z) result(value)
    real(dp), intent(in) :: z
    if(abs(z)<1.e-4_dp) then
      value=z*(1+z*(0.5_dp+z*(1._dp/6+z*(1._dp/24+z*(1._dp/120+z/720)))))
    else
      value=exp(z)-1
    end if
  end function
  subroutine tweedie_fit(self,x,y)
    class(tweedie_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call glm_fit_common(self,y,dense=x)
  end subroutine
  subroutine glm_fit_dw(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    call glm_fit_common(self,y,sample_weight,dense=x)
  end subroutine
  subroutine glm_fit_dws(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight
    call glm_fit_common(self,y,spread(sample_weight,1,size(y)),dense=x)
  end subroutine
  subroutine glm_fit_dm(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'GLM requires one target column')
    call glm_fit_common(self,y(:,1),sample_weight,dense=x)
  end subroutine
  subroutine glm_fit_dms(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:),sample_weight
    call require(size(y,2)==1,'GLM requires one target column')
    call glm_fit_common(self,y(:,1),spread(sample_weight,1,size(y,1)),dense=x)
  end subroutine
  subroutine glm_fit_sv(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call glm_fit_common(self,y,sample_weight,sparse=x)
  end subroutine
  subroutine glm_fit_svs(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    call glm_fit_common(self,y,spread(sample_weight,1,size(y)),sparse=x)
  end subroutine
  subroutine glm_fit_sm(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'GLM requires one target column')
    call glm_fit_common(self,y(:,1),sample_weight,sparse=x)
  end subroutine
  subroutine glm_fit_sms(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call require(size(y,2)==1,'GLM requires one target column')
    call glm_fit_common(self,y(:,1),spread(sample_weight,1,size(y,1)),sparse=x)
  end subroutine
  subroutine glm_fit_csc(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call glm_fit_common(self,y,sample_weight,columns=x)
  end subroutine
  subroutine glm_fit_csc_scalar(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    call glm_fit_common(self,y,spread(sample_weight,1,size(y)),columns=x)
  end subroutine
  subroutine glm_fit_csc_matrix(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'GLM requires one target column')
    call glm_fit_common(self,y(:,1),sample_weight,columns=x)
  end subroutine
  subroutine glm_fit_csc_matrix_scalar(self,x,y,sample_weight)
    class(tweedie_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call require(size(y,2)==1,'GLM requires one target column')
    call glm_fit_common(self,y(:,1),spread(sample_weight,1,size(y,1)),columns=x)
  end subroutine
  function glm_predict_csc(self,x)result(y)
    class(tweedie_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    real(dp),allocatable::point(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%coef_),'GLM is not fitted')
    call x%validate();call require(x%n_rows>0.and.x%n_cols==size(self%coef_),'GLM query shape differs')
    call require(all(ieee_is_finite(x%data)),'GLM CSC query data must be finite')
    point=[self%coef_,self%intercept_];call glm_raw_prediction(point,y,columns=x)
    if(self%link_=='log')then
      call require(maxval(abs(y))<log(huge(1._dp)),'GLM prediction exceeds numerical range');y=exp(y)
    end if
    call ieee_set_status(status)
  end function
  real(dp)function glm_score_csc(self,x,y,sample_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    value=glm_score_features(self,y,sample_weight,columns=x)
    call ieee_set_status(status)
  end function
  real(dp)function glm_score_csc_matrix(self,x,y,sample_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'GLM score requires one target column')
    value=self%glm_score_csc(x,y(:,1),sample_weight)
  end function
  subroutine glm_fit_common(self,y,sample_weight,dense,sparse,columns)
    class(tweedie_regressor), intent(inout) :: self
    real(dp), intent(in) :: y(:)
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(csc_matrix),optional,intent(in)::columns
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp)::weight(size(y)),mean_y
    real(dp), allocatable :: design(:,:),w(:),trial(:),g(:),h(:,:),gt(:),ht(:,:),step(:),s(:),v(:,:)
    real(dp) :: loss,next,rate,cutoff
    integer :: n,p,q,it,ls
    logical :: valid
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call check_positive_regression(self)
    call require(count([present(dense),present(sparse),present(columns)])==1,'GLM requires one feature representation')
    if(present(dense))then
      call check_xy(dense,size(y));p=size(dense,2)
    else if(present(columns))then
      call columns%validate()
      call require(columns%n_rows==size(y).and.columns%n_rows>0.and.columns%n_cols>0,'invalid GLM CSC shape')
      call require(all(ieee_is_finite(columns%data)),'GLM CSC data must be finite');p=columns%n_cols
    else
      call sparse%validate()
      call require(sparse%n_rows==size(y).and.sparse%n_rows>0.and.sparse%n_cols>0,'invalid GLM CSR shape')
      call require(all(ieee_is_finite(sparse%data)),'GLM CSR data must be finite');p=sparse%n_cols
    end if
    call require(self%solver=='lbfgs'.or.self%solver=='native-newton'.or. &
      self%solver=='newton-cholesky','unsupported GLM solver')
    if(self%solver=='native-newton')call require(present(dense),'native-newton currently requires dense GLM input')
    select type(self)
    class is(poisson_regressor)
      self%power=1;self%link='log'
    class is(gamma_regressor)
      self%power=2;self%link='log'
    end select
    call require(all(ieee_is_finite([self%power,self%alpha,self%tol])),'GLM controls must be finite')
    call require(self%alpha>=0.and.self%tol>0.and.self%max_iter>0,'invalid GLM controls')
    self%link_=self%link
    if(self%link=='auto') self%link_=merge('identity','log     ',self%power<=0)
    call require(self%link_=='identity'.or.self%link_=='log','GLM link must be auto, identity or log')
    call glm_target_check(y,self%power)
    weight=1
    if(present(sample_weight))then
      call require(size(sample_weight)==size(y),'GLM sample_weight length mismatch');weight=sample_weight
    end if
    call require(all(ieee_is_finite(weight)),'GLM sample weights must be finite')
    call require(numpy_sum(weight)/=0,'GLM sample weights must have nonzero sum')
    mean_y=numpy_sum(weight*y)/numpy_sum(weight)
    if(self%link_=='log') call require(mean_y>0,'log-link GLM requires a positive weighted target mean')
    n=size(y); q=p
    if(self%fit_intercept) q=q+1
    allocate(w(q))
    w=0
    if(self%warm_start.and.allocated(self%coef_))then
      call require(size(self%coef_)==p,'GLM warm-start feature count mismatch')
      w(:p)=self%coef_
      if(self%fit_intercept)w(q)=self%intercept_
    else if(self%fit_intercept)then
      w(q)=mean_y
      if(self%link_=='log')w(q)=log(mean_y)
    end if
    if(self%solver=='lbfgs')then
      call glm_lbfgs_solve(w,y,weight,self%power,self%link_,self%alpha,self%tol,self%max_iter, &
        self%n_iter_,self%converged_,self%optimization_message_,dense,sparse,columns)
    else if(self%solver=='newton-cholesky')then
      call glm_newton_solve(w,y,weight,self%power,self%link_,self%alpha,self%tol,self%max_iter, &
        self%n_iter_,self%converged_,self%optimization_message_,dense,sparse,columns)
    else
      allocate(design(n,q),trial(q),g(q),h(q,q),gt(q),ht(q,q),step(q),s(q),v(q,q))
      design(:,:p)=dense;if(self%fit_intercept)design(:,q)=1
      call glm_objective(design,y,w,p,self%power,self%link_,self%alpha,loss,g,h,valid,weight)
      call require(valid,'GLM initial prediction exceeds numerical range')
      self%converged_=.false.; self%n_iter_=0
      do it=1,self%max_iter
        if(maxval(abs(g))<=self%tol) then
          self%converged_=.true.; exit
        end if
        call symmetric_eigen(h,s,v); cutoff=epsilon(1._dp)*q*maxval(s)
        step=0
        where(s>cutoff) step=matmul(transpose(v),g)/max(s,tiny(1._dp))
        step=matmul(v,step)
        if(dot_product(g,step)<=0)step=g
        rate=1
        do ls=1,80
          trial=w-rate*step
          call glm_objective(design,y,trial,p,self%power,self%link_,self%alpha,next,gt,ht,valid,weight)
          if(valid.and.next<=loss-1.e-4_dp*rate*dot_product(g,step)) exit
          if(valid.and.abs(next-loss)<=8*epsilon(1._dp)*max(1._dp,abs(loss)) &
            .and.maxval(abs(gt))<maxval(abs(g))) exit
          rate=rate*0.5_dp
        end do
        if(ls>80) exit
        w=trial; g=gt; h=ht; loss=next; self%n_iter_=it
      end do
      if(maxval(abs(g))<=self%tol) self%converged_=.true.
      self%optimization_message_='native damped eigen/Newton'
    end if
    self%power_=self%power;self%n_features_in_=p;self%n_targets_=1;self%matrix_target_=.false.
    self%coef_=w(:p); self%intercept_=0
    if(self%fit_intercept) self%intercept_=w(q)
    call ieee_set_status(status)
  end subroutine
  function glm_predict(self,x) result(y)
    class(tweedie_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: y(size(x,1))
    call require(allocated(self%coef_),'GLM is not fitted')
    call check_xy(transpose(x),size(self%coef_)); y=matmul(x,self%coef_)+self%intercept_
    if(self%link_=='log') then
      call require(maxval(abs(y))<log(huge(1._dp)),'GLM prediction exceeds numerical range')
      y=exp(y)
    end if
  end function
  function glm_predict_sparse(self,x)result(y)
    class(tweedie_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    real(dp),allocatable::pred(:,:)
    call require(allocated(self%coef_),'GLM is not fitted')
    call x%validate();call require(x%n_rows>0.and.x%n_cols==size(self%coef_),'GLM query shape differs')
    call require(all(ieee_is_finite(x%data)),'GLM query data must be finite')
    pred=x%matmul(reshape(self%coef_,[size(self%coef_),1]));y=pred(:,1)+self%intercept_
    if(self%link_=='log')then
      call require(maxval(abs(y))<log(huge(1._dp)),'GLM prediction exceeds numerical range');y=exp(y)
    end if
  end function
  real(dp) function tweedie_deviance(y,mu,power) result(d)
    real(dp), intent(in) :: y(:),mu(:),power
    real(dp) :: term(size(y)),a,b,ratio,log_ratio
    integer :: i
    if(power==0) then
      d=sum((y-mu)**2)/size(y)
    else if(power==1) then
      term=mu-y
      do i=1,size(y)
        if(y(i)>0) term(i)=term(i)+y(i)*log(y(i)/mu(i))
      end do
      d=2*sum(term)/size(y)
    else if(power==2) then
      d=2*sum(log(mu/y)+y/mu-1)/size(y)
    else if(power<0.or.power>2.or.(power>0.and.power<1))then
      a=2-power;b=1-power
      term=max(y,0._dp)**a/(a*b)-y*mu**b/b+mu**a/a
      d=2*sum(term)/size(y)
    else
      a=2-power; b=1-power
      do i=1,size(y)
        if(y(i)==0) then
          term(i)=mu(i)**a/a
        else
          ratio=y(i)/mu(i); log_ratio=log(ratio)
          if(power<=1.5_dp) then
            term(i)=mu(i)**a*(ratio*exponential_minus_one(b*log_ratio)/b-(ratio-1))/a
          else
            term(i)=mu(i)**a*(exponential_minus_one(a*log_ratio)/a-(ratio-1))/b
          end if
        end if
      end do
      d=2*sum(term)/size(y)
    end if
  end function
  subroutine glm_target_check(y,power)
    real(dp),intent(in)::y(:),power
    call require(size(y)>0,'GLM requires at least one target')
    call require(all(ieee_is_finite(y)),'GLM targets must be finite')
    if(power>0.and.power<2)call require(all(y>=0),'GLM targets must be nonnegative')
    if(power>=2)call require(all(y>0),'GLM targets must be positive')
  end subroutine
  real(dp) function glm_score(self,x,y) result(s)
    class(tweedie_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    s=glm_score_common(self,x,y)
  end function
  real(dp) function glm_score_dw(self,x,y,sample_weight) result(s)
    class(tweedie_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:),sample_weight(:)
    s=glm_score_common(self,x,y,sample_weight)
  end function
  real(dp) function glm_score_dm(self,x,y,sample_weight) result(s)
    class(tweedie_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'GLM score requires one target column')
    s=glm_score_common(self,x,y(:,1),sample_weight)
  end function
  real(dp) function glm_score_common(self,x,y,sample_weight)result(s)
    class(tweedie_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    s=glm_score_features(self,y,sample_weight,dense=x)
  end function
  real(dp) function glm_score_sv(self,x,y,sample_weight)result(s)
    class(tweedie_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    s=glm_score_features(self,y,sample_weight,sparse=x)
  end function
  real(dp) function glm_score_sm(self,x,y,sample_weight)result(s)
    class(tweedie_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'GLM score requires one target column')
    s=glm_score_features(self,y(:,1),sample_weight,sparse=x)
  end function
  real(dp)function glm_score_features(self,y,sample_weight,dense,sparse,columns,scalar_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(csc_matrix),optional,intent(in)::columns
    logical,optional,intent(in)::scalar_weight
    type(ieee_status_type)::status
    real(dp),allocatable::raw(:),point(:),prediction(:,:)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%coef_),'GLM is not fitted')
    if(present(dense))then
      call check_xy(dense,size(y));call require(size(dense,2)==size(self%coef_),'GLM query shape differs')
      raw=matmul(dense,self%coef_)+self%intercept_
    else if(present(sparse))then
      call sparse%validate();call require(sparse%n_rows>0.and.sparse%n_rows==size(y).and.sparse%n_cols==size(self%coef_),'GLM query shape differs')
      call require(all(ieee_is_finite(sparse%data)),'GLM query data must be finite')
      prediction=sparse%matmul(reshape(self%coef_,[size(self%coef_),1]));raw=prediction(:,1)+self%intercept_
    else
      call columns%validate();call require(columns%n_rows>0.and.columns%n_rows==size(y).and.columns%n_cols==size(self%coef_),'GLM query shape differs')
      call require(all(ieee_is_finite(columns%data)),'GLM CSC query data must be finite')
      allocate(raw(size(y)));point=[self%coef_,self%intercept_];call glm_raw_prediction(point,raw,columns=columns)
    end if
    value=glm_score_values(self,raw,y,sample_weight,scalar_weight)
    call ieee_set_status(status)
  end function
  real(dp)function glm_score_point_loss(y,raw,power,link)result(value)
    real(dp),intent(in)::y,raw,power
    character(*),intent(in)::link
    real(dp)::mu,tmp
    if(link=='log')then
      if(power==0)then
        mu=exp(raw);value=.5_dp*(y-mu)*(y-mu)
      else if(power==1)then
        value=exp(raw)-y*raw
      else if(power==2)then
        value=raw+y*exp(-raw)
      else
        value=exp((2-power)*raw)/(2-power)-y*exp((1-power)*raw)/(1-power)
      end if
    else
      if(power==0)then
        value=.5_dp*(y-raw)*(y-raw)
      else if(power==1)then
        value=raw;if(y/=0)value=y*log(y/raw)+raw-y
      else if(power==2)then
        value=log(raw/y)+y/raw-1
      else
        tmp=raw**(1-power);value=raw*tmp/(2-power)-y*tmp/(1-power)
        if(y>0)value=value+y**(2-power)/((1-power)*(2-power))
      end if
    end if
  end function
  real(dp)function glm_score_values(self,raw,y,sample_weight,scalar_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    real(dp),intent(in)::raw(:),y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    logical,optional,intent(in)::scalar_weight
    logical::scalar
    real(dp)::weight(size(y)),constant(size(y)),loss(size(y)),null_loss(size(y)),mass,mean_y,raw_null,power,offset
    integer::i
    call require(size(raw)==size(y),'GLM score target length differs');call glm_target_check(y,self%power_)
    weight=1
    if(present(sample_weight))then
      call require(size(sample_weight)==size(y),'GLM score sample_weight length mismatch');weight=sample_weight
    end if
    scalar=.false.;if(present(scalar_weight))scalar=scalar_weight
    if(.not.scalar)call require(all(ieee_is_finite(weight)),'GLM score weights must be finite')
    mass=glm_score_sum(weight);call require(mass/=0,'GLM score weights must have nonzero sum')
    power=self%power_;mean_y=glm_score_sum(weight*y)/mass;raw_null=mean_y
    if(self%link_=='log')raw_null=log(mean_y)
    constant=0
    do i=1,size(y)
      loss(i)=glm_score_point_loss(y(i),raw(i),power,self%link_)
      null_loss(i)=glm_score_point_loss(y(i),raw_null,power,self%link_)
      if(self%link_/='log')cycle
      if(power==1)then
        constant(i)=-y(i);if(y(i)/=0)constant(i)=y(i)*log(y(i))-y(i)
      else if(power==2)then
        constant(i)=-log(y(i))-1
      else if(power/=0)then
        constant(i)=max(y(i),0._dp)**(2-power)/(1-power)/(2-power)
      end if
    end do
    offset=glm_score_sum(constant*weight)/mass
    value=1-(glm_score_sum(loss*weight)/mass+offset)/(glm_score_sum(null_loss*weight)/mass+offset)
  end function
  real(dp)function glm_score_sum(values)result(value)
    real(dp),intent(in)::values(:)
    value=numpy_sum(values)
    ! NumPy reduction adds its positive-zero identity to the pairwise sum.
    ! This sign matters when a negative mass produces a negative-zero null loss.
    if(value==0)value=0._dp
  end function
  real(dp)function glm_score_dense_scalar(self,x,y,sample_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:),sample_weight
    value=glm_score_features(self,y,spread(sample_weight,1,size(y,1)),dense=x,scalar_weight=.true.)
  end function
  real(dp)function glm_score_dense_matrix_scalar(self,x,y,sample_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:),sample_weight
    call require(size(y,2)==1,'GLM score requires one target column')
    value=glm_score_features(self,y(:,1),spread(sample_weight,1,size(y,1)),dense=x,scalar_weight=.true.)
  end function
  real(dp)function glm_score_csr_scalar(self,x,y,sample_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    value=glm_score_features(self,y,spread(sample_weight,1,size(y,1)),sparse=x,scalar_weight=.true.)
  end function
  real(dp)function glm_score_csr_matrix_scalar(self,x,y,sample_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call require(size(y,2)==1,'GLM score requires one target column')
    value=glm_score_features(self,y(:,1),spread(sample_weight,1,size(y,1)),sparse=x,scalar_weight=.true.)
  end function
  real(dp)function glm_score_csc_scalar(self,x,y,sample_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    value=glm_score_features(self,y,spread(sample_weight,1,size(y,1)),columns=x,scalar_weight=.true.)
  end function
  real(dp)function glm_score_csc_matrix_scalar(self,x,y,sample_weight)result(value)
    class(tweedie_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call require(size(y,2)==1,'GLM score requires one target column')
    value=glm_score_features(self,y(:,1),spread(sample_weight,1,size(y,1)),columns=x,scalar_weight=.true.)
  end function
  ! Bayesian precision updates and OMP selection follow sklearn 1.6.1
  ! linear_model/_bayes.py and _omp.py. See THIRD_PARTY_NOTICES.md.
  subroutine bayesian_fit(self,x,y)
    class(bayesian_ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call bayesian_fit_common(self,x,y)
  end subroutine
  subroutine bayesian_fit_common(self,x,y,sample_weight)
    class(bayesian_ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call check_positive_regression(self)
    call bayesian_ridge_solve(x,y,self%fit_intercept,self%max_iter,self%tol,self%alpha_1,self%alpha_2, &
      self%lambda_1,self%lambda_2,self%alpha_init,self%lambda_init,self%compute_score,self%coef_, &
      self%intercept_,self%alpha_,self%lambda_,self%sigma_,self%scores_,self%x_offset_,self%n_iter_, &
      self%rank_,self%converged_,sample_weight)
    self%x_scale_=spread(1._dp,1,size(x,2));self%n_features_in_=size(x,2)
    self%n_targets_=1;self%matrix_target_=.false.
  end subroutine
  subroutine bayesian_fit_dw(self,x,y,sample_weight)
    class(bayesian_ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    real(dp),intent(in)::sample_weight(:)
    call bayesian_fit_common(self,x,y,sample_weight)
  end subroutine
  subroutine bayesian_fit_dws(self,x,y,sample_weight)
    class(bayesian_ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    real(dp),intent(in)::sample_weight
    call bayesian_fit_common(self,x,y,spread(sample_weight,1,size(y)))
  end subroutine
  subroutine bayesian_fit_dm(self,x,y,sample_weight)
    class(bayesian_ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'BayesianRidge requires one target column')
    call bayesian_fit_common(self,x,y(:,1),sample_weight)
  end subroutine
  subroutine bayesian_fit_dms(self,x,y,sample_weight)
    class(bayesian_ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),intent(in)::sample_weight
    call require(size(y,2)==1,'BayesianRidge requires one target column')
    call bayesian_fit_common(self,x,y(:,1),spread(sample_weight,1,size(y,1)))
  end subroutine
  real(dp)function bayesian_score_dw(self,x,y,sample_weight)result(value)
    class(bayesian_ridge),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function bayesian_score_dm(self,x,y,sample_weight)result(value)
    class(bayesian_ridge),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'BayesianRidge score requires one target column')
    value=r2_score(y(:,1),self%predict(x),sample_weight=sample_weight)
  end function
  function bayesian_std(self,x) result(std)
    class(bayesian_ridge), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: std(size(x,1))
    call require(allocated(self%sigma_),'BayesianRidge is not fitted')
    call check_xy(transpose(x),size(self%coef_))
    std=bayesian_posterior_std(x,self%sigma_,self%alpha_)
  end function
  subroutine ard_fit(self,x,y)
    class(ard_regression),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call check_positive_regression(self)
    call ard_solve(x,y,self%fit_intercept,self%max_iter,self%tol,self%alpha_1,self%alpha_2, &
      self%lambda_1,self%lambda_2,self%threshold_lambda,self%compute_score,self%coef_,self%intercept_, &
      self%alpha_,self%lambda_,self%sigma_,self%scores_,self%x_offset_,self%n_iter_,self%rank_,self%converged_)
    self%x_scale_=spread(1._dp,1,size(x,2));self%n_features_in_=size(x,2)
    self%n_targets_=1;self%matrix_target_=.false.
  end subroutine
  subroutine ard_fit_dm(self,x,y,sample_weight)
    class(ard_regression),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(.not.present(sample_weight),'ARDRegression does not accept sample weights')
    call require(size(y,2)==1,'ARDRegression requires one target column')
    call ard_fit(self,x,y(:,1))
  end subroutine
  function ard_std(self,x) result(std)
    class(ard_regression), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: std(size(x,1))
    integer, allocatable :: keep(:)
    integer :: j
    call require(allocated(self%sigma_),'ARDRegression is not fitted')
    call check_xy(transpose(x),size(self%coef_))
    keep=pack([(j,j=1,size(self%coef_))],self%lambda_<self%threshold_lambda)
    std=bayesian_posterior_std(x(:,keep),self%sigma_,self%alpha_)
  end function
  subroutine omp_fit(self,x,y)
    class(orthogonal_matching_pursuit), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp) :: xc(size(x,1),size(x,2)),yc(size(y)),xm(size(x,2)),ym
    real(dp) :: residual(size(y)),corr(size(x,2))
    real(dp), allocatable :: s(:),u(:,:),v(:,:),c(:)
    integer :: p,k,j,limit,idx(size(x,2))
    call check_positive_regression(self)
    call centered(x,y,self%fit_intercept,xc,yc,xm,ym); p=size(x,2)
    call require(self%n_nonzero_coefs>=0.and.self%n_nonzero_coefs<=p,'invalid OMP sparsity')
    call require(self%tol>=0.or.self%tol==-1,'OMP tol must be nonnegative or -1')
    limit=self%n_nonzero_coefs
    if(limit==0) limit=max(1,p/10)
    if(self%tol>=0) limit=p
    residual=yc; self%coef_=spread(0._dp,1,p); self%n_iter_=0
    do k=1,limit
      corr=matmul(transpose(xc),residual); j=maxloc(abs(corr),dim=1)
      if(any(idx(:k-1)==j).or.corr(j)**2<epsilon(1._dp)) exit
      idx(k)=j
      if(allocated(s)) deallocate(s,u,v,c)
      allocate(s(k),u(size(y),k),v(k,k),c(k))
      call dense_svd(xc(:,idx(:k)),s,u,v)
      if(minval(s)<=sqrt(epsilon(1._dp))*maxval(s)) exit
      c=matmul(v,matmul(transpose(u),yc)/s)
      self%coef_=0; self%coef_(idx(:k))=c
      residual=yc-matmul(xc,self%coef_); self%n_iter_=k
      if(self%tol>=0.and.sum(residual**2)<=self%tol) exit
    end do
    self%rank_=self%n_iter_; self%intercept_=ym-dot_product(xm,self%coef_)
  end subroutine
  subroutine centered(x,y,fit_intercept,xc,yc,xmean,ymean)
    real(dp), intent(in) :: x(:,:),y(:)
    logical, intent(in) :: fit_intercept
    real(dp), intent(out) :: xc(:,:),yc(:),xmean(:),ymean
    call check_xy(x,size(y)); call check_x(reshape(y,[size(y),1]))
    xmean=0; ymean=0
    if(fit_intercept) then
      xmean=sum(x,dim=1)/size(x,1); ymean=sum(y)/size(y)
    end if
    xc=x-spread(xmean,1,size(x,1)); yc=y-ymean
  end subroutine
  subroutine spectral_fit(self,x,y,alpha)
    class(linear_regression), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:),alpha
    call check_positive_regression(self)
    if(self%positive) then
      call positive_fit_core(self,x,y,alpha)
    else
      call spectral_unconstrained(self,x,y,alpha)
    end if
  end subroutine
  subroutine positive_fit_core(self,x,y,alpha)
    class(linear_regression), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:),alpha
    real(dp) :: xc(size(x,1),size(x,2)),yc(size(y)),xm(size(x,2)),ym
    call require(ieee_is_finite(alpha),'positive linear alpha must be finite')
    call require(alpha>=0,'alpha must be nonnegative')
    call positive_data_check(x,y)
    call centered(x,y,self%fit_intercept,xc,yc,xm,ym)
    call positive_least_squares(xc,yc,alpha,self%coef_)
    self%rank_=0;self%intercept_=ieee_difference(ym,positive_dot(xm,self%coef_))
    call require(ieee_is_finite(self%intercept_),'positive linear intercept exceeds working range')
  end subroutine
  subroutine spectral_unconstrained(self,x,y,alpha)
    class(linear_regression), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:),alpha
    real(dp) :: xc(size(x,1),size(x,2)),yc(size(y)),xm(size(x,2)),ym
    real(dp) :: u(size(x,1),size(x,2)),vals(size(x,2)),vecs(size(x,2),size(x,2))
    real(dp) :: rhs(size(x,2)),projection(size(x,2)),cutoff
    integer :: j,p
    call require(alpha>=0,'alpha must be nonnegative'); p=size(x,2)
    call centered(x,y,self%fit_intercept,xc,yc,xm,ym)
    call dense_svd(xc,vals,u,vecs)
    cutoff=epsilon(1._dp)*max(size(x,1),p)*maxval(vals)
    self%rank_=count(vals>cutoff); projection=matmul(transpose(u),yc)
    do j=1,p
      if(vals(j)>cutoff.or.alpha>0) then
        projection(j)=projection(j)*vals(j)/(vals(j)**2+alpha)
      else
        projection(j)=0
      end if
    end do
    self%coef_=matmul(vecs,projection); self%intercept_=ym-dot_product(xm,self%coef_)
  end subroutine
  subroutine ols_fit(self,x,y)
    class(linear_regression), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    call ols_fit_common(self,reshape(y,[size(y),1]),.false.,dense=x)
  end subroutine
  subroutine ols_fit_dw(self,x,y,sample_weight)
    class(linear_regression),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight(:)
    call ols_direct_only(self)
    call ols_fit_common(self,reshape(y,[size(y),1]),.false.,sample_weight,dense=x)
  end subroutine
  subroutine ols_fit_dws(self,x,y,sample_weight)
    class(linear_regression),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:),sample_weight
    real(dp)::weights(size(x,1))
    weights=sample_weight
    call ols_fit_dw(self,x,y,weights)
  end subroutine
  subroutine ols_fit_sv(self,x,y,sample_weight)
    class(linear_regression),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ols_direct_only(self)
    call ols_fit_common(self,reshape(y,[size(y),1]),.false.,sample_weight,sparse=x)
  end subroutine
  subroutine ols_fit_svs(self,x,y,sample_weight)
    class(linear_regression),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    real(dp)::weights(x%n_rows)
    weights=sample_weight
    call ols_fit_sv(self,x,y,weights)
  end subroutine
  subroutine ols_fit_dm(self,x,y,sample_weight)
    class(linear_regression),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ols_direct_only(self)
    call ols_fit_common(self,y,.true.,sample_weight,dense=x)
  end subroutine
  subroutine ols_fit_dms(self,x,y,sample_weight)
    class(linear_regression),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:),sample_weight
    real(dp)::weights(size(x,1))
    weights=sample_weight
    call ols_fit_dm(self,x,y,weights)
  end subroutine
  subroutine ols_fit_sm(self,x,y,sample_weight)
    class(linear_regression),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ols_direct_only(self)
    call ols_fit_common(self,y,.true.,sample_weight,sparse=x)
  end subroutine
  subroutine ols_fit_sms(self,x,y,sample_weight)
    class(linear_regression),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    real(dp)::weights(x%n_rows)
    weights=sample_weight
    call ols_fit_sm(self,x,y,weights)
  end subroutine
  subroutine ols_direct_only(self)
    class(linear_regression),intent(in)::self
    select type(self)
    type is(linear_regression)
    class default
      call require(.false.,'these LinearRegression overloads require a direct LinearRegression estimator')
    end select
  end subroutine
  subroutine ols_fit_common(self,y,matrix_target,sample_weight,dense,sparse)
    class(linear_regression),intent(inout)::self
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::matrix_target
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(ols_solution)::fit
    if(present(dense))then
      fit=fit_ols_estimator(dense,y,self%fit_intercept,self%positive,sample_weight)
    else
      fit=fit_ols_estimator(sparse,y,self%fit_intercept,self%positive,sample_weight)
    end if
    self%coef_matrix_=fit%coefficients;self%intercepts_=fit%intercept
    self%n_targets_=size(y,2);self%n_features_in_=size(fit%coefficients,2)
    self%matrix_target_=matrix_target;self%rank_=fit%rank;self%least_squares_solver_=fit%solver
    if(allocated(self%singular_))deallocate(self%singular_)
    if(allocated(fit%singular))self%singular_=fit%singular
    if(allocated(self%lsqr_iterations_))deallocate(self%lsqr_iterations_,self%lsqr_stop_code_)
    if(allocated(fit%iterations))then
      self%lsqr_iterations_=fit%iterations;self%lsqr_stop_code_=fit%stop_code
    end if
    self%intercept_=0
    if(allocated(self%coef_))deallocate(self%coef_)
    if(.not.matrix_target)then
      self%coef_=fit%coefficients(1,:);self%intercept_=fit%intercept(1)
    end if
  end subroutine
  function ols_predict_sparse(self,x)result(y)
    class(linear_regression),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    real(dp),allocatable::matrix(:,:)
    call ols_direct_only(self)
    call require(.not.self%matrix_target_,'matrix-target LinearRegression requires predict_matrix')
    call require(allocated(self%coef_),'LinearRegression is not fitted')
    call x%validate();call require(x%n_rows>0,'LinearRegression query must be nonempty')
    call require(x%n_cols==size(self%coef_),'LinearRegression query feature count differs')
    call require(all(ieee_is_finite(x%data)),'LinearRegression query data must be finite')
    matrix=x%matmul(reshape(self%coef_,[size(self%coef_),1]));y=matrix(:,1)+self%intercept_
  end function
  function ols_predict_dm(self,x)result(y)
    class(linear_regression),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    call ols_direct_only(self)
    call require(allocated(self%coef_matrix_),'matrix LinearRegression is not fitted')
    call check_x(x);call require(size(x,2)==size(self%coef_matrix_,2),'LinearRegression query feature count differs')
    if(self%positive)then
      y=matmul(x,transpose(self%coef_matrix_))+spread(self%intercepts_,1,size(x,1))
    else
      y=ols_prediction_product(x,self%coef_matrix_)+spread(self%intercepts_,1,size(x,1))
    endif
  end function
  function ols_predict_sm(self,x)result(y)
    class(linear_regression),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    call ols_direct_only(self)
    call require(allocated(self%coef_matrix_),'matrix LinearRegression is not fitted')
    call x%validate();call require(x%n_rows>0,'LinearRegression query must be nonempty')
    call require(x%n_cols==size(self%coef_matrix_,2),'LinearRegression query feature count differs')
    call require(all(ieee_is_finite(x%data)),'LinearRegression query data must be finite')
    y=x%matmul(transpose(self%coef_matrix_))+spread(self%intercepts_,1,x%n_rows)
  end function
  real(dp)function ols_score_dense(self,x,y)result(value)
    class(linear_regression),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:)
    value=r2_score(y,self%predict(x))
  end function
  real(dp)function ols_score_dw(self,x,y,sample_weight)result(value)
    class(linear_regression),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight(:)
    call ols_direct_only(self)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function ols_score_sv(self,x,y,sample_weight)result(value)
    class(linear_regression),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ols_direct_only(self)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function ols_score_dm(self,x,y,sample_weight)result(value)
    class(linear_regression),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ols_direct_only(self)
    value=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  real(dp)function ols_score_sm(self,x,y,sample_weight)result(value)
    class(linear_regression),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ols_direct_only(self)
    value=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  subroutine ridge_fit(self,x,y)
    class(ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call ridge_fit_common(self,reshape(y,[size(y),1]),.false.,dense=x)
  end subroutine

  subroutine ridge_fit_dw(self,x,y,sample_weight)
    class(ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight(:)
    call ridge_direct_only(self)
    call ridge_fit_common(self,reshape(y,[size(y),1]),.false.,sample_weight,dense=x)
  end subroutine
  subroutine ridge_fit_dws(self,x,y,sample_weight)
    class(ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:),sample_weight
    real(dp)::weights(size(x,1))
    weights=sample_weight
    call ridge_fit_dw(self,x,y,weights)
  end subroutine
  subroutine ridge_fit_sv(self,x,y,sample_weight)
    class(ridge),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ridge_direct_only(self)
    call ridge_fit_common(self,reshape(y,[size(y),1]),.false.,sample_weight,sparse=x)
  end subroutine
  subroutine ridge_fit_svs(self,x,y,sample_weight)
    class(ridge),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    real(dp)::weights(x%n_rows)
    weights=sample_weight
    call ridge_fit_sv(self,x,y,weights)
  end subroutine
  subroutine ridge_fit_dm(self,x,y,sample_weight)
    class(ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ridge_direct_only(self)
    call ridge_fit_common(self,y,.true.,sample_weight,dense=x)
  end subroutine
  subroutine ridge_fit_dms(self,x,y,sample_weight)
    class(ridge),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:),sample_weight
    real(dp)::weights(size(x,1))
    weights=sample_weight
    call ridge_fit_dm(self,x,y,weights)
  end subroutine
  subroutine ridge_fit_sm(self,x,y,sample_weight)
    class(ridge),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ridge_direct_only(self)
    call ridge_fit_common(self,y,.true.,sample_weight,sparse=x)
  end subroutine
  subroutine ridge_fit_sms(self,x,y,sample_weight)
    class(ridge),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    real(dp)::weights(x%n_rows)
    weights=sample_weight
    call ridge_fit_sm(self,x,y,weights)
  end subroutine
  subroutine ridge_direct_only(self)
    class(ridge),intent(in)::self
    select type(self)
    type is(ridge)
    class default
      call require(.false.,'these Ridge overloads require a direct Ridge estimator, not RidgeCV')
    end select
  end subroutine
  subroutine ridge_fit_common(self,y,matrix_target,sample_weight,dense,sparse,rng_state)
    class(ridge),intent(inout)::self
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::matrix_target
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(legacy_random_state),optional,target,intent(inout)::rng_state
    type(ridge_solver_options)::o
    type(ridge_solution)::fit
    real(dp),allocatable::penalty(:)
    o%solver=self%solver;o%tol=self%tol;o%max_iter=self%max_iter
    o%random_state=self%random_state;o%positive=self%positive
    penalty=[self%alpha];if(allocated(self%alpha_per_target))penalty=self%alpha_per_target
    if(present(dense))then
      fit=fit_ridge_estimator(dense,y,penalty,o,self%fit_intercept,sample_weight,rng_state)
    else
      fit=fit_ridge_estimator(sparse,y,penalty,o,self%fit_intercept,sample_weight,rng_state)
    end if
    self%coef_matrix_=fit%coefficients;self%intercepts_=fit%intercept
    self%n_iter_=fit%n_iter;self%native_iterations_=fit%native_iterations;self%stop_code_=fit%stop_code
    if(allocated(self%singular_))deallocate(self%singular_)
    if(allocated(self%lsqr_iterations_))deallocate(self%lsqr_iterations_,self%lsqr_stop_code_)
    self%least_squares_solver_=''
    self%converged_per_target_=fit%converged;self%converged_=all(fit%converged);self%solver_=fit%solver
    self%n_targets_=size(y,2);self%n_features_in_=size(fit%coefficients,2);self%matrix_target_=matrix_target
    self%rank_=0;self%intercept_=0
    if(allocated(self%coef_))deallocate(self%coef_)
    if(.not.matrix_target)then
      self%coef_=fit%coefficients(1,:);self%intercept_=fit%intercept(1)
    end if
  end subroutine
  function ridge_predict_dense(self,x)result(y)
    class(ridge),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp)::y(size(x,1))
    call require(.not.self%matrix_target_,'matrix-target Ridge requires predict_matrix')
    y=linear_predict(self,x)
  end function
  function ridge_predict_sparse(self,x)result(y)
    class(ridge),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    real(dp),allocatable::matrix(:,:)
    call require(.not.self%matrix_target_,'matrix-target Ridge requires predict_matrix')
    call require(allocated(self%coef_),'Ridge is not fitted')
    call x%validate();call require(x%n_rows>0,'Ridge query must be nonempty')
    call require(x%n_cols==size(self%coef_),'Ridge query feature count differs')
    call require(all(ieee_is_finite(x%data)),'Ridge query data must be finite')
    matrix=x%matmul(reshape(self%coef_,[size(self%coef_),1]));y=matrix(:,1)+self%intercept_
  end function
  function ridge_predict_dm(self,x)result(y)
    class(ridge),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    call require(allocated(self%coef_matrix_),'matrix Ridge is not fitted')
    call check_x(x);call require(size(x,2)==size(self%coef_matrix_,2),'Ridge query feature count differs')
    y=matmul(x,transpose(self%coef_matrix_))+spread(self%intercepts_,1,size(x,1))
  end function
  function ridge_predict_sm(self,x)result(y)
    class(ridge),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    call require(allocated(self%coef_matrix_),'matrix Ridge is not fitted')
    call x%validate();call require(x%n_rows>0,'Ridge query must be nonempty')
    call require(x%n_cols==size(self%coef_matrix_,2),'Ridge query feature count differs')
    call require(all(ieee_is_finite(x%data)),'Ridge query data must be finite')
    y=x%matmul(transpose(self%coef_matrix_))+spread(self%intercepts_,1,x%n_rows)
  end function
  real(dp)function ridge_score_dense(self,x,y)result(value)
    class(ridge),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:)
    value=r2_score(y,self%predict(x))
  end function
  real(dp)function ridge_score_dw(self,x,y,sample_weight)result(value)
    class(ridge),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function ridge_score_sv(self,x,y,sample_weight)result(value)
    class(ridge),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function ridge_score_dm(self,x,y,sample_weight)result(value)
    class(ridge),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  real(dp)function ridge_score_sm(self,x,y,sample_weight)result(value)
    class(ridge),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  function linear_predict(self,x) result(y)
    class(linear_regression), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: y(size(x,1))
    integer :: i
    real(dp),allocatable::ols_values(:,:)
    call require(.not.self%matrix_target_,'matrix-target linear model requires predict_matrix')
    call require(allocated(self%coef_),'linear model is not fitted')
    call check_xy(transpose(x),size(self%coef_))
    if(self%positive) then
      do i=1,size(x,1)
        y(i)=ieee_difference(positive_dot(x(i,:),self%coef_),-self%intercept_)
      end do
      call require(all(ieee_is_finite(y)),'positive linear prediction exceeds working range')
    else
      select type(self)
      type is(linear_regression)
        ols_values=ols_prediction_product(x,reshape(self%coef_,[1,size(self%coef_)]));y=ols_values(:,1)+self%intercept_
      class default
        y=matmul(x,self%coef_)+self%intercept_
      end select
    end if
  end function
  real(dp) function linear_score(self,x,y) result(s)
    class(linear_regression), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    s=r2_score(y,self%predict(x))
  end function
  subroutine lasso_fit(self,x,y)
    class(lasso), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    self%l1_ratio=1
    call elastic_fit(self,x,y)
  end subroutine
  subroutine elastic_fit(self,x,y)
    class(elastic_net),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call elastic_estimator_fit(self,reshape(y,[size(y),1]),.false.,dense=x)
  end subroutine
  subroutine elastic_fit_dw(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight(:)
    call elastic_estimator_fit(self,reshape(y,[size(y),1]),.false.,sample_weight,dense=x)
  end subroutine
  subroutine elastic_fit_dws(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:),sample_weight
    ! sklearn 1.6.1 discards any scalar sample_weight for this estimator.
    call elastic_estimator_fit(self,reshape(y,[size(y),1]),.false.,dense=x)
  end subroutine
  subroutine elastic_fit_dm(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call elastic_estimator_fit(self,y,.true.,sample_weight,dense=x)
  end subroutine
  subroutine elastic_fit_dms(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:),sample_weight
    ! sklearn 1.6.1 discards any scalar sample_weight for this estimator.
    call elastic_estimator_fit(self,y,.true.,dense=x)
  end subroutine
  subroutine elastic_fit_sv(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call elastic_estimator_fit(self,reshape(y,[size(y),1]),.false.,sample_weight,sparse=x)
  end subroutine
  subroutine elastic_fit_svs(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    ! sklearn 1.6.1 discards any scalar sample_weight for this estimator.
    call elastic_estimator_fit(self,reshape(y,[size(y),1]),.false.,sparse=x)
  end subroutine
  subroutine elastic_fit_sm(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call elastic_estimator_fit(self,y,.true.,sample_weight,sparse=x)
  end subroutine
  subroutine elastic_fit_sms(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    ! sklearn 1.6.1 discards any scalar sample_weight for this estimator.
    call elastic_estimator_fit(self,y,.true.,sparse=x)
  end subroutine
  subroutine elastic_fit_cv(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call x%validate();call require(all(ieee_is_finite(x%data)),'coordinate CSC data must be finite')
    call elastic_estimator_fit(self,reshape(y,[size(y),1]),.false.,sample_weight,sparse=csr_from_csc(x))
  end subroutine
  subroutine elastic_fit_cvs(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight
    call x%validate();call require(all(ieee_is_finite(x%data)),'coordinate CSC data must be finite')
    call elastic_estimator_fit(self,reshape(y,[size(y),1]),.false.,sparse=csr_from_csc(x))
  end subroutine
  subroutine elastic_fit_cm(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call x%validate();call require(all(ieee_is_finite(x%data)),'coordinate CSC data must be finite')
    call elastic_estimator_fit(self,y,.true.,sample_weight,sparse=csr_from_csc(x))
  end subroutine
  subroutine elastic_fit_cms(self,x,y,sample_weight)
    class(elastic_net),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),intent(in)::sample_weight
    call x%validate();call require(all(ieee_is_finite(x%data)),'coordinate CSC data must be finite')
    call elastic_estimator_fit(self,y,.true.,sparse=csr_from_csc(x))
  end subroutine
  function elastic_predict_sparse(self,x)result(y)
    class(elastic_net),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    real(dp),allocatable::matrix(:,:)
    call require(.not.self%matrix_target_,'matrix-target coordinate estimator requires predict_matrix')
    call require(allocated(self%coef_),'coordinate estimator is not fitted')
    call x%validate();call require(x%n_rows>0,'coordinate estimator query must be nonempty')
    call require(x%n_cols==size(self%coef_),'coordinate estimator query feature count differs')
    call require(all(ieee_is_finite(x%data)),'coordinate estimator query data must be finite')
    matrix=x%matmul(reshape(self%coef_,[size(self%coef_),1]));y=matrix(:,1)+self%intercept_
  end function
  function elastic_predict_dm(self,x)result(y)
    class(elastic_net),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    call require(allocated(self%coef_matrix_),'matrix coordinate estimator is not fitted')
    call check_x(x);call require(size(x,2)==size(self%coef_matrix_,2),'coordinate estimator query feature count differs')
    y=matmul(x,transpose(self%coef_matrix_))+spread(self%intercepts_,1,size(x,1))
  end function
  function elastic_predict_sm(self,x)result(y)
    class(elastic_net),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    call require(allocated(self%coef_matrix_),'matrix coordinate estimator is not fitted')
    call x%validate();call require(x%n_rows>0,'coordinate estimator query must be nonempty')
    call require(x%n_cols==size(self%coef_matrix_,2),'coordinate estimator query feature count differs')
    call require(all(ieee_is_finite(x%data)),'coordinate estimator query data must be finite')
    y=x%matmul(transpose(self%coef_matrix_))+spread(self%intercepts_,1,x%n_rows)
  end function
  real(dp)function elastic_score_dw(self,x,y,sample_weight)result(value)
    class(elastic_net),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function elastic_score_sv(self,x,y,sample_weight)result(value)
    class(elastic_net),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function elastic_score_dm(self,x,y,sample_weight)result(value)
    class(elastic_net),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  real(dp)function elastic_score_sm(self,x,y,sample_weight)result(value)
    class(elastic_net),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  function elastic_predict_cv(self,x)result(y)
    class(elastic_net),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    y=self%predict(csr_from_csc(x))
  end function
  real(dp)function elastic_score_cv(self,x,y,sample_weight)result(value)
    class(elastic_net),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  function elastic_predict_cm(self,x)result(y)
    class(elastic_net),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    y=self%predict_matrix(csr_from_csc(x))
  end function
  real(dp)function elastic_score_cm(self,x,y,sample_weight)result(value)
    class(elastic_net),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  subroutine elastic_estimator_fit(self,y,matrix_target,sample_weight,dense,sparse,rng_state)
    class(elastic_net),intent(inout)::self
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::matrix_target
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(legacy_random_state),optional,target,intent(inout)::rng_state
    type(coordinate_path_options)::control
    type(coordinate_path_result)::path
    type(csr_matrix)::work
    type(ieee_status_type)::status
    real(dp),allocatable::weights(:),xm(:),ym(:),a(:,:),b(:,:),initial(:,:),coef(:,:),gaps(:),variance(:),scales(:)
    integer,allocatable::iterations(:)
    logical,allocatable::converged(:)
    real(dp)::mass,factor
    integer::n,p,t,i,j
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    select type(self)
    type is(elastic_net)
    type is(lasso);self%l1_ratio=1
    class default
      call require(.false.,'these coordinate-estimator overloads require ElasticNet or Lasso, not CV subclasses')
    end select
    call require(all(ieee_is_finite([self%alpha,self%l1_ratio,self%tol])),'coordinate estimator controls must be finite')
    call require(self%alpha>=0.and.self%l1_ratio>=0.and.self%l1_ratio<=1,'invalid coordinate estimator penalties')
    call require(self%max_iter>0.and.self%tol>=0,'invalid coordinate estimator iteration controls')
    call require(self%selection=='cyclic'.or.self%selection=='random','invalid coordinate estimator selection')
    call require(self%precompute_mode=='false'.or.self%precompute_mode=='true','coordinate estimator precompute_mode must be false or true')
    if(.not.present(rng_state))call require(self%random_state>=0,'coordinate estimator random_state must be nonnegative')
    call check_x(y);n=size(y,1);t=size(y,2)
    if(present(dense))then
      call check_xy(dense,n);p=size(dense,2)
    else
      call require(present(sparse),'coordinate estimator design is absent')
      work=csr_active_prefix(sparse);call work%validate();p=work%n_cols
      call require(work%n_rows==n.and.p>0,'coordinate estimator sparse shape mismatch')
      call require(all(ieee_is_finite(work%data)),'coordinate estimator sparse values must be finite')
    end if
    allocate(weights(n));weights=1
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'coordinate estimator weight count mismatch')
      call require(all(ieee_is_finite(sample_weight)),'coordinate estimator weights must be finite')
      mass=numpy_sum(sample_weight);call require(mass/=0,'coordinate estimator weights must have nonzero total')
      factor=ieee_quotient(real(n,dp),mass)
      do i=1,n;weights(i)=ieee_product(sample_weight(i),factor);end do
      call require(all(ieee_is_finite(weights)),'normalized coordinate weights must be finite')
    end if
    allocate(xm(p),ym(t),scales(p),initial(t,p),coef(t,p),gaps(t),iterations(t),converged(t));xm=0;ym=0;scales=1;initial=0;b=y
    if(self%fit_intercept)then
      if(present(sample_weight))then
        mass=numpy_sum(weights)
        do j=1,t;ym(j)=ieee_quotient(numpy_sum(y(:,j)*weights),mass);end do
      else
        do j=1,t;ym(j)=ieee_quotient(numpy_sum(y(:,j)),real(n,dp));end do
      end if
      if(present(dense))then
        do j=1,p
          if(present(sample_weight))then;xm(j)=ieee_quotient(numpy_sum(dense(:,j)*weights),mass)
          else;xm(j)=ieee_quotient(numpy_sum(dense(:,j)),real(n,dp));end if
        end do
      else
        if(present(sample_weight))then;call mean_variance_axis(work,0,xm,variance,weights)
        else;call mean_variance_axis(work,0,xm,variance);end if
      end if
      b=b-spread(ym,1,n)
    end if
    if(self%warm_start)then
      if(self%matrix_target_.and.allocated(self%coef_matrix_))then
        call require(all(shape(self%coef_matrix_)==[t,p]),'coordinate warm coefficient shape mismatch')
        initial=self%coef_matrix_
      else if(allocated(self%coef_))then
        call require(t==1.and.size(self%coef_)==p,'coordinate warm coefficient shape mismatch')
        initial(1,:)=self%coef_
      end if
    end if
    control%l1_ratio=self%l1_ratio;control%positive=self%positive;control%tol=self%tol
    control%max_iter=self%max_iter;control%selection=self%selection;control%random_state=self%random_state;control%precompute=self%precompute_mode
    if(present(dense))then
      a=dense-spread(xm,1,n)
      if(present(sample_weight))then
        do i=1,n
          factor=sqrt(weights(i));a(i,:)=a(i,:)*factor;b(i,:)=b(i,:)*factor
        end do
      end if
    end if
    do j=1,t
      if(present(dense))then
        path=enet_path(a,b(:,j),control,[self%alpha],initial(j,:),rng_state=rng_state)
      else if(present(sample_weight))then
        path=enet_path(work,b(:,j),control,[self%alpha],initial(j,:),sample_weight=weights,x_offset=xm,x_scale=scales,rng_state=rng_state)
      else
        path=enet_path(work,b(:,j),control,[self%alpha],initial(j,:),x_offset=xm,x_scale=scales,rng_state=rng_state)
      end if
      coef(j,:)=path%coefficients(1,:,1);gaps(j)=path%dual_gaps(1);iterations(j)=path%n_iter(1);converged(j)=path%converged(1)
    end do
    self%coef_matrix_=coef;self%intercepts_=ym-matmul(coef,xm)
    call require(all(ieee_is_finite(coef)).and.all(ieee_is_finite(self%intercepts_)),'coordinate descent returned nonfinite parameters')
    self%n_features_in_=p;self%n_targets_=t;self%matrix_target_=matrix_target;self%rank_=0
    if(allocated(self%coef_))deallocate(self%coef_)
    self%intercept_=0
    if(.not.matrix_target)then;self%coef_=coef(1,:);self%intercept_=self%intercepts_(1);end if
    self%dual_gaps_=gaps;self%dual_gap_=gaps(1);self%n_iter_per_target_=iterations;self%n_iter_=maxval(iterations)
    self%converged_per_target_=converged;self%converged_=all(converged)
    call ieee_set_status(status)
  end subroutine
  subroutine lasso_cv_fit(self,x,y)
    class(lasso_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    self%l1_ratios=[1._dp]; self%l1_ratio=1
    call elastic_cv_fit(self,x,y)
  end subroutine

  subroutine elastic_cv_fit(self,x,y)
    class(elastic_net_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call coordinate_cv_solve(self,y,dense=x)
  end subroutine
  subroutine coordinate_cv_dw(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight(:)
    call coordinate_cv_solve(self,y,sample_weight,dense=x)
  end subroutine
  subroutine coordinate_cv_dws(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight
    call coordinate_cv_solve(self,y,dense=x)
  end subroutine
  subroutine coordinate_cv_dm(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'coordinate CV requires one response; use MultiTask models for multiple responses')
    call coordinate_cv_solve(self,y(:,1),sample_weight,dense=x)
  end subroutine
  subroutine coordinate_cv_dms(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),intent(in)::sample_weight
    call require(size(y,2)==1,'coordinate CV requires one response; use MultiTask models for multiple responses')
    call coordinate_cv_solve(self,y(:,1),dense=x)
  end subroutine
  subroutine coordinate_cv_sv(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call coordinate_cv_solve(self,y,sample_weight,sparse=x)
  end subroutine
  subroutine coordinate_cv_svs(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight
    call coordinate_cv_solve(self,y,sparse=x)
  end subroutine
  subroutine coordinate_cv_sm(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'coordinate CV requires one response; use MultiTask models for multiple responses')
    call coordinate_cv_solve(self,y(:,1),sample_weight,sparse=x)
  end subroutine
  subroutine coordinate_cv_sms(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),intent(in)::sample_weight
    call require(size(y,2)==1,'coordinate CV requires one response; use MultiTask models for multiple responses')
    call coordinate_cv_solve(self,y(:,1),sparse=x)
  end subroutine
  subroutine coordinate_cv_cv(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call x%validate();call require(all(ieee_is_finite(x%data)),'coordinate CV CSC data must be finite')
    call coordinate_cv_solve(self,y,sample_weight,sparse=csr_from_csc(x))
  end subroutine
  subroutine coordinate_cv_cvs(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),intent(in)::sample_weight
    call x%validate();call require(all(ieee_is_finite(x%data)),'coordinate CV CSC data must be finite')
    call coordinate_cv_solve(self,y,sparse=csr_from_csc(x))
  end subroutine
  subroutine coordinate_cv_cm(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y,2)==1,'coordinate CV requires one response; use MultiTask models for multiple responses')
    call x%validate();call require(all(ieee_is_finite(x%data)),'coordinate CV CSC data must be finite')
    call coordinate_cv_solve(self,y(:,1),sample_weight,sparse=csr_from_csc(x))
  end subroutine
  subroutine coordinate_cv_cms(self,x,y,sample_weight)
    class(elastic_net_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),intent(in)::sample_weight
    call require(size(y,2)==1,'coordinate CV requires one response; use MultiTask models for multiple responses')
    call x%validate();call require(all(ieee_is_finite(x%data)),'coordinate CV CSC data must be finite')
    call coordinate_cv_solve(self,y(:,1),sparse=csr_from_csc(x))
  end subroutine
  function coordinate_cv_path(self,y,ratio,alphas,xm,ym,sample_weight,dense,sparse,normalize)result(fit)
    class(elastic_net_cv),intent(in)::self
    real(dp),intent(in)::y(:),ratio
    real(dp),optional,intent(in)::alphas(:),sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    logical,optional,intent(in)::normalize
    real(dp),allocatable,intent(out)::xm(:)
    real(dp),intent(out)::ym
    type(coordinate_path_result)::fit
    type(coordinate_path_options)::control
    real(dp),allocatable::weights(:),a(:,:),target(:),variance(:),scales(:)
    real(dp)::mass,factor,total
    logical::rescale
    integer::n,p,i,j
    n=size(y);if(present(dense))then;p=size(dense,2);else;p=sparse%n_cols;end if
    rescale=.true.;if(present(normalize))rescale=normalize
    weights=spread(1._dp,1,n)
    if(present(sample_weight))then
      weights=sample_weight
      if(rescale)weights=weights*(real(n,dp)/numpy_sum(weights))
    end if
    allocate(xm(p),scales(p));xm=0;ym=0;scales=1;target=y
    if(self%fit_intercept)then
      mass=real(n,dp);if(present(sample_weight))mass=numpy_sum(weights)
      if(present(sample_weight))then;ym=numpy_sum(y*weights)/mass
      else;ym=numpy_sum(y)/mass;end if
      if(present(dense))then
        do j=1,p
          ! Fold row selection produces C-order Source arrays before preprocessing.
          total=0
          do i=1,n
            if(present(sample_weight))then;total=total+dense(i,j)*weights(i)
            else;total=total+dense(i,j);end if
          end do
          xm(j)=total/mass
        end do
      else
        if(present(sample_weight))then;call mean_variance_axis(sparse,0,xm,variance,weights)
        else;call mean_variance_axis(sparse,0,xm,variance);end if
      end if
      target=target-ym
    end if
    control%l1_ratio=ratio;control%tol=self%tol;control%max_iter=self%max_iter
    control%selection=self%selection;control%random_state=self%random_state;control%positive=self%positive;control%precompute=self%precompute
    if(present(dense))then
      a=dense-spread(xm,1,n)
      if(present(sample_weight))then
        do i=1,n
          factor=sqrt(weights(i));a(i,:)=a(i,:)*factor;target(i)=target(i)*factor
        end do
      end if
      fit=enet_path(a,target,control,alphas)
    else if(present(sample_weight))then
      fit=enet_path(sparse,target,control,alphas,sample_weight=weights,x_offset=xm,x_scale=scales)
    else
      fit=enet_path(sparse,target,control,alphas,x_offset=xm,x_scale=scales)
    end if
  end function
  function coordinate_cv_grid(self,y,ratios,sample_weight,dense,sparse)result(grid)
    class(elastic_net_cv),intent(in)::self
    real(dp),intent(in)::y(:),ratios(:)
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    real(dp),allocatable::grid(:,:),xm(:),variance(:),target(:),weighted_y(:),cross(:),a(:,:)
    real(dp)::mass,ym,maximum
    integer::n,p,j,k,r,i
    n=size(y);if(present(dense))then;p=size(dense,2);else;p=sparse%n_cols;end if
    allocate(xm(p));xm=0;ym=0;mass=real(n,dp);target=y
    if(present(sample_weight))mass=numpy_sum(sample_weight)
    if(self%fit_intercept)then
      if(present(sample_weight))then;ym=numpy_sum(y*sample_weight)/mass
      else;ym=numpy_sum(y)/mass;end if
      if(present(dense))then
        do j=1,p
          if(present(sample_weight))then;xm(j)=numpy_sum(dense(:,j)*sample_weight)/mass
          else;xm(j)=numpy_sum(dense(:,j))/mass;end if
        end do
      else
        if(present(sample_weight))then;call mean_variance_axis(sparse,0,xm,variance,sample_weight)
        else;call mean_variance_axis(sparse,0,xm,variance);end if
      end if
      target=target-ym
    end if
    weighted_y=target;if(present(sample_weight))weighted_y=weighted_y*sample_weight
    if(present(dense))then
      a=dense-spread(xm,1,n);cross=matmul(transpose(a),weighted_y)
    else
      allocate(cross(p));cross=0
      do i=1,n
        do k=sparse%indptr(i),sparse%indptr(i+1)-1
          j=sparse%indices(k);cross(j)=cross(j)+sparse%data(k)*weighted_y(i)
        end do
      end do
      cross=cross-numpy_sum(weighted_y)*xm
    end if
    allocate(grid(self%n_alphas,size(ratios)))
    do r=1,size(ratios)
      maximum=maxval(sqrt(cross**2))/(mass*ratios(r))
      if(maximum<=1.e-15_dp)then;grid(:,r)=1.e-15_dp
      else
        do k=1,self%n_alphas
          if(self%n_alphas==1)then;grid(k,r)=maximum
          else;grid(k,r)=10._dp**(log10(maximum)+(k-1)*(log10(maximum*self%eps)-log10(maximum))/(self%n_alphas-1));end if
        end do
        grid(1,r)=maximum;if(self%n_alphas>1)grid(self%n_alphas,r)=maximum*self%eps
      end if
    end do
  end function
  subroutine coordinate_cv_solve(self,y,sample_weight,dense,sparse)
    class(elastic_net_cv),intent(inout)::self
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(ieee_status_type)::status
    type(coordinate_path_result)::path
    type(index_split),allocatable::folds(:)
    type(elastic_net)::model
    type(csr_matrix)::work,train_x,test_x
    real(dp),allocatable::ratios(:),grid(:),xm(:),coefs(:,:),prediction(:,:),residual(:),fold_weights(:)
    integer,allocatable::indices(:),train(:),test(:),order(:)
    real(dp)::ym,total,mse,best,ratio_mse
    integer::n,p,na,nr,r,f,a,i,first,last,fold_size,best_a,best_r,nfolds,ratio_a
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    n=size(y);call check_x(reshape(y,[n,1]))
    if(present(dense))then;call check_xy(dense,n);p=size(dense,2)
    else
      work=csr_active_prefix(sparse);call work%validate();p=work%n_cols
      call require(work%n_rows==n.and.p>0,'coordinate CV sparse shape mismatch')
      call require(all(ieee_is_finite(work%data)),'coordinate CV sparse values must be finite')
    end if
    if(allocated(self%splits))then
      folds=self%splits
      call require(size(folds)>0,'coordinate CV needs at least one split')
    else
      call require(self%cv>=2.and.self%cv<=n,'invalid coordinate CV fold count')
      allocate(folds(self%cv));indices=[(i,i=1,n)];first=1
      do f=1,self%cv
        fold_size=n/self%cv;if(f<=mod(n,self%cv))fold_size=fold_size+1
        last=first+fold_size-1;folds(f)%test=indices(first:last)
        folds(f)%train=pack(indices,indices<first.or.indices>last);first=last+1
      end do
    end if
    nfolds=size(folds)
    do f=1,nfolds
      call require(allocated(folds(f)%train).and.allocated(folds(f)%test),'coordinate CV split indices are unallocated')
      call require(size(folds(f)%train)>0.and.size(folds(f)%test)>0,'coordinate CV split indices must be nonempty')
      call require(all(folds(f)%train>=1).and.all(folds(f)%train<=n).and. &
        all(folds(f)%test>=1).and.all(folds(f)%test<=n),'coordinate CV split index is out of bounds')
    end do
    call require(ieee_is_finite(self%tol).and.self%tol>=0.and.self%max_iter>0,'invalid coordinate CV iteration controls')
    call require(self%random_state>=0,'coordinate CV random_state must be nonnegative')
    call require(self%selection=='cyclic'.or.self%selection=='random','invalid coordinate CV selection')
    call require(any(self%precompute==[character(16)::'auto','true','false']),'invalid coordinate CV precompute')
    call require(ieee_is_finite(self%eps).and.self%eps>0.and.self%n_alphas>=1,'invalid coordinate CV grid controls')
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'coordinate CV sample weight count mismatch')
      call require(all(ieee_is_finite(sample_weight)),'coordinate CV sample weights must be finite')
      call require(numpy_sum(sample_weight)/=0,'coordinate CV weights must have nonzero total')
    end if
    ratios=[self%l1_ratio];if(allocated(self%l1_ratios))ratios=self%l1_ratios
    select type(self)
    type is(lasso_cv);ratios=[1._dp];self%l1_ratios=ratios;self%l1_ratio=1
    end select
    call require(size(ratios)>0,'coordinate CV ratio grid must be nonempty')
    call require(all(ieee_is_finite(ratios)),'coordinate CV ratios must be finite')
    call require(all(ratios>=0).and.all(ratios<=1),'coordinate CV ratios must lie in [0,1]')
    nr=size(ratios)
    if(allocated(self%alphas))then
      call require(size(self%alphas)>0,'coordinate CV alpha grid must be nonempty')
      call require(all(ieee_is_finite(self%alphas)).and.all(self%alphas>=0),'coordinate CV alphas must be finite and nonnegative')
      order=argsort(-self%alphas);grid=self%alphas(order);na=size(grid)
      if(allocated(self%alphas_))deallocate(self%alphas_)
      self%alphas_=spread(grid,2,nr)
    else
      call require(all(ratios>0),'automatic coordinate CV grid requires positive ratios')
      if(present(dense))then;self%alphas_=coordinate_cv_grid(self,y,ratios,sample_weight,dense=dense)
      else;self%alphas_=coordinate_cv_grid(self,y,ratios,sample_weight,sparse=work);end if
      na=self%n_alphas
    end if
    if(allocated(self%mse_path_))deallocate(self%mse_path_)
    allocate(self%mse_path_(na,nfolds,nr));self%all_cv_converged_=.true.
    do r=1,nr
      do f=1,nfolds
        test=folds(f)%test;train=folds(f)%train;fold_size=size(test)
        if(present(sample_weight))then
          fold_weights=sample_weight(train)
          call require(numpy_sum(fold_weights)/=0.and.numpy_sum(sample_weight(test))/=0,'coordinate CV fold weights have zero total')
        end if
        if(present(dense))then
          if(present(sample_weight))then;path=coordinate_cv_path(self,y(train),ratios(r),self%alphas_(:,r),xm,ym,fold_weights,dense=dense(train,:))
          else;path=coordinate_cv_path(self,y(train),ratios(r),self%alphas_(:,r),xm,ym,dense=dense(train,:));end if
          coefs=path%coefficients(1,:,:);prediction=matmul(dense(test,:),coefs)
        else
          train_x=ransac_csr_rows(work,train);test_x=ransac_csr_rows(work,test)
          if(present(sample_weight))then;path=coordinate_cv_path(self,y(train),ratios(r),self%alphas_(:,r),xm,ym,fold_weights,sparse=train_x)
          else;path=coordinate_cv_path(self,y(train),ratios(r),self%alphas_(:,r),xm,ym,sparse=train_x);end if
          coefs=path%coefficients(1,:,:);prediction=test_x%matmul(coefs)
        end if
        self%all_cv_converged_=self%all_cv_converged_.and.all(path%converged)
        do a=1,na
          residual=prediction(:,a)-y(test);residual=residual+(ym-dot_product(xm,coefs(:,a)));residual=residual**2
          if(present(sample_weight))residual=residual*sample_weight(test)
          if(na==1)then;total=numpy_sum(residual)
          else
            total=0;do i=1,size(residual);total=total+residual(i);end do
          end if
          if(present(sample_weight))then;self%mse_path_(a,f,r)=total/numpy_sum(sample_weight(test))
          else;self%mse_path_(a,f,r)=total/fold_size;end if
        end do
      end do
    end do
    best=ieee_value(0._dp,ieee_positive_inf);best_a=0;best_r=0
    do r=1,nr
      do a=1,na
        mse=0;do f=1,nfolds;mse=mse+self%mse_path_(a,f,r);end do;mse=mse/nfolds
        ! NumPy argmin selects the first NaN within a ratio. The outer
        ! comparison then skips that entire ratio, even if other alphas are finite.
        if(a==1)then;ratio_mse=mse;ratio_a=a
        else if(ieee_is_nan(mse))then
          if(.not.ieee_is_nan(ratio_mse))then;ratio_mse=mse;ratio_a=a;end if
        else if(mse<ratio_mse)then;ratio_mse=mse;ratio_a=a;end if
      end do
      if(ratio_mse<best)then;best=ratio_mse;best_a=ratio_a;best_r=r;end if
    end do
    call require(best_a>0,'coordinate CV cannot select from nonfinite fold errors')
    self%best_mse_=best;self%alpha_=self%alphas_(best_a,best_r);self%l1_ratio_=ratios(best_r)
    model%alpha=self%alpha_;model%l1_ratio=self%l1_ratio_;model%fit_intercept=self%fit_intercept;model%positive=self%positive
    model%tol=self%tol;model%max_iter=self%max_iter;model%selection=self%selection;model%random_state=self%random_state
    if(self%precompute/='auto')model%precompute_mode=self%precompute
    if(present(dense))then
      if(present(sample_weight))then;call model%fit(dense,y,sample_weight)
      else;call model%fit(dense,y);end if
    else;call model%fit(work,y,sample_weight);end if
    self%elastic_net=model
    call ieee_set_status(status)
  end subroutine
  subroutine logistic_fit(self,x,y,sample_weight)
    class(logistic_regression), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp),allocatable::initial_coef(:,:),initial_intercept(:)
    if(self%warm_start.and.self%solver/='liblinear')call logistic_warm_initial(self,size(x,2),size(unique_labels(y)),initial_coef,initial_intercept)
    call logistic_fit_core(self,x,y,sample_weight,initial_coef,initial_intercept)
  end subroutine
  subroutine logistic_fit_csr(self,x,y,sample_weight)
    class(logistic_regression),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::initial_coef(:,:),initial_intercept(:)
    if(self%solver=='liblinear')then
      call logistic_fit_liblinear(self,y,sample_weight,sparse=x);return
    end if
    call require(.not.self%dual,'dual logistic fitting requires liblinear')
    call require((self%solver=='lbfgs'.or.self%solver=='newton-cg'.or.self%solver=='newton-cholesky'.or.self%solver=='sag'.or.self%solver=='saga'),'CSR LogisticRegression fitting requires an iterative logistic solver')
    if(self%warm_start)call logistic_warm_initial(self,x%n_cols,size(unique_labels(y)),initial_coef,initial_intercept)
    call logistic_fit_lbfgs(self,y,sample_weight,sparse=x,initial_coef=initial_coef,initial_intercept=initial_intercept)
  end subroutine
  subroutine logistic_liblinear_controls(self)
    class(logistic_regression),intent(in)::self
    call require(.not.ieee_is_nan(self%c),'LIBLINEAR logistic C must not be NaN')
    call require(self%c>0,'LIBLINEAR logistic C must be positive')
    call require(ieee_is_finite(self%tol),'LIBLINEAR logistic tolerance must be finite')
    call require(self%tol>0.and.self%max_iter>=0,'invalid LIBLINEAR logistic controls')
    call require(self%random_state>=0,'LIBLINEAR logistic random_state must be nonnegative')
    call require(self%penalty=='l1'.or.self%penalty=='l2','LIBLINEAR logistic supports l1 or l2 penalty')
    call require(.not.self%dual.or.self%penalty=='l2','LIBLINEAR logistic dual requires l2 penalty')
    call require(self%multi_class=='auto'.or.self%multi_class=='ovr','LIBLINEAR logistic does not support multinomial')
    call require(.not.self%fit_intercept.or.(ieee_is_finite(self%intercept_scaling).and.self%intercept_scaling>0), &
      'LIBLINEAR logistic intercept_scaling must be positive')
  end subroutine
  subroutine logistic_fit_liblinear(self,y,sample_weight,dense,sparse,seed_stream)
    class(logistic_regression),intent(inout)::self
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(legacy_random_state),optional,intent(inout)::seed_stream
    type(csr_matrix)::x,grouped
    type(legacy_random_state)::rng,seeds
    real(dp),allocatable::weight(:),factors(:),target(:),cost(:),w(:)
    integer,allocatable::encoded(:),active_classes(:),rows(:),selected(:)
    integer::n,p,k,i,j,head,heads,offset,a,b,q,entries,solver
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    call logistic_liblinear_controls(self)
    call require(present(dense).neqv.present(sparse),'LIBLINEAR logistic requires exactly one matrix')
    if(present(dense))then
      call check_xy(dense,size(y));x=csr_from_dense(dense)
    else
      call sparse%validate();x=sparse
      call require(x%n_rows==size(y).and.x%n_rows>0.and.x%n_cols>0,'LIBLINEAR logistic CSR shape mismatch')
      call require(all(ieee_is_finite(x%data)),'LIBLINEAR logistic features must be finite')
    end if
    n=x%n_rows;p=x%n_cols
    call require(p<huge(1).or..not.self%fit_intercept,'LIBLINEAR logistic synthetic feature exceeds capacity')
    q=p+merge(1,0,self%fit_intercept)
    self%classes_=unique_labels(y);k=size(self%classes_)
    call require(k>=2,'LIBLINEAR logistic requires at least two classes')
    encoded=[(label_index(self%classes_,y(i)),i=1,n)]
    weight=spread(1._dp,1,n)
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'LIBLINEAR logistic sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'LIBLINEAR logistic sample weights must be finite')
      weight=sample_weight
    end if
    call require(any(weight>0),'LIBLINEAR logistic needs positive sample weight')
    call require(any(self%class_weight_mode==[character(8)::'none','balanced','custom']),'invalid LIBLINEAR class weight mode')
    factors=spread(1._dp,1,k)
    if(self%class_weight_mode=='balanced')factors=compute_class_weight(self%classes_,y,mode='balanced')
    if(self%class_weight_mode=='custom')factors=compute_class_weight(self%classes_,y,class_weight=self%class_weights)
    active_classes=pack([(i,i=1,k)],[(any(weight>0.and.encoded==i),i=1,k)])
    allocate(rows(count(weight>0)));offset=0
    do j=1,size(active_classes)
      selected=pack([(i,i=1,n)],weight>0.and.encoded==active_classes(j))
      rows(offset+1:offset+size(selected))=selected;offset=offset+size(selected)
    end do
    call require(int(size(x%data),int64)+size(rows,kind=int64)<=huge(entries),'LIBLINEAR logistic sparse storage exceeds capacity')
    grouped%n_rows=size(rows);grouped%n_cols=q;allocate(grouped%indptr(size(rows)+1));grouped%indptr(1)=1
    do i=1,size(rows)
      grouped%indptr(i+1)=grouped%indptr(i)+x%indptr(rows(i)+1)-x%indptr(rows(i))+merge(1,0,self%fit_intercept)
    end do
    entries=grouped%indptr(size(rows)+1)-1;allocate(grouped%indices(entries),grouped%data(entries));offset=0
    do i=1,size(rows)
      a=x%indptr(rows(i));b=x%indptr(rows(i)+1)-1
      grouped%indices(offset+1:offset+b-a+1)=x%indices(a:b);grouped%data(offset+1:offset+b-a+1)=x%data(a:b)
      offset=offset+b-a+1
      if(self%fit_intercept)then
        offset=offset+1;grouped%indices(offset)=q;grouped%data(offset)=self%intercept_scaling
      end if
    end do
    if(present(seed_stream))then
      call rng%seed(seed_stream%integer_index(huge(1))-1)
    else
      call seeds%seed(self%random_state);call rng%seed(seeds%integer_index(huge(1))-1)
    end if
    solver=0;if(self%penalty=='l1')solver=6
    if(self%dual)solver=7
    heads=size(active_classes);if(heads<=2)heads=1
    self%coef_=spread(spread(0._dp,1,heads),2,p);self%intercept_=spread(0._dp,1,heads)
    self%n_iter_per_class_=spread(0,1,heads);self%converged_per_class_=spread(.false.,1,heads)
    if(allocated(self%optimization_messages_))deallocate(self%optimization_messages_)
    allocate(self%optimization_messages_(heads))
    do head=1,heads
      if(size(active_classes)==2)then
        target=merge(1._dp,-1._dp,encoded(rows)==active_classes(2))
        call glm_suspend_ieee(halting,raised)
        cost=weight(rows)*(self%c*factors(encoded(rows)))
      else
        target=merge(1._dp,-1._dp,encoded(rows)==active_classes(head))
        call glm_suspend_ieee(halting,raised)
        cost=weight(rows)*(self%c*merge(factors(active_classes(head)),1._dp,encoded(rows)==active_classes(head)))
      end if
      call logistic_liblinear_solve(grouped,target,cost,solver,self%tol,self%max_iter,rng,w, &
        self%n_iter_per_class_(head),self%converged_per_class_(head))
      self%coef_(head,:)=w(:p)
      if(self%fit_intercept)self%intercept_(head)=self%intercept_scaling*w(q)
      call glm_restore_ieee(halting,raised)
      self%optimization_messages_(head)='LIBLINEAR logistic converged'
      if(.not.self%converged_per_class_(head))self%optimization_messages_(head)='LIBLINEAR logistic iteration limit'
    end do
    self%n_iter_=maxval(self%n_iter_per_class_);self%converged_=all(self%converged_per_class_)
    self%optimization_message_='LIBLINEAR logistic converged'
    if(.not.self%converged_)self%optimization_message_='LIBLINEAR logistic iteration limit'
    self%solver_used_='liblinear';self%multi_class_used_='ovr'
  end subroutine
  subroutine logistic_warm_initial(self,p,k,coef,intercept)
    ! sklearn 1.6.1 LogisticRegression.fit/_logistic_regression_path (BSD).
    ! Copy before fitting: the solver replaces the public coefficient arrays.
    class(logistic_regression),intent(in)::self
    integer,intent(in)::p,k
    real(dp),allocatable,intent(out)::coef(:,:),intercept(:)
    real(dp),allocatable::packed(:,:)
    integer::rows,old_rows,columns
    logical::joint
    if(.not.allocated(self%coef_))return
    call require(p>0.and.k>=2,'logistic warm fit requires features and at least two classes')
    rows=k;if(k==2)rows=1
    joint=self%multi_class=='multinomial'.or.(self%multi_class=='auto'.and.k>2)
    old_rows=size(self%coef_,1);columns=size(self%coef_,2)+merge(1,0,self%fit_intercept)
    if(joint)then
      call require(old_rows==rows,'logistic warm multinomial coefficient row mismatch')
    else
      call require(old_rows>=rows,'logistic warm OvR coefficient row mismatch')
    end if
    call require(columns==p.or.columns==p+merge(1,0,self%fit_intercept),'logistic warm coefficient feature mismatch')
    allocate(packed(rows,columns));packed(:,:size(self%coef_,2))=self%coef_(:rows,:)
    if(self%fit_intercept)then
      call require(allocated(self%intercept_),'logistic warm intercepts are missing')
      call require(size(self%intercept_)==old_rows,'logistic warm intercept row mismatch')
      packed(:,columns)=self%intercept_(:rows)
    end if
    coef=packed(:,:p);allocate(intercept(rows));intercept=0
    if(self%fit_intercept.and.columns>p)intercept=packed(:,p+1)
  end subroutine
  subroutine logistic_iterative_solve(solver,point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense,sparse)
    character(*),intent(in)::solver
    real(dp),intent(inout)::point(:,:)
    integer,intent(in)::target(:),max_iter
    real(dp),intent(in)::weight(:),alpha,tol
    integer,intent(out)::n_iter
    logical,intent(out)::converged
    character(*),intent(out)::message
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    if(solver=='newton-cholesky')then
      call logistic_newton_cholesky_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense,sparse)
    else if(solver=='newton-cg')then
      call logistic_newton_cg_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense,sparse)
    else
      call require(solver=='lbfgs','unsupported logistic iterative solver')
      call logistic_lbfgs_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense,sparse)
    end if
  end subroutine
  subroutine logistic_sag_controls(self)
    class(logistic_regression),intent(in)::self
    call require(.not.self%dual,'dual logistic fitting requires liblinear')
    call require(self%random_state>=0,'logistic SAG random_state must be nonnegative')
    if(self%solver=='saga')then
      call require(any(self%penalty==[character(16)::'l1','l2','none','elasticnet']),'unsupported SAGA logistic penalty')
    else
      call require(self%penalty=='l2'.or.self%penalty=='none','SAG logistic supports l2 or no penalty')
    end if
    if(self%penalty=='elasticnet')then
      call require(ieee_is_finite(self%l1_ratio),'SAGA l1_ratio must be finite')
      call require(self%l1_ratio>=0.and.self%l1_ratio<=1,'SAGA elasticnet requires l1_ratio between zero and one')
    end if
  end subroutine
  subroutine logistic_sag_call(self,point,target,weight,rng,state,n_iter,converged,message,dense,sparse,max_squared_sum)
    class(logistic_regression),intent(in)::self
    real(dp),intent(inout)::point(:,:)
    integer,intent(in)::target(:)
    real(dp),intent(in)::weight(:)
    type(legacy_random_state),intent(inout)::rng
    type(logistic_sag_state),intent(inout)::state
    integer,intent(out)::n_iter
    logical,intent(out)::converged
    character(*),intent(out)::message
    real(dp),optional,intent(in)::dense(:,:),max_squared_sum
    type(csr_matrix),optional,intent(in)::sparse
    real(dp)::alpha,beta
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    call glm_suspend_ieee(halting,raised)
    alpha=0;beta=0
    select case(self%penalty)
    case('l2');alpha=1/self%c
    case('l1');beta=1/self%c
    case('elasticnet');alpha=(1/self%c)*(1-self%l1_ratio);beta=(1/self%c)*self%l1_ratio
    end select
    call logistic_sag_solve(point,target,weight,alpha,beta,self%tol,self%max_iter,self%solver=='saga',rng,state, &
      n_iter,converged,dense,sparse,max_squared_sum)
    call glm_restore_ieee(halting,raised)
    message=trim(self%solver)//' logistic converged'
    if(.not.converged)message=trim(self%solver)//' logistic epoch limit'
  end subroutine
  real(dp)function logistic_sag_maxnorm(dense,sparse)result(maximum)
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    real(dp)::value
    integer::i,j
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    call glm_suspend_ieee(halting,raised);maximum=0
    if(present(dense))then
      do i=1,size(dense,1)
        maximum=max(maximum,sag_row_norm(dense(i,:)))
      end do
    else
      do i=1,sparse%n_rows
        value=0
        do j=sparse%indptr(i),sparse%indptr(i+1)-1
          value=value+sparse%data(j)*sparse%data(j)
        end do
        maximum=max(maximum,value)
      end do
    end if
    call glm_restore_ieee(halting,raised)
  end function
  subroutine logistic_set_weight_mode(self,mode)
    class(logistic_regression),intent(inout)::self
    character(*),intent(in)::mode
    call require(mode=='none'.or.mode=='balanced','logistic class weight mode must be none or balanced')
    self%class_weight_mode=mode
    select type(self)
    class is(logistic_regression_cv)
      self%class_weight_balanced=.false.
      if(allocated(self%class_weight))deallocate(self%class_weight)
    end select
    if(allocated(self%class_weights%labels))deallocate(self%class_weights%labels)
    if(allocated(self%class_weights%weights))deallocate(self%class_weights%weights)
  end subroutine
  subroutine logistic_set_weight_map(self,mapping)
    class(logistic_regression),intent(inout)::self
    type(class_weight_map),intent(in)::mapping
    self%class_weight_mode='custom';self%class_weights=mapping
    select type(self)
    class is(logistic_regression_cv)
      self%class_weight_balanced=.false.
      if(allocated(self%class_weight))deallocate(self%class_weight)
    end select
  end subroutine
  subroutine logistic_fit_lbfgs(self,y,sample_weight,dense,sparse,initial_coef,initial_intercept,classes)
    class(logistic_regression),intent(inout)::self
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),dense(:,:),initial_coef(:,:),initial_intercept(:)
    type(csr_matrix),optional,intent(in)::sparse
    integer,optional,intent(in)::classes(:)
    type(logistic_sag_state)::sag_memory
    type(legacy_random_state)::sag_rng
    real(dp),allocatable::point(:,:),weight(:),original_weight(:),factors(:)
    integer,allocatable::target(:),encoded(:)
    integer::n,p,k,i,rows,heads,head,positive,selected
    real(dp)::alpha
    logical::multinomial,stochastic,halting(size(ieee_all)),raised(size(ieee_all))
    call require(present(dense).neqv.present(sparse),'logistic fit requires exactly one input matrix')
    if(present(dense))then
      call check_xy(dense,size(y));n=size(dense,1);p=size(dense,2)
    else
      call sparse%validate();n=sparse%n_rows;p=sparse%n_cols
      call require(n>0.and.p>0.and.n==size(y),'logistic sparse fit shape mismatch')
      call require(all(ieee_is_finite(sparse%data)),'logistic sparse values must be finite')
    end if
    call require(.not.ieee_is_nan(self%c),'logistic C must not be NaN')
    call require(self%c>0,'logistic C must be positive')
    call require(ieee_is_finite(self%tol),'logistic tolerance must be finite')
    call require(self%tol>=0.and.self%max_iter>=0,'invalid logistic iterative solver controls')
    stochastic=self%solver=='sag'.or.self%solver=='saga'
    if(stochastic)then
      call logistic_sag_controls(self)
    else
      call require(self%penalty=='l2'.or.self%penalty=='none','logistic iterative solvers support l2 or none penalty')
    end if
    call require(any(self%multi_class==[character(16)::'auto','ovr','multinomial']),'unsupported logistic multi_class')
    call require(any(self%class_weight_mode==[character(8)::'none','balanced','custom']),'unsupported logistic class weight mode')
    self%classes_=unique_labels(y);if(present(classes))self%classes_=classes
    k=size(self%classes_);call require(k>=2,'logistic regression requires at least two classes')
    multinomial=self%multi_class=='multinomial'.or.(self%multi_class=='auto'.and.k>2)
    self%multi_class_used_='ovr';if(multinomial)self%multi_class_used_='multinomial'
    heads=1;if(.not.multinomial.and.k>2)heads=k
    rows=k;if(k==2)rows=1
    if(present(initial_coef))then
      call require(all(shape(initial_coef)==[rows,p]),'logistic initial coefficient shape mismatch')
      call require(all(ieee_is_finite(initial_coef)),'logistic initial coefficients must be finite')
    end if
    if(present(initial_intercept).and.self%fit_intercept)then
      call require(size(initial_intercept)==rows,'logistic initial intercept shape mismatch')
      call require(all(ieee_is_finite(initial_intercept)),'logistic initial intercepts must be finite')
    end if
    allocate(target(n),encoded(n),weight(n),original_weight(n));original_weight=1
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'logistic sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'logistic sample weights must be finite')
      original_weight=sample_weight
    end if
    do i=1,n
      encoded(i)=label_index(self%classes_,y(i))-1
    end do
    ! Custom maps always use the original labels. Balanced OvR weights are
    ! computed on each binary mask; joint multinomial uses original classes.
    call glm_suspend_ieee(halting,raised)
    if(self%class_weight_mode=='custom')then
      factors=compute_class_weight(self%classes_,y,class_weight=self%class_weights)
      original_weight=original_weight*factors(encoded+1)
    else if(self%class_weight_mode=='balanced'.and.multinomial)then
      factors=compute_class_weight(self%classes_,y,mode='balanced')
      original_weight=original_weight*factors(encoded+1)
    end if
    call glm_restore_ieee(halting,raised)
    self%coef_=spread(spread(0._dp,1,rows),2,p);self%intercept_=spread(0._dp,1,rows)
    self%n_iter_per_class_=spread(0,1,heads);self%converged_per_class_=spread(.false.,1,heads)
    if(allocated(self%optimization_messages_))deallocate(self%optimization_messages_)
    allocate(self%optimization_messages_(heads))
    do head=1,heads
      weight=original_weight
      if(multinomial)then
        target=encoded;allocate(point(k,p+merge(1,0,self%fit_intercept)));point=0
        if(present(initial_coef))then
          if(k==2)then
            point(1,:p)=-initial_coef(1,:);point(2,:p)=initial_coef(1,:)
          else
            point(:,:p)=initial_coef
          end if
        end if
        if(present(initial_intercept).and.self%fit_intercept)then
          if(k==2)then
            point(1,p+1)=-initial_intercept(1);point(2,p+1)=initial_intercept(1)
          else
            point(:,p+1)=initial_intercept
          end if
        end if
      else
        positive=head-1;if(k==2)positive=1
        target=merge(1,0,encoded==positive)
        call glm_suspend_ieee(halting,raised)
        if(self%class_weight_mode=='balanced')then
          factors=compute_class_weight([0,1],target,mode='balanced')
          weight=weight*factors(target+1)
        end if
        call glm_restore_ieee(halting,raised)
        allocate(point(1,p+merge(1,0,self%fit_intercept)));point=0
        if(present(initial_coef))point(1,:p)=initial_coef(head,:)
        if(present(initial_intercept).and.self%fit_intercept)point(1,p+1)=initial_intercept(head)
      end if
      call glm_suspend_ieee(halting,raised)
      alpha=0;if(self%penalty=='l2')alpha=1/(self%c*numpy_sum(weight))
      call glm_restore_ieee(halting,raised)
      if(stochastic)then
        sag_memory=logistic_sag_state();call sag_rng%seed(self%random_state)
        call logistic_sag_call(self,point,target,weight,sag_rng,sag_memory,self%n_iter_per_class_(head), &
          self%converged_per_class_(head),self%optimization_messages_(head),dense,sparse)
      else
        call logistic_iterative_solve(self%solver,point,target,weight,alpha,self%tol,self%max_iter,self%n_iter_per_class_(head), &
          self%converged_per_class_(head),self%optimization_messages_(head),dense,sparse)
      end if
      if(multinomial)then
        if(k==2)then
          self%coef_(1,:)=point(2,:p)
          if(self%fit_intercept)self%intercept_(1)=point(2,p+1)
        else
          self%coef_=point(:,:p)
          if(self%fit_intercept)self%intercept_=point(:,p+1)
        end if
      else
        self%coef_(head,:)=point(1,:p)
        if(self%fit_intercept)self%intercept_(head)=point(1,p+1)
      end if
      deallocate(point)
    end do
    self%n_iter_=maxval(self%n_iter_per_class_);self%converged_=all(self%converged_per_class_)
    selected=1
    do head=1,heads
      if(.not.self%converged_per_class_(head))then
        selected=head;exit
      end if
    end do
    self%optimization_message_=self%optimization_messages_(selected);self%solver_used_=self%solver
  end subroutine
  subroutine logistic_cv_fit_csr(self,x,y,sample_weight)
    class(logistic_regression_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::raw_weight(:),fit_weight(:)
    call require((self%solver=='lbfgs'.or.self%solver=='newton-cg'.or.self%solver=='newton-cholesky'.or.self%solver=='liblinear'.or.self%solver=='sag'.or.self%solver=='saga'),'CSR LogisticRegressionCV fitting requires an iterative logistic solver or liblinear')
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0.and.x%n_rows==size(y),'LogisticRegressionCV sparse fit shape mismatch')
    call require(all(ieee_is_finite(x%data)),'LogisticRegressionCV sparse values must be finite')
    call logistic_cv_prepare(self,y,x%n_rows,x%n_cols,sample_weight,raw_weight,fit_weight)
    call require(maxval(abs(x%data))<=sqrt(huge(1._dp))/(16*real(x%n_rows,dp)*real(x%n_cols,dp)*size(self%classes_)), &
      'LogisticRegressionCV sparse values exceed existing working range')
    if(self%penalty=='elasticnet')then
      call logistic_cv_finish_elastic(self,y,raw_weight,fit_weight,sparse=x)
    else
      call logistic_cv_finish_lbfgs(self,y,raw_weight,fit_weight,sparse=x)
    end if
  end subroutine
  real(dp)function logistic_cv_score_csr(self,x,y,sample_weight)result(value)
    class(logistic_regression_cv),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(allocated(self%coef_),'LogisticRegressionCV is not fitted')
    value=logistic_cv_measure_csr(self,x,y,self%scoring,sample_weight)
  end function
  function logistic_cv_rows(x,rows)result(subset)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::rows(:)
    type(csr_matrix)::subset
    integer(int64)::total
    integer::i,k,first,last
    call require(all(rows>=1).and.all(rows<=x%n_rows),'LogisticRegressionCV CSR row index out of range')
    call require(size(rows,kind=int64)<int(huge(1),int64),'LogisticRegressionCV CSR row count exceeds integer capacity')
    subset%n_rows=size(rows);subset%n_cols=x%n_cols
    allocate(subset%indptr(size(rows)+1));subset%indptr(1)=1;total=0
    do i=1,size(rows)
      total=total+int(x%indptr(rows(i)+1),int64)-x%indptr(rows(i))
      call require(total<int(huge(1),int64),'LogisticRegressionCV CSR fold exceeds integer capacity')
      subset%indptr(i+1)=int(total)+1
    end do
    allocate(subset%indices(int(total)),subset%data(int(total)));k=1
    do i=1,size(rows)
      first=x%indptr(rows(i));last=x%indptr(rows(i)+1)-1
      subset%indices(k:k+last-first)=x%indices(first:last);subset%data(k:k+last-first)=x%data(first:last)
      k=k+last-first+1
    end do
  end function
  subroutine logistic_fit_core(self,x,y,sample_weight,initial_coef,initial_intercept,classes)
    class(logistic_regression), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), intent(in), optional :: initial_coef(:,:),initial_intercept(:)
    integer, intent(in), optional :: classes(:)
    real(dp) :: observation_weight(size(y)),mass,gradient_tol
    real(dp), allocatable :: design(:,:),w(:,:),prob(:,:),gradient(:,:),hess(:,:),step(:),trial(:,:),scaling(:)
    real(dp) :: objective,new_objective,rate,penalty,v,objective_slack
    integer :: n,p,k,q,it,i,j,a,b,ia,ib,target
    if(self%solver=='liblinear')then
      call logistic_fit_liblinear(self,y,sample_weight,dense=x);return
    end if
    call require(.not.self%dual,'dual logistic fitting requires liblinear')
    if((self%solver=='lbfgs'.or.self%solver=='newton-cg'.or.self%solver=='newton-cholesky'.or.self%solver=='sag'.or.self%solver=='saga'))then
      call logistic_fit_lbfgs(self,y,sample_weight,dense=x,initial_coef=initial_coef,initial_intercept=initial_intercept,classes=classes)
      return
    end if
    call require(self%solver=='native-newton','unsupported logistic solver')
    call require(self%multi_class=='auto'.and.self%class_weight_mode=='none','native Newton does not bind new logistic class/multiclass controls')
    call require(self%penalty=='l2','native Newton logistic requires l2 penalty')
    self%solver_used_='native-newton';self%optimization_message_='legacy native Newton solver'
    call check_xy(x,size(y)); self%classes_=unique_labels(y)
    if(present(classes)) self%classes_=classes
    k=size(self%classes_)
    call require(k>=2,'logistic regression requires at least two classes')
    if(present(initial_coef)) then
      call require(self%c>0.and.self%tol>0.and.self%max_iter>=0,'invalid logistic controls')
    else
      call require(self%c>0.and.self%tol>0.and.self%max_iter>0,'invalid logistic controls')
    end if
    n=size(x,1); p=size(x,2); q=p+merge(1,0,self%fit_intercept)
    ! Binary has one logit; multiclass uses one logit per class and softmax.
    if(k==2) k=1
    allocate(design(n,q),w(q,k),prob(n,k),gradient(q,k),hess(q*k,q*k),step(q*k),trial(q,k),scaling(q*k))
    design(:,:p)=x; if(q>p) design(:,q)=1
    observation_weight=1; gradient_tol=self%tol
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'logistic sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'logistic sample weights must be finite')
      call require(all(sample_weight>=0),'logistic sample weights must be nonnegative')
      call require(maxval(sample_weight)<=sqrt(huge(1._dp))/(16*real(n,dp)), &
        'logistic sample weight mass exceeds working range')
      mass=sum(sample_weight)
      call require(mass>0,'logistic sample weights require positive total')
      if(ieee_is_finite(self%c)) then
        call require(log(self%c)+log(mass)>=-log(huge(1._dp)/16), &
          'weighted logistic penalty exceeds working range')
        penalty=0
        if(mass<=1) then
          penalty=1/(self%c*mass)
        else if(self%c<=huge(1._dp)/mass) then
          penalty=1/(self%c*mass)
        end if
      else
        penalty=0
      end if
      observation_weight=sample_weight/mass
      if(mass>=1) gradient_tol=self%tol/mass
    else
      call require(self%c>=1/huge(1._dp),'logistic C is below native working range')
      penalty=1/self%c
    end if
    w=0
    if(present(initial_coef)) then
      call require(all(shape(initial_coef)==[k,p]),'logistic initial coefficient shape mismatch')
      call require(all(ieee_is_finite(initial_coef)),'logistic initial coefficients must be finite')
      w(:p,:)=transpose(initial_coef)
    end if
    if(present(initial_intercept).and.q>p) then
      call require(size(initial_intercept)==k,'logistic initial intercept shape mismatch')
      call require(all(ieee_is_finite(initial_intercept)),'logistic initial intercepts must be finite')
      w(q,:)=initial_intercept
    end if
    self%converged_=.false.
    do it=1,self%max_iter
      call evaluate(w,objective,prob)
      gradient=0; hess=0
      do i=1,n
        target=label_index(self%classes_,y(i))
        do a=1,k
          v=prob(i,a)
          if((k==1.and.target==2).or.(k>1.and.target==a)) v=v-1
          gradient(:,a)=gradient(:,a)+design(i,:)*(v*observation_weight(i))
          do b=1,k
            v=prob(i,a)*(merge(1._dp,0._dp,a==b)-prob(i,b))*observation_weight(i)
            do j=1,q
              ia=(a-1)*q+j
              hess(ia,(b-1)*q+1:b*q)=hess(ia,(b-1)*q+1:b*q)+v*design(i,j)*design(i,:)
            end do
          end do
        end do
      end do
      gradient(:p,:)=gradient(:p,:)+penalty*w(:p,:)
      do a=1,k
        do j=1,q
          ia=(a-1)*q+j
          if(j<=p) hess(ia,ia)=hess(ia,ia)+penalty
          hess(ia,ia)=hess(ia,ia)+1.e-10_dp
        end do
      end do
      if(maxval(abs(gradient))<gradient_tol) then
        self%converged_=.true.; exit
      end if
      if(present(sample_weight)) then
        ! Equilibrate the weighted Newton system, especially for tiny total
        ! weight with an unregularized intercept and a large scaled penalty.
        do j=1,q*k
          scaling(j)=sqrt(hess(j,j))
        end do
        hess=hess/spread(scaling,2,q*k)/spread(scaling,1,q*k)
        step=solve_system(hess,reshape(gradient,[q*k])/scaling)/scaling
      else
        step=solve_system(hess,reshape(gradient,[q*k]))
      end if
      rate=1
      ! Near a minimizer the predicted decrease can be below evaluation
      ! roundoff. Permit that roundoff so backtracking cannot falsely satisfy
      ! the small-step convergence test while the gradient is still too large.
      objective_slack=10*epsilon(1._dp)*max(1._dp,abs(objective))
      do j=1,50
        trial=w-rate*reshape(step,[q,k]); call evaluate(trial,new_objective,prob)
        if(new_objective<=objective-1.e-4_dp*rate*sum(reshape(gradient,[q*k])*step)+objective_slack) exit
        rate=rate/2
      end do
      w=trial
      if(maxval(abs(rate*step))<self%tol) then
        self%converged_=.true.; exit
      end if
    end do
    self%n_iter_=min(it,self%max_iter)
    self%coef_=transpose(w(:p,:)); self%intercept_=spread(0._dp,1,k)
    if(q>p) self%intercept_=w(q,:)
    ! Remove the softmax intercept null mode: fold-dependent numerical drift
    ! changes raw scores used by downstream calibration despite identical proba.
    if(k>1) self%intercept_=self%intercept_-sum(self%intercept_)/k
    self%multi_class_used_='ovr';if(size(self%classes_)>2)self%multi_class_used_='multinomial'
    self%n_iter_per_class_=[self%n_iter_];self%converged_per_class_=[self%converged_]
    if(allocated(self%optimization_messages_))deallocate(self%optimization_messages_)
    allocate(self%optimization_messages_(1));self%optimization_messages_(1)=self%optimization_message_
  contains
    subroutine evaluate(weights,loss,probabilities)
      real(dp), intent(in) :: weights(:,:)
      real(dp), intent(out) :: loss,probabilities(:,:)
      real(dp) :: logits(k),normalizer,z
      integer :: row,cl
      loss=0.5_dp*penalty*sum(weights(:p,:)**2)
      do row=1,n
        logits=matmul(design(row,:),weights)
        cl=label_index(self%classes_,y(row))
        if(k==1) then
          z=logits(1); probabilities(row,1)=sigmoid(z)
          loss=loss+observation_weight(row)*max(z,0._dp)+observation_weight(row)*log(1+exp(-abs(z)))
          if(cl==2) loss=loss-observation_weight(row)*z
        else
          normalizer=logsumexp(logits); probabilities(row,:)=exp(logits-normalizer)
          loss=loss+observation_weight(row)*normalizer-observation_weight(row)*logits(cl)
        end if
      end do
    end subroutine
  end subroutine
  function logistic_decision_csr(self,x)result(z)
    class(logistic_regression),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::z(:,:)
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    call require(allocated(self%coef_),'logistic_regression is not fitted')
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols==size(self%coef_,2),'logistic sparse query shape mismatch')
    call require(all(ieee_is_finite(x%data)),'logistic sparse query values must be finite')
    call glm_suspend_ieee(halting,raised)
    z=x%matmul(transpose(self%coef_))+spread(self%intercept_,1,x%n_rows)
    call glm_restore_ieee(halting,raised)
  end function
  function logistic_proba_csr(self,x)result(prob)
    class(logistic_regression),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::prob(:,:),z(:,:)
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    integer::i,k
    z=self%decision_function(x);k=size(self%classes_)
    call glm_suspend_ieee(halting,raised)
    if(self%multi_class/='auto'.or.self%solver=='liblinear')then
      prob=logistic_controlled_proba(self,z);call glm_restore_ieee(halting,raised);return
    end if
    allocate(prob(x%n_rows,k))
    if(k==2)then
      prob(:,2)=sigmoid(z(:,1));prob(:,1)=1-prob(:,2)
    else
      do i=1,x%n_rows
        prob(i,:)=exp(z(i,:)-logsumexp(z(i,:)))
      end do
    end if
    call glm_restore_ieee(halting,raised)
  end function
  function logistic_predict_csr(self,x)result(y)
    class(logistic_regression),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::y(x%n_rows),i
    real(dp),allocatable::decision(:,:)
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    decision=self%decision_function(x)
    call glm_suspend_ieee(halting,raised)
    if(size(self%classes_)==2.or.(self%solver=='liblinear'.and.size(decision,2)==1))then
      y=self%classes_(merge(2,1,decision(:,1)>0))
    else
      do i=1,x%n_rows
        y(i)=self%classes_(logistic_argmax(decision(i,:)))
      end do
    end if
    call glm_restore_ieee(halting,raised)
  end function
  real(dp)function logistic_score_csr(self,x,y,sample_weight)result(value)
    class(logistic_regression),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(size(y)==x%n_rows,'logistic score target length mismatch')
    if(.not.present(sample_weight))then
      value=accuracy_score(y,self%predict(x));return
    end if
    call score_weights(sample_weight,size(y),'logistic')
    value=ieee_mean(merge(1._dp,0._dp,y==self%predict(x)),sample_weight)
  end function
  subroutine logistic_logarithms(prob)
    real(dp),intent(inout)::prob(:,:)
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    integer::i,j
    call glm_suspend_ieee(halting,raised)
    do j=1,size(prob,2)
      do i=1,size(prob,1)
        if(prob(i,j)==0)then
          prob(i,j)=ieee_value(0._dp,ieee_negative_inf)
        else
          prob(i,j)=log(prob(i,j))
        end if
      end do
    end do
    call glm_restore_ieee(halting,raised)
  end subroutine
  function logistic_log_proba_dense(self,x)result(prob)
    class(logistic_regression),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::prob(:,:)
    prob=self%predict_proba(x);call logistic_logarithms(prob)
  end function
  function logistic_log_proba_csr(self,x)result(prob)
    class(logistic_regression),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::prob(:,:)
    prob=self%predict_proba(x);call logistic_logarithms(prob)
  end function
  function logistic_decision(self,x) result(z)
    class(logistic_regression), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    call require(allocated(self%coef_),'logistic_regression is not fitted')
    call check_xy(transpose(x),size(self%coef_,2))
    call glm_suspend_ieee(halting,raised)
    z=matmul(x,transpose(self%coef_))+spread(self%intercept_,1,size(x,1))
    call glm_restore_ieee(halting,raised)
  end function
  function logistic_controlled_proba(self,z)result(prob)
    class(logistic_regression),intent(in)::self
    real(dp),intent(in)::z(:,:)
    real(dp),allocatable::prob(:,:)
    real(dp)::binary(2),denom
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    integer::n,k,i
    n=size(z,1);k=size(self%classes_)
    if(self%solver=='liblinear')k=merge(2,size(z,2),size(z,2)==1)
    allocate(prob(n,k))
    call glm_suspend_ieee(halting,raised)
    if(self%multi_class=='ovr'.or.self%solver=='liblinear')then
      if(k==2)then
        if(self%solver=='liblinear')then
          prob(:,2)=1/(1+exp(-z(:,1)))
        else
          prob(:,2)=sigmoid(z(:,1))
        end if
        prob(:,1)=1-prob(:,2)
      else
        if(self%solver=='liblinear')then
          prob=1/(1+exp(-z))
        else
          prob=sigmoid(z)
        end if
        do i=1,n
          denom=numpy_sum(prob(i,:));prob(i,:)=prob(i,:)/denom
        end do
      end if
    else
      do i=1,n
        if(k==2)then
          binary=[-z(i,1),z(i,1)];binary=exp(binary-maxval(binary));prob(i,:)=binary/sum(binary)
        else
          prob(i,:)=exp(z(i,:)-logsumexp(z(i,:)))
        end if
      end do
    end if
    call glm_restore_ieee(halting,raised)
  end function
  function logistic_proba(self,x) result(prob)
    class(logistic_regression), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:),z(:,:)
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    integer :: i,k
    z=self%decision_function(x); k=size(self%classes_)
    call glm_suspend_ieee(halting,raised)
    if(self%multi_class/='auto'.or.self%solver=='liblinear')then
      prob=logistic_controlled_proba(self,z);call glm_restore_ieee(halting,raised);return
    end if
    allocate(prob(size(x,1),k))
    if(k==2) then
      prob(:,2)=sigmoid(z(:,1)); prob(:,1)=1-prob(:,2)
    else
      do i=1,size(x,1)
        prob(i,:)=exp(z(i,:)-logsumexp(z(i,:)))
      end do
    end if
    call glm_restore_ieee(halting,raised)
  end function
  function logistic_predict(self,x) result(y)
    class(logistic_regression), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: y(size(x,1)),i
    real(dp), allocatable :: decision(:,:)
    logical::halting(size(ieee_all)),raised(size(ieee_all))
    decision=self%decision_function(x)
    call glm_suspend_ieee(halting,raised)
    if(size(self%classes_)==2.or.(self%solver=='liblinear'.and.size(decision,2)==1)) then
      y=self%classes_(merge(2,1,decision(:,1)>0))
    else
      do i=1,size(y)
        y(i)=self%classes_(logistic_argmax(decision(i,:)))
      end do
    end if
    call glm_restore_ieee(halting,raised)
  end function
  integer function logistic_argmax(row)result(index)
    real(dp),intent(in)::row(:)
    integer::j
    ! NumPy argmax selects the first NaN, including all-NaN fitted decisions.
    do j=1,size(row)
      if(ieee_is_nan(row(j)))then
        index=j;return
      end if
    end do
    index=maxloc(row,dim=1)
  end function
  real(dp) function logistic_score(self,x,y,sample_weight) result(s)
    class(logistic_regression), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    if(.not.present(sample_weight)) then
      s=accuracy_score(y,self%predict(x)); return
    end if
    call require(size(y)==size(x,1),'logistic score target length mismatch')
    call score_weights(sample_weight,size(y),'logistic')
    s=ieee_mean(merge(1._dp,0._dp,y==self%predict(x)),sample_weight)
  end function
  logical function logistic_cv_scoring_supported(scoring) result(supported)
    character(*), intent(in) :: scoring
    supported=any(scoring==[character(20)::'accuracy','balanced_accuracy','neg_log_loss','roc_auc'])
  end function

  real(dp) function logistic_cv_measure(model,x,y,scoring,sample_weight) result(value)
    class(logistic_regression), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    character(*), intent(in) :: scoring
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: weights(:),prob(:,:),decision(:,:),terms(:)
    integer, allocatable :: predicted(:),classes(:)
    real(dp) :: mass,total
    integer :: i,j,nused
    call check_xy(x,size(y)); call score_weights(sample_weight,size(y),'LogisticRegressionCV')
    allocate(weights(size(y))); weights=1
    if(present(sample_weight)) weights=sample_weight
    call require(all(weights>=0),'LogisticRegressionCV score weights must be nonnegative')
    select case(scoring)
    case('accuracy')
      value=ieee_mean(merge(1._dp,0._dp,y==model%predict(x)),sample_weight)
    case('balanced_accuracy')
      predicted=model%predict(x); classes=unique_labels(y); total=0; nused=0
      ! Normalize weights before class sums to protect the scorer from overflow.
      weights=weights/maxval(weights)
      do j=1,size(classes)
        mass=sum(pack(weights,y==classes(j))); if(mass==0) cycle
        total=total+sum(pack(weights,y==classes(j).and.predicted==y))/mass; nused=nused+1
      end do
      value=total/nused
    case('neg_log_loss')
      prob=model%predict_proba(x); classes=unique_labels(y)
      call require(size(classes)>=2,'LogisticRegressionCV log loss needs at least two test classes')
      call require(size(classes)==size(prob,2),'LogisticRegressionCV log loss test classes do not match probabilities')
      allocate(terms(size(y)))
      do i=1,size(y)
        j=label_index(classes,y(i))
        terms(i)=log(max(epsilon(1._dp),min(1-epsilon(1._dp),prob(i,j))))
      end do
      value=ieee_mean(terms,sample_weight)
    case('roc_auc')
      call require(size(model%classes_)==2,'LogisticRegressionCV ROC AUC requires a binary model')
      decision=model%decision_function(x); value=roc_auc_score(y,decision(:,1),sample_weight=sample_weight)
    case default
      call require(.false.,'unknown LogisticRegressionCV scoring mode')
    end select
  end function

  real(dp) function logistic_cv_measure_csr(model,x,y,scoring,sample_weight) result(value)
    class(logistic_regression), intent(in) :: model
    type(csr_matrix),intent(in)::x
    integer, intent(in) :: y(:)
    character(*), intent(in) :: scoring
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: weights(:),prob(:,:),decision(:,:),terms(:)
    integer, allocatable :: predicted(:),classes(:)
    real(dp) :: mass,total
    integer :: i,j,nused
    call x%validate()
    call require(x%n_rows==size(y),'LogisticRegressionCV sparse score target length mismatch')
    call score_weights(sample_weight,size(y),'LogisticRegressionCV')
    allocate(weights(size(y))); weights=1
    if(present(sample_weight)) weights=sample_weight
    call require(all(weights>=0),'LogisticRegressionCV score weights must be nonnegative')
    select case(scoring)
    case('accuracy')
      value=ieee_mean(merge(1._dp,0._dp,y==model%predict(x)),sample_weight)
    case('balanced_accuracy')
      predicted=model%predict(x); classes=unique_labels(y); total=0; nused=0
      ! Normalize weights before class sums to protect the scorer from overflow.
      weights=weights/maxval(weights)
      do j=1,size(classes)
        mass=sum(pack(weights,y==classes(j))); if(mass==0) cycle
        total=total+sum(pack(weights,y==classes(j).and.predicted==y))/mass; nused=nused+1
      end do
      value=total/nused
    case('neg_log_loss')
      prob=model%predict_proba(x); classes=unique_labels(y)
      call require(size(classes)>=2,'LogisticRegressionCV log loss needs at least two test classes')
      call require(size(classes)==size(prob,2),'LogisticRegressionCV log loss test classes do not match probabilities')
      allocate(terms(size(y)))
      do i=1,size(y)
        j=label_index(classes,y(i))
        terms(i)=log(max(epsilon(1._dp),min(1-epsilon(1._dp),prob(i,j))))
      end do
      value=ieee_mean(terms,sample_weight)
    case('roc_auc')
      call require(size(model%classes_)==2,'LogisticRegressionCV ROC AUC requires a binary model')
      decision=model%decision_function(x); value=roc_auc_score(y,decision(:,1),sample_weight=sample_weight)
    case default
      call require(.false.,'unknown LogisticRegressionCV scoring mode')
    end select
  end function

  real(dp) function logistic_cv_score(self,x,y,sample_weight) result(value)
    class(logistic_regression_cv), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    call require(allocated(self%coef_),'LogisticRegressionCV is not fitted')
    value=logistic_cv_measure(self,x,y,self%scoring,sample_weight)
  end function

  subroutine logistic_cv_folds(self,y)
    class(logistic_regression_cv), intent(inout) :: self
    integer, intent(in) :: y(:)
    integer, allocatable :: labels(:),counts(:),assignment(:),members(:)
    integer :: i,j,c,n,offset,position,width
    n=size(y)
    if(allocated(self%splits)) then
      self%cv_splits_=self%splits
      call require(size(self%cv_splits_)>0,'LogisticRegressionCV needs at least one split')
    else
      call require(self%cv>=2.and.self%cv<=n,'invalid LogisticRegressionCV cv count')
      labels=[integer::]
      do i=1,n
        if(.not.any(labels==y(i))) labels=[labels,y(i)]
      end do
      counts=[(count(y==labels(i)),i=1,size(labels))]
      call require(.not.all(counts<self%cv),'LogisticRegressionCV cv exceeds every class count')
      if(allocated(self%cv_splits_)) deallocate(self%cv_splits_)
      allocate(self%cv_splits_(self%cv),assignment(n)); offset=0
      do c=1,size(labels)
        members=pack([(i,i=1,n)],y==labels(c)); position=1
        do j=1,self%cv
          width=count(modulo(offset+[(i,i=0,counts(c)-1)],self%cv)==j-1)
          assignment(members(position:position+width-1))=j; position=position+width
        end do
        offset=offset+counts(c)
      end do
      do j=1,self%cv
        self%cv_splits_(j)%train=pack([(i,i=1,n)],assignment/=j)
        self%cv_splits_(j)%test=pack([(i,i=1,n)],assignment==j)
      end do
    end if
    do j=1,size(self%cv_splits_)
      call require(allocated(self%cv_splits_(j)%train).and.allocated(self%cv_splits_(j)%test), &
        'LogisticRegressionCV split indices are unallocated')
      call require(size(self%cv_splits_(j)%train)>0.and.size(self%cv_splits_(j)%test)>0, &
        'LogisticRegressionCV split indices must be nonempty')
      call require(all(self%cv_splits_(j)%train>=1).and.all(self%cv_splits_(j)%train<=n).and. &
        all(self%cv_splits_(j)%test>=1).and.all(self%cv_splits_(j)%test<=n), &
        'LogisticRegressionCV split index is out of bounds')
    end do
  end subroutine

  integer function logistic_cv_best(scores) result(index)
    real(dp), intent(in) :: scores(:)
    integer :: j
    index=1
    do j=1,size(scores)
      ! NumPy argmax returns the first NaN; otherwise the first maximum wins.
      if(ieee_is_nan(scores(j))) then
        index=j; return
      end if
      if(scores(j)>scores(index)) index=j
    end do
  end function

  subroutine logistic_cv_finish_lbfgs(self,y,raw_weight,fit_weight,dense,sparse)
    class(logistic_regression_cv),intent(inout)::self
    real(dp),intent(in)::raw_weight(:),fit_weight(:)
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(csr_matrix)::train_sparse,test_sparse
    real(dp),allocatable::train_dense(:,:),test_dense(:,:)
    integer,intent(in)::y(:)
    type(logistic_regression)::worker
    type(legacy_random_state)::liblinear_seeds
    type(legacy_random_state)::sag_rng
    type(logistic_sag_state)::sag_memory
    real(dp),allocatable::point(:,:),averaged(:,:),totals(:),fold_weight(:)
    integer,allocatable::encoded(:),target(:),test_target(:),train(:),test(:),present_classes(:)
    logical::joint,stochastic,ok,halting(size(ieee_all)),raised(size(ieee_all))
    integer::n,p,k,m,q,heads,rows,h,f,j,c,i,best,iterations,nfolds,positive,selected
    real(dp)::alpha,chosen_c,mass,maxnorm
    character(128)::message
    call require(present(dense).neqv.present(sparse),'LogisticRegressionCV path engine requires exactly one matrix')
    n=size(y);p=0
    if(present(dense))p=size(dense,2)
    if(present(sparse))p=sparse%n_cols
    k=size(self%classes_);m=k;if(k==2)m=1
    stochastic=self%solver=='sag'.or.self%solver=='saga';maxnorm=0
    if(stochastic)maxnorm=logistic_sag_maxnorm(dense,sparse)
    q=p+merge(1,0,self%fit_intercept);nfolds=size(self%cv_splits_)
    joint=self%multi_class=='multinomial'.or.(self%multi_class=='auto'.and.k>2.and.self%solver/='liblinear')
    heads=1;rows=k
    if(.not.joint)then
      rows=1;if(k>2)heads=k
    end if
    self%multi_class_used_='ovr';if(joint)self%multi_class_used_='multinomial'
    self%solver_used_=self%solver;self%n_features_in_=p
    self%path_classes_=self%classes_;if(k==2)self%path_classes_=self%classes_(2:)
    if(allocated(self%coefs_paths_))deallocate(self%coefs_paths_,self%n_iter_path_,self%converged_path_)
    if(allocated(self%scores_))deallocate(self%scores_)
    if(allocated(self%score_paths_))deallocate(self%score_paths_)
    if(allocated(self%n_iter_paths_))deallocate(self%n_iter_paths_,self%converged_paths_)
    if(allocated(self%best_c_indices_by_class_))deallocate(self%best_c_indices_by_class_)
    allocate(self%coefs_paths_(m,nfolds,size(self%cs_),q),self%scores_(nfolds,size(self%cs_)), &
      self%n_iter_path_(nfolds,size(self%cs_)),self%converged_path_(nfolds,size(self%cs_)), &
      self%score_paths_(m,nfolds,size(self%cs_)),self%n_iter_paths_(heads,nfolds,size(self%cs_)), &
      self%converged_paths_(heads,nfolds,size(self%cs_)),self%best_c_indices_by_class_(m,nfolds),encoded(n))
    do i=1,n
      encoded(i)=label_index(self%classes_,y(i))-1
    end do
    worker%solver=self%solver;worker%multi_class=self%multi_class_used_;worker%fit_intercept=self%fit_intercept
    worker%tol=self%tol;worker%max_iter=self%max_iter
    worker%penalty=self%penalty;worker%dual=self%dual;worker%random_state=self%random_state
    worker%intercept_scaling=self%intercept_scaling
    worker%l1_ratio=self%l1_ratio
    do h=1,heads
      positive=h-1;if(k==2)positive=1
      do f=1,nfolds
        train=self%cv_splits_(f)%train;test=self%cv_splits_(f)%test
        if(present(dense))then
          train_dense=dense(train,:);test_dense=dense(test,:)
        else
          train_sparse=logistic_cv_rows(sparse,train);test_sparse=logistic_cv_rows(sparse,test)
        end if
        call require(sum(fit_weight(train))>0,'LogisticRegressionCV training weights require positive total')
        call require(sum(raw_weight(test))>0,'LogisticRegressionCV test weights require positive total')
        present_classes=unique_labels(y(train))
        if(joint.and.k>2)call require(size(present_classes)==k,'LogisticRegressionCV multinomial fold lacks a class')
        if(self%fit_intercept.and.self%max_iter>0.and.self%solver/='liblinear')then
          do c=1,k
            mass=sum(pack(fit_weight(train),y(train)==self%classes_(c)))
            call require(mass>0,'LogisticRegressionCV intercept fit needs positive class mass in every training fold')
          end do
        end if
        if(joint)then
          target=encoded(train);test_target=y(test);worker%classes_=self%classes_
        else
          target=merge(1,0,encoded(train)==positive);test_target=merge(1,-1,encoded(test)==positive)
          worker%classes_=[-1,1]
        end if
        fold_weight=fit_weight(train);allocate(point(rows,q));point=0
        if(self%solver=='liblinear')call liblinear_seeds%seed(self%random_state)
        if(stochastic)then
          sag_memory=logistic_sag_state();call sag_rng%seed(self%random_state)
        end if
        do j=1,size(self%cs_)
          call glm_suspend_ieee(halting,raised)
          alpha=1/(self%cs_(j)*numpy_sum(fold_weight))
          call glm_restore_ieee(halting,raised)
          ! Preserve the complete optimizer point along Cs, including both
          ! binary-multinomial rows that the public coefficient path compresses.
          if(stochastic)then
            worker%c=self%cs_(j)
            if(present(dense))then
              call logistic_sag_call(worker,point,target,fold_weight,sag_rng,sag_memory,iterations,ok,message, &
                dense=train_dense,max_squared_sum=maxnorm)
            else
              call logistic_sag_call(worker,point,target,fold_weight,sag_rng,sag_memory,iterations,ok,message, &
                sparse=train_sparse,max_squared_sum=maxnorm)
            end if
          else if(self%solver=='liblinear')then
            worker%c=self%cs_(j)
            if(present(dense))then
              call logistic_fit_liblinear(worker,2*target-1,fold_weight,dense=train_dense,seed_stream=liblinear_seeds)
            else
              call logistic_fit_liblinear(worker,2*target-1,fold_weight,sparse=train_sparse,seed_stream=liblinear_seeds)
            end if
            point(1,:p)=worker%coef_(1,:)
            if(self%fit_intercept)point(1,q)=worker%intercept_(1)
            iterations=worker%n_iter_;ok=worker%converged_;message=worker%optimization_message_
          else if(present(dense))then
            call logistic_iterative_solve(self%solver,point,target,fold_weight,alpha,self%tol,self%max_iter,iterations,ok,message,dense=train_dense)
          else
            call logistic_iterative_solve(self%solver,point,target,fold_weight,alpha,self%tol,self%max_iter,iterations,ok,message,sparse=train_sparse)
          end if
          if(joint)then
            if(k==2)then
              self%coefs_paths_(1,f,j,:)=point(2,:);worker%coef_=point(2:2,:p)
              worker%intercept_=spread(0._dp,1,1);if(self%fit_intercept)worker%intercept_=point(2:2,q)
            else
              self%coefs_paths_(:,f,j,:)=point;worker%coef_=point(:,:p)
              worker%intercept_=spread(0._dp,1,m);if(self%fit_intercept)worker%intercept_=point(:,q)
            end if
            if(present(dense))then
              self%score_paths_(:,f,j)=logistic_cv_measure(worker,test_dense,test_target,self%scoring,raw_weight(test))
            else
              self%score_paths_(:,f,j)=logistic_cv_measure_csr(worker,test_sparse,test_target,self%scoring,raw_weight(test))
            end if
          else
            self%coefs_paths_(h,f,j,:)=point(1,:);worker%coef_=point(:,:p)
            worker%intercept_=[0._dp];if(self%fit_intercept)worker%intercept_=point(:,q)
            if(present(dense))then
              self%score_paths_(h,f,j)=logistic_cv_measure(worker,test_dense,test_target,self%scoring,raw_weight(test))
            else
              self%score_paths_(h,f,j)=logistic_cv_measure_csr(worker,test_sparse,test_target,self%scoring,raw_weight(test))
            end if
          end if
          self%n_iter_paths_(h,f,j)=iterations;self%converged_paths_(h,f,j)=ok
        end do
        deallocate(point)
      end do
    end do
    self%scores_=self%score_paths_(1,:,:)
    self%n_iter_path_=maxval(self%n_iter_paths_,dim=1);self%converged_path_=all(self%converged_paths_,dim=1)
    self%all_cv_converged_=all(self%converged_paths_)
    self%c_=spread(0._dp,1,m);self%refit_init_=spread(spread(0._dp,1,m),2,q)
    self%l1_ratio_=spread(-1._dp,1,m);if(self%penalty=='elasticnet')self%l1_ratio_=self%l1_ratio
    self%coef_=spread(spread(0._dp,1,m),2,p);self%intercept_=spread(0._dp,1,m)
    self%n_iter_per_class_=spread(0,1,merge(heads,0,self%refit))
    self%converged_per_class_=spread(.false.,1,merge(heads,0,self%refit))
    if(allocated(self%optimization_messages_))deallocate(self%optimization_messages_)
    allocate(self%optimization_messages_(merge(heads,0,self%refit)))
    self%n_iter_=0;self%converged_=.true.;self%optimization_message_='cross-validated coefficient average'
    do h=1,heads
      allocate(averaged(merge(m,1,joint),q));averaged=0
      c=h;if(joint)c=1
      if(self%refit)then
        totals=sum(self%score_paths_(c,:,:),dim=1);best=logistic_cv_best(totals)
        self%best_c_indices_by_class_(c,:)=best;chosen_c=self%cs_(best)
        do f=1,nfolds
          if(joint)then
            averaged=averaged+self%coefs_paths_(:,f,best,:)
          else
            averaged(1,:)=averaged(1,:)+self%coefs_paths_(h,f,best,:)
          end if
        end do
      else
        chosen_c=0
        do f=1,nfolds
          best=logistic_cv_best(self%score_paths_(c,f,:));self%best_c_indices_by_class_(c,f)=best
          chosen_c=chosen_c+self%cs_(best)
          if(joint)then
            averaged=averaged+self%coefs_paths_(:,f,best,:)
          else
            averaged(1,:)=averaged(1,:)+self%coefs_paths_(h,f,best,:)
          end if
          self%converged_=self%converged_.and.self%converged_paths_(h,f,best)
        end do
        chosen_c=chosen_c/nfolds
      end if
      averaged=averaged/nfolds
      if(joint)then
        self%c_=chosen_c;self%refit_init_=averaged
        do c=2,m
          self%best_c_indices_by_class_(c,:)=self%best_c_indices_by_class_(1,:)
        end do
      else
        self%c_(h)=chosen_c;self%refit_init_(h,:)=averaged(1,:)
      end if
      if(self%refit)then
        allocate(point(rows,q));point=0
        if(joint)then
          target=encoded
          if(k==2)then
            point(1,:)=-averaged(1,:);point(2,:)=averaged(1,:)
          else
            point=averaged
          end if
        else
          positive=h-1;if(k==2)positive=1
          target=merge(1,0,encoded==positive);point=averaged
        end if
        call glm_suspend_ieee(halting,raised)
        alpha=1/(chosen_c*numpy_sum(fit_weight))
        call glm_restore_ieee(halting,raised)
        if(stochastic)then
          worker%c=chosen_c;sag_memory=logistic_sag_state();call sag_rng%seed(self%random_state)
          call logistic_sag_call(worker,point,target,fit_weight,sag_rng,sag_memory,iterations,ok,message,dense,sparse,maxnorm)
        else if(self%solver=='liblinear')then
          worker%c=chosen_c
          ! sklearn 1.6.1 CV refit omits dual/intercept_scaling when it calls
          ! _logistic_regression_path, so only the CV folds use those controls.
          worker%dual=.false.;worker%intercept_scaling=1
          call logistic_fit_liblinear(worker,2*target-1,fit_weight,dense,sparse)
          point(1,:p)=worker%coef_(1,:)
          if(self%fit_intercept)point(1,q)=worker%intercept_(1)
          iterations=worker%n_iter_;ok=worker%converged_;message=worker%optimization_message_
        else
          call logistic_iterative_solve(self%solver,point,target,fit_weight,alpha,self%tol,self%max_iter,iterations,ok,message,dense,sparse)
        end if
        self%n_iter_per_class_(h)=iterations;self%converged_per_class_(h)=ok;self%optimization_messages_(h)=message
        self%n_iter_=max(self%n_iter_,iterations);self%converged_=self%converged_.and.ok
        if(joint)then
          if(k==2)then
            self%coef_=point(2:2,:p);if(self%fit_intercept)self%intercept_=point(2:2,q)
          else
            self%coef_=point(:,:p);if(self%fit_intercept)self%intercept_=point(:,q)
          end if
        else
          self%coef_(h,:)=point(1,:p);if(self%fit_intercept)self%intercept_(h)=point(1,q)
        end if
        deallocate(point)
      else
        if(joint)then
          self%coef_=averaged(:,:p);if(self%fit_intercept)self%intercept_=averaged(:,q)
        else
          self%coef_(h,:)=averaged(1,:p);if(self%fit_intercept)self%intercept_(h)=averaged(1,q)
        end if
      end if
      deallocate(averaged)
    end do
    self%c=self%c_(1);self%best_c_indices_=self%best_c_indices_by_class_(1,:)
    if(self%refit)then
      selected=1
      do h=1,heads
        if(.not.self%converged_per_class_(h))then
          selected=h;exit
        end if
      end do
      self%optimization_message_=self%optimization_messages_(selected)
    end if
  end subroutine
  subroutine logistic_cv_finish_elastic(self,y,raw_weight,fit_weight,dense,sparse)
    ! Independent Source C paths per ratio, followed by joint C/ratio selection.
    ! Full arrays keep an explicit ratio axis; legacy views select that ratio.
    class(logistic_regression_cv),intent(inout)::self
    integer,intent(in)::y(:)
    real(dp),intent(in)::raw_weight(:),fit_weight(:)
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    type(logistic_regression_cv)::part
    type(logistic_regression)::worker
    type(logistic_sag_state)::memory
    type(legacy_random_state)::rng
    real(dp),allocatable::totals(:),averaged(:,:),point(:,:)
    integer,allocatable::encoded(:),target(:)
    real(dp)::chosen_c,chosen_ratio,maxnorm
    integer::p,k,m,q,nc,nr,nf,heads,rows,r,j,f,h,channel,best,bc,br,positive,iterations,selected,i
    logical::joint,ok
    character(128)::message
    call require(self%solver=='saga'.and.self%penalty=='elasticnet','elastic-net logistic CV requires SAGA')
    p=0;if(present(dense))p=size(dense,2)
    if(present(sparse))p=sparse%n_cols
    k=size(self%classes_);m=k;if(k==2)m=1
    q=p+merge(1,0,self%fit_intercept);nc=size(self%cs_);nr=size(self%l1_ratios);nf=size(self%cv_splits_)
    joint=self%multi_class=='multinomial'.or.(self%multi_class=='auto'.and.k>2)
    heads=1;rows=k
    if(.not.joint)then
      rows=1;if(k>2)heads=k
    end if
    part=self;part%refit=.false.
    allocate(self%elastic_coefs_paths_(m,nf,nc,nr,q),self%elastic_score_paths_(m,nf,nc,nr), &
      self%elastic_n_iter_paths_(heads,nf,nc,nr),self%elastic_converged_paths_(heads,nf,nc,nr), &
      self%best_l1_indices_by_class_(m,nf))
    do r=1,nr
      part%l1_ratio=self%l1_ratios(r)
      call logistic_cv_finish_lbfgs(part,y,raw_weight,fit_weight,dense,sparse)
      self%elastic_coefs_paths_(:,:,:,r,:)=part%coefs_paths_
      self%elastic_score_paths_(:,:,:,r)=part%score_paths_
      self%elastic_n_iter_paths_(:,:,:,r)=part%n_iter_paths_
      self%elastic_converged_paths_(:,:,:,r)=part%converged_paths_
    end do
    self%coefs_paths_=self%elastic_coefs_paths_(:,:,:,1,:)
    self%score_paths_=self%elastic_score_paths_(:,:,:,1)
    self%n_iter_paths_=self%elastic_n_iter_paths_(:,:,:,1)
    self%converged_paths_=self%elastic_converged_paths_(:,:,:,1)
    self%best_c_indices_by_class_=spread(spread(1,1,m),2,nf)
    self%c_=spread(0._dp,1,m);self%l1_ratio_=spread(0._dp,1,m)
    self%refit_init_=spread(spread(0._dp,1,m),2,q)
    self%coef_=spread(spread(0._dp,1,m),2,p);self%intercept_=spread(0._dp,1,m)
    self%n_iter_per_class_=spread(0,1,merge(heads,0,self%refit))
    self%converged_per_class_=spread(.false.,1,merge(heads,0,self%refit))
    if(allocated(self%optimization_messages_))deallocate(self%optimization_messages_)
    allocate(self%optimization_messages_(merge(heads,0,self%refit)))
    self%n_iter_=0;self%converged_=.true.;self%all_cv_converged_=all(self%elastic_converged_paths_)
    self%n_features_in_=p;self%solver_used_=self%solver;self%multi_class_used_='ovr'
    if(joint)self%multi_class_used_='multinomial'
    self%path_classes_=self%classes_;if(k==2)self%path_classes_=self%classes_(2:)
    self%optimization_message_='cross-validated elastic-net coefficient average'
    encoded=[(label_index(self%classes_,y(i))-1,i=1,size(y))]
    allocate(totals(nc*nr));maxnorm=logistic_sag_maxnorm(dense,sparse)
    worker%solver=self%solver;worker%penalty=self%penalty;worker%fit_intercept=self%fit_intercept
    worker%tol=self%tol;worker%max_iter=self%max_iter;worker%random_state=self%random_state
    do h=1,heads
      channel=h;if(joint)channel=1
      allocate(averaged(merge(m,1,joint),q));averaged=0;chosen_c=0;chosen_ratio=0
      if(self%refit)then
        do r=1,nr
          do j=1,nc
            totals(j+(r-1)*nc)=sum(self%elastic_score_paths_(channel,:,j,r))
          end do
        end do
        best=logistic_cv_best(totals);bc=modulo(best-1,nc)+1;br=(best-1)/nc+1
        chosen_c=self%cs_(bc);chosen_ratio=self%l1_ratios(br)
        self%best_c_indices_by_class_(channel,:)=bc;self%best_l1_indices_by_class_(channel,:)=br
        do f=1,nf
          if(joint)then
            averaged=averaged+self%elastic_coefs_paths_(:,f,bc,br,:)
          else
            averaged(1,:)=averaged(1,:)+self%elastic_coefs_paths_(h,f,bc,br,:)
          end if
        end do
      else
        do f=1,nf
          do r=1,nr
            do j=1,nc
              totals(j+(r-1)*nc)=self%elastic_score_paths_(channel,f,j,r)
            end do
          end do
          best=logistic_cv_best(totals);bc=modulo(best-1,nc)+1;br=(best-1)/nc+1
          self%best_c_indices_by_class_(channel,f)=bc;self%best_l1_indices_by_class_(channel,f)=br
          chosen_c=chosen_c+self%cs_(bc);chosen_ratio=chosen_ratio+self%l1_ratios(br)
          if(joint)then
            averaged=averaged+self%elastic_coefs_paths_(:,f,bc,br,:)
          else
            averaged(1,:)=averaged(1,:)+self%elastic_coefs_paths_(h,f,bc,br,:)
          end if
          self%converged_=self%converged_.and.self%elastic_converged_paths_(h,f,bc,br)
        end do
        chosen_c=chosen_c/nf;chosen_ratio=chosen_ratio/nf
      end if
      averaged=averaged/nf
      if(joint)then
        self%c_=chosen_c;self%l1_ratio_=chosen_ratio;self%refit_init_=averaged
        do i=2,m
          self%best_c_indices_by_class_(i,:)=self%best_c_indices_by_class_(1,:)
          self%best_l1_indices_by_class_(i,:)=self%best_l1_indices_by_class_(1,:)
        end do
      else
        self%c_(h)=chosen_c;self%l1_ratio_(h)=chosen_ratio;self%refit_init_(h,:)=averaged(1,:)
      end if
      do f=1,nf
        br=self%best_l1_indices_by_class_(channel,f)
        if(joint)then
          self%coefs_paths_(:,f,:,:)=self%elastic_coefs_paths_(:,f,:,br,:)
          self%score_paths_(:,f,:)=self%elastic_score_paths_(:,f,:,br)
        else
          self%coefs_paths_(h,f,:,:)=self%elastic_coefs_paths_(h,f,:,br,:)
          self%score_paths_(h,f,:)=self%elastic_score_paths_(h,f,:,br)
        end if
        self%n_iter_paths_(h,f,:)=self%elastic_n_iter_paths_(h,f,:,br)
        self%converged_paths_(h,f,:)=self%elastic_converged_paths_(h,f,:,br)
      end do
      if(self%refit)then
        allocate(point(rows,q));point=0
        if(joint)then
          target=encoded
          if(k==2)then
            point(1,:)=-averaged(1,:);point(2,:)=averaged(1,:)
          else
            point=averaged
          end if
        else
          positive=h-1;if(k==2)positive=1
          target=merge(1,0,encoded==positive);point=averaged
        end if
        worker%c=chosen_c;worker%l1_ratio=chosen_ratio
        memory=logistic_sag_state();call rng%seed(self%random_state)
        call logistic_sag_call(worker,point,target,fit_weight,rng,memory,iterations,ok,message,dense,sparse,maxnorm)
        self%n_iter_per_class_(h)=iterations;self%converged_per_class_(h)=ok;self%optimization_messages_(h)=message
        self%n_iter_=max(self%n_iter_,iterations);self%converged_=self%converged_.and.ok
        if(joint)then
          if(k==2)then
            self%coef_=point(2:2,:p);if(self%fit_intercept)self%intercept_=point(2:2,q)
          else
            self%coef_=point(:,:p);if(self%fit_intercept)self%intercept_=point(:,q)
          end if
        else
          self%coef_(h,:)=point(1,:p);if(self%fit_intercept)self%intercept_(h)=point(1,q)
        end if
        deallocate(point)
      else
        if(joint)then
          self%coef_=averaged(:,:p);if(self%fit_intercept)self%intercept_=averaged(:,q)
        else
          self%coef_(h,:)=averaged(1,:p);if(self%fit_intercept)self%intercept_(h)=averaged(1,q)
        end if
      end if
      deallocate(averaged)
    end do
    self%scores_=self%score_paths_(1,:,:);self%best_c_indices_=self%best_c_indices_by_class_(1,:)
    self%n_iter_path_=maxval(self%n_iter_paths_,dim=1);self%converged_path_=all(self%converged_paths_,dim=1)
    if(self%refit)then
      selected=1
      do h=1,heads
        if(.not.self%converged_per_class_(h))then
          selected=h;exit
        end if
      end do
      self%optimization_message_=self%optimization_messages_(selected)
    end if
  end subroutine

  subroutine logistic_cv_prepare(self,y,n,p,sample_weight,raw_weight,fit_weight)
    class(logistic_regression_cv),intent(inout)::self
    integer,intent(in)::y(:),n,p
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable,intent(out)::raw_weight(:),fit_weight(:)
    real(dp)::bound
    integer::k,c,i,j
    self%classes_=unique_labels(y); k=size(self%classes_)
    call require(k>=2,'LogisticRegressionCV requires at least two classes')
    call require(any(self%multi_class==[character(16)::'auto','ovr','multinomial']),'unsupported LogisticRegressionCV multi_class')
    if(self%solver=='native-newton')call require(self%multi_class=='auto','native Newton CV supports auto multiclass only')
    call require(ieee_is_finite(self%tol),'nonfinite LogisticRegressionCV tolerance')
    if((self%solver=='lbfgs'.or.self%solver=='newton-cg'.or.self%solver=='newton-cholesky'.or.self%solver=='sag'.or.self%solver=='saga'))then
      call require(self%tol>=0.and.self%max_iter>=0,'invalid LogisticRegressionCV solver controls')
    else
      call require(self%tol>0.and.self%max_iter>=0,'invalid LogisticRegressionCV solver controls')
    end if
    call require(logistic_cv_scoring_supported(self%scoring),'unknown LogisticRegressionCV scoring mode')
    if(self%scoring=='roc_auc') call require(k==2.or.(self%solver=='lbfgs'.or.self%solver=='newton-cg'.or.self%solver=='newton-cholesky').and.self%multi_class=='ovr'.or.self%solver=='liblinear'.or.(self%solver=='sag'.or.self%solver=='saga').and.self%multi_class=='ovr', &
      'LogisticRegressionCV ROC AUC requires binary scoring heads')
    if(allocated(self%cs)) then
      call require(size(self%cs)>0,'LogisticRegressionCV C grid must be nonempty')
      call require(all(ieee_is_finite(self%cs)),'LogisticRegressionCV Cs must be finite')
      call require(all(self%cs>0),'LogisticRegressionCV Cs must be positive')
      self%cs_=self%cs
    else
      call require(self%n_cs>0,'LogisticRegressionCV n_cs must be positive')
      if(allocated(self%cs_)) deallocate(self%cs_)
      allocate(self%cs_(self%n_cs)); self%cs_=1.e-4_dp
      if(self%n_cs>1) self%cs_=[(10._dp**(-4+8*real(j-1,dp)/real(self%n_cs-1,dp)),j=1,self%n_cs)]
    end if
    call require(any(self%solver==[character(16)::'native-newton','lbfgs','newton-cg','newton-cholesky','liblinear','sag','saga']),'unsupported LogisticRegressionCV solver')
    if(allocated(self%elastic_coefs_paths_))deallocate(self%elastic_coefs_paths_,self%elastic_score_paths_, &
      self%elastic_n_iter_paths_,self%elastic_converged_paths_,self%best_l1_indices_by_class_)
    if(self%solver=='liblinear')then
      call logistic_liblinear_controls(self)
    else if(self%solver=='sag'.or.self%solver=='saga')then
      call require(self%penalty/='none','LogisticRegressionCV does not support no penalty')
      if(self%penalty=='elasticnet')then
        call require(allocated(self%l1_ratios),'elastic-net CV requires l1_ratios')
        call require(size(self%l1_ratios)>0,'elastic-net CV requires a nonempty l1_ratios grid')
        call require(all(ieee_is_finite(self%l1_ratios)),'elastic-net CV l1_ratios must be finite')
        call require(all(self%l1_ratios>=0).and.all(self%l1_ratios<=1),'CV l1_ratios must lie between zero and one')
        self%l1_ratio=self%l1_ratios(1)
      end if
      call logistic_sag_controls(self)
    else
      call require(.not.self%dual,'dual logistic fitting requires liblinear')
      call require(self%penalty=='l2','LogisticRegressionCV supports l2 penalty')
    end if
    self%l1_ratios_=[-1._dp]
    if(self%penalty=='elasticnet')self%l1_ratios_=self%l1_ratios
    self%solver_used_=self%solver
    allocate(raw_weight(n),fit_weight(n)); raw_weight=1
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'LogisticRegressionCV sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'LogisticRegressionCV sample weights must be finite')
      raw_weight=sample_weight
    end if
    call require(all(raw_weight>=0),'LogisticRegressionCV sample weights must be nonnegative')
    bound=sqrt(huge(1._dp))/(16*real(n,dp))
    call require(maxval(raw_weight)<=bound,'LogisticRegressionCV weights exceed working range')
    call require(sum(raw_weight)>0,'LogisticRegressionCV sample weights require positive total')
    call require(.not.(self%class_weight_balanced.and.allocated(self%class_weight)), &
      'LogisticRegressionCV class weight modes are mutually exclusive')
    if(allocated(self%class_weight_)) deallocate(self%class_weight_)
    allocate(self%class_weight_(k)); self%class_weight_=1
    call require(any(self%class_weight_mode==[character(8)::'none','balanced','custom']),'unsupported LogisticRegressionCV class weight mode')
    call require(self%class_weight_mode=='none'.or.(.not.self%class_weight_balanced.and..not.allocated(self%class_weight)), &
      'LogisticRegressionCV class weight interfaces are mutually exclusive')
    if(self%class_weight_mode=='custom')then
      if(allocated(self%class_weights%labels))then
        do c=1,size(self%class_weights%labels)
          call require(any(self%classes_==self%class_weights%labels(c)),'LogisticRegressionCV class map contains unknown labels')
        end do
      end if
      self%class_weight_=compute_class_weight(self%classes_,y,class_weight=self%class_weights)
    else if(self%class_weight_mode=='balanced')then
      self%class_weight_=compute_class_weight(self%classes_,y,mode='balanced')
    else if(allocated(self%class_weight)) then
      call require(size(self%class_weight)==k,'LogisticRegressionCV class weight length mismatch')
      call require(all(ieee_is_finite(self%class_weight)),'LogisticRegressionCV class weights must be finite')
      call require(all(self%class_weight>=0),'LogisticRegressionCV class weights must be nonnegative')
      self%class_weight_=self%class_weight
    else if(self%class_weight_balanced) then
      do c=1,k
        self%class_weight_(c)=real(n,dp)/(real(k,dp)*count(y==self%classes_(c)))
      end do
    end if
    call require(all(ieee_is_finite(self%class_weight_)),'LogisticRegressionCV class weights must be finite')
    call require(all(self%class_weight_>=0),'LogisticRegressionCV class weights must be nonnegative')
    do i=1,n
      c=label_index(self%classes_,y(i)); fit_weight(i)=0
      if(raw_weight(i)==0.or.self%class_weight_(c)==0) cycle
      call require(log(raw_weight(i))+log(self%class_weight_(c))<=log(bound), &
        'LogisticRegressionCV combined weights exceed working range')
      fit_weight(i)=raw_weight(i)*self%class_weight_(c)
    end do
    call require(sum(fit_weight)>0,'LogisticRegressionCV effective weights require positive total')
    call logistic_cv_folds(self,y)
  end subroutine
  subroutine logistic_cv_fit(self,x,y,sample_weight)
    class(logistic_regression_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    type(logistic_regression) :: worker
    real(dp), allocatable :: raw_weight(:),fit_weight(:),initial_coef(:,:),initial_bias(:),averaged(:,:),totals(:)
    integer, allocatable :: train(:),test(:),present_classes(:)
    real(dp) :: bound,mass,chosen_c
    integer :: n,p,k,m,q,nfolds,f,j,c,i,best
    call check_xy(x,size(y)); n=size(y); p=size(x,2)
    call logistic_cv_prepare(self,y,n,p,sample_weight,raw_weight,fit_weight)
    k=size(self%classes_);nfolds=size(self%cv_splits_)
    call require(maxval(abs(x))<=sqrt(huge(1._dp))/(16*real(n,dp)*real(p,dp)*real(k,dp)), &
      'LogisticRegressionCV data exceeds safe Hessian range')
    if((self%solver=='lbfgs'.or.self%solver=='newton-cg'.or.self%solver=='newton-cholesky'.or.self%solver=='liblinear'.or. &
      self%solver=='sag'.or.self%solver=='saga'))then
      if(self%penalty=='elasticnet')then
        call logistic_cv_finish_elastic(self,y,raw_weight,fit_weight,dense=x)
      else
        call logistic_cv_finish_lbfgs(self,y,raw_weight,fit_weight,dense=x)
      end if
      return
    end if
    m=k; if(k==2) m=1
    q=p+merge(1,0,self%fit_intercept); self%n_features_in_=p
    self%path_classes_=self%classes_; if(k==2) self%path_classes_=self%classes_(2:)
    if(allocated(self%coefs_paths_)) deallocate(self%coefs_paths_,self%n_iter_path_,self%converged_path_)
    if(allocated(self%scores_)) deallocate(self%scores_)
    allocate(self%coefs_paths_(m,nfolds,size(self%cs_),q),self%scores_(nfolds,size(self%cs_)), &
      self%n_iter_path_(nfolds,size(self%cs_)),self%converged_path_(nfolds,size(self%cs_)))
    allocate(initial_coef(m,p),initial_bias(m)); worker%fit_intercept=self%fit_intercept
    worker%tol=self%tol; worker%max_iter=self%max_iter;worker%solver=self%solver;worker%penalty=self%penalty;worker%multi_class=self%multi_class
    do f=1,nfolds
      train=self%cv_splits_(f)%train; test=self%cv_splits_(f)%test
      call require(sum(fit_weight(train))>0,'LogisticRegressionCV training weights require positive total')
      call require(sum(raw_weight(test))>0,'LogisticRegressionCV test weights require positive total')
      present_classes=unique_labels(y(train))
      if(k>2) call require(size(present_classes)==k,'LogisticRegressionCV multiclass training fold lacks a class')
      if(self%fit_intercept.and.self%max_iter>0) then
        do c=1,k
          mass=sum(pack(fit_weight(train),y(train)==self%classes_(c)))
          call require(mass>0,'LogisticRegressionCV intercept fit needs positive class mass in every training fold')
        end do
      end if
      initial_coef=0; initial_bias=0
      do j=1,size(self%cs_)
        worker%c=self%cs_(j)
        call logistic_fit_core(worker,x(train,:),y(train),fit_weight(train),initial_coef,initial_bias,self%classes_)
        self%coefs_paths_(:,f,j,:p)=worker%coef_
        if(q>p) self%coefs_paths_(:,f,j,q)=worker%intercept_
        self%n_iter_path_(f,j)=worker%n_iter_; self%converged_path_(f,j)=worker%converged_
        self%scores_(f,j)=logistic_cv_measure(worker,x(test,:),y(test),self%scoring,raw_weight(test))
        initial_coef=worker%coef_; initial_bias=worker%intercept_
      end do
    end do
    self%all_cv_converged_=all(self%converged_path_)
    allocate(averaged(m,q)); averaged=0
    if(allocated(self%best_c_indices_)) deallocate(self%best_c_indices_)
    allocate(self%best_c_indices_(nfolds))
    if(self%refit) then
      totals=sum(self%scores_,dim=1); best=logistic_cv_best(totals)
      self%best_c_indices_=best; chosen_c=self%cs_(best)
      do f=1,nfolds
        averaged=averaged+self%coefs_paths_(:,f,best,:)/nfolds
      end do
    else
      chosen_c=0
      do f=1,nfolds
        best=logistic_cv_best(self%scores_(f,:)); self%best_c_indices_(f)=best
        chosen_c=chosen_c+self%cs_(best)/nfolds
        averaged=averaged+self%coefs_paths_(:,f,best,:)/nfolds
      end do
    end if
    self%c_=spread(chosen_c,1,m); self%c=chosen_c; self%refit_init_=averaged
    if(self%refit) then
      initial_coef=averaged(:,:p); initial_bias=0; if(q>p) initial_bias=averaged(:,q)
      worker%c=chosen_c
      call logistic_fit_core(worker,x,y,fit_weight,initial_coef,initial_bias,self%classes_)
      self%coef_=worker%coef_; self%intercept_=worker%intercept_
      self%n_iter_=worker%n_iter_; self%converged_=worker%converged_
    else
      self%coef_=averaged(:,:p); self%intercept_=spread(0._dp,1,m)
      if(q>p) self%intercept_=averaged(:,q)
      self%n_iter_=0; self%converged_=.true.
      do f=1,nfolds
        self%converged_=self%converged_.and.self%converged_path_(f,self%best_c_indices_(f))
      end do
    end if
    self%score_paths_=spread(self%scores_,1,m)
    self%n_iter_paths_=reshape(self%n_iter_path_,[1,nfolds,size(self%cs_)])
    self%converged_paths_=reshape(self%converged_path_,[1,nfolds,size(self%cs_)])
    self%best_c_indices_by_class_=spread(self%best_c_indices_,1,m)
    self%multi_class_used_='ovr';if(k>2)self%multi_class_used_='multinomial'
    if(allocated(self%optimization_messages_))deallocate(self%optimization_messages_)
    if(self%refit)then
      self%n_iter_per_class_=[self%n_iter_];self%converged_per_class_=[self%converged_]
      allocate(self%optimization_messages_(1));self%optimization_messages_='legacy native Newton CV refit'
      self%optimization_message_=self%optimization_messages_(1)
    else
      self%n_iter_per_class_=[integer::];self%converged_per_class_=[logical::]
      allocate(self%optimization_messages_(0));self%optimization_message_='cross-validated coefficient average'
    end if

  end subroutine

end module
