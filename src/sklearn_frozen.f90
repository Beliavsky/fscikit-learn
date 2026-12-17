! FrozenEstimator contracts: sklearn 1.6.1 frozen/_frozen.py (BSD-3-Clause).
! Typed live-reference/bridge adapters are original MIT contributions.
module sklearn_frozen
  use sklearn_covariance_bridge
  use sklearn_outlier_bridge,only:outlier_leaf,outlier_supported,outlier_score_supported,outlier_method_supported, &
    outlier_response,outlier_response_mutable,outlier_fitted,outlier_features
  use sklearn_linear_model,only:ransac_regressor,regressor_prediction_rank
  use sklearn_imputer_estimators,only:regressor_predict_distribution
  use sklearn_model_selection_features,only:select_from_model,selector_importance_scores
  use sklearn_recursive_bases,only:recursive_importances,recursive_importance_callback
  use sklearn_svm,only:linear_svc,linear_svr,svc,nu_svc,svr,nu_svr
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_forest_core,only:random_forest_regressor,random_forest_classifier
  use sklearn_bagging,only:bagging_regressor,bagging_classifier
  use sklearn_recursive_bases,only:recursive_supported,recursive_allows_nan,recursive_score,recursive_regression,recursive_labels,recursive_probabilities,recursive_decisions
  use sklearn_density,only:kernel_density
  use sklearn_compose,only:transformed_target_regressor
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_probability_storage,only:multioutput_probability
  use sklearn_matrix_classification,only:matrix_classifier_supported,classifier_matrix_response,classifier_metadata,matrix_classifier_method
  use sklearn_matrix_regression,only:matrix_regressor_supported,predict_matrix_regressor
  use sklearn_sparse_base_dispatch,only:sparse_regression
  use sklearn_metrics,only:r2_score,accuracy_score
  use sklearn_iterative_impute,only:iterative_imputer
  use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
  use sklearn_cluster,only:mean_shift,affinity_propagation
  use sklearn_kmeans_composition
  use sklearn_transductive_composition,only:transductive_supported,transductive_fitted,transductive_features
  use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
  use sklearn_mixture_protocol,only:component_predictor_supported
  use sklearn_sparse_leaf_dispatch,only:sparse_probabilities,sparse_decisions
  use sklearn_pairwise_protocol,only:component_pairwise
  use sklearn_discriminant_analysis,only:quadratic_discriminant_analysis
  use sklearn_common, only: dp,require
  use sklearn_transformer_protocol, only: dense_transformer
  use sklearn_feature_extraction, only: feature_string
  use sklearn_feature_composition,only:unsupervised_score_supported,score_samples_supported,model_unsupervised_score,model_score_samples
  use sklearn_sparse,only:csr_matrix
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_feature_composition, only: supported,transform_model,model_names,input_names,column_transformer,feature_union, &
    mixed_transform_model,sparse_transform_model,mutable_transform_model
  use sklearn_base_dispatch, only: base_supported,base_fitted,base_classes,base_proba,base_decision, &
    labels,regression,probabilities,decisions
  use sklearn_preprocessing, only: standard_scaler,minmax_scaler,maxabs_scaler,robust_scaler,simple_imputer, &
    one_hot_encoder,ordinal_encoder,knn_imputer,missing_indicator,power_transformer,quantile_transformer, &
    kbins_discretizer,spline_transformer
  use sklearn_function_transformer, only: function_transformer
  use sklearn_decomposition, only: pca,truncated_svd,factor_analysis,latent_dirichlet_allocation
  use sklearn_feature_selection, only: variance_threshold
  use sklearn_linear_model, only: linear_regression,logistic_regression,perceptron,passive_aggressive_classifier,tweedie_regressor
  use sklearn_sgd, only: sgd_classifier,sgd_regressor
  use sklearn_neural_network, only: mlp_classifier,mlp_regressor
  use sklearn_neighbors, only: kneighbors_classifier,kneighbors_regressor
  use sklearn_tree, only: decision_tree_classifier,decision_tree_regressor
  use sklearn_naive_bayes, only: gaussian_nb,multinomial_nb
  use sklearn_kernel_ridge, only: kernel_ridge
  use sklearn_dummy, only: dummy_regressor
  use sklearn_composite_scores, only: regression_score,score_weights
  use sklearn_ieee_math, only: ieee_mean
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_negative_inf
  implicit none
  private
  public :: frozen_estimator,frozen_parameters
  ! Internal adapters used by pipeline; not facade algorithms.
  public :: frozen_model_fitted,frozen_model_features
  type :: frozen_parameters
    class(*), pointer :: estimator=>null()
  end type
  type, extends(dense_transformer) :: frozen_estimator
    class(*), pointer :: estimator=>null()
  contains
    procedure,private::frozen_predict_dense_mutable,frozen_predict_csr_mutable
    generic::predict_mutable=>frozen_predict_dense_mutable,frozen_predict_csr_mutable
    procedure,private::frozen_predict_matrix_dense_mutable,frozen_predict_matrix_csr_mutable
    generic::predict_matrix_mutable=>frozen_predict_matrix_dense_mutable,frozen_predict_matrix_csr_mutable
    procedure,private::frozen_predict_class_dense_mutable,frozen_predict_class_csr_mutable
    generic::predict_class_mutable=>frozen_predict_class_dense_mutable,frozen_predict_class_csr_mutable
    procedure,private::frozen_predict_class_matrix_dense_mutable,frozen_predict_class_matrix_csr_mutable
    generic::predict_class_matrix_mutable=>frozen_predict_class_matrix_dense_mutable,frozen_predict_class_matrix_csr_mutable
    procedure,private::frozen_predict_proba_dense_mutable,frozen_predict_proba_csr_mutable
    generic::predict_proba_mutable=>frozen_predict_proba_dense_mutable,frozen_predict_proba_csr_mutable
    procedure,private::frozen_predict_log_proba_dense_mutable,frozen_predict_log_proba_csr_mutable
    generic::predict_log_proba_mutable=>frozen_predict_log_proba_dense_mutable,frozen_predict_log_proba_csr_mutable
    procedure,private::frozen_decision_function_dense_mutable,frozen_decision_function_csr_mutable
    generic::decision_function_mutable=>frozen_decision_function_dense_mutable,frozen_decision_function_csr_mutable
    procedure,private::frozen_predict_proba_multioutput_dense_mutable,frozen_predict_proba_multioutput_csr_mutable
    generic::predict_proba_multioutput_mutable=>frozen_predict_proba_multioutput_dense_mutable,frozen_predict_proba_multioutput_csr_mutable
    procedure,private::frozen_predict_log_proba_multioutput_dense_mutable,frozen_predict_log_proba_multioutput_csr_mutable
    generic::predict_log_proba_multioutput_mutable=>frozen_predict_log_proba_multioutput_dense_mutable,frozen_predict_log_proba_multioutput_csr_mutable
    procedure,private::frozen_response_dense_mutable,frozen_response_csr_mutable
    generic::response_matrix_mutable=>frozen_response_dense_mutable,frozen_response_csr_mutable
    procedure,private::frozen_score_dense_real_mutable,frozen_score_dense_integer_mutable,frozen_score_dense_matrix_mutable,frozen_score_dense_integer_matrix_mutable,frozen_score_dense_none_mutable,frozen_score_csr_real_mutable,frozen_score_csr_integer_mutable,frozen_score_csr_matrix_mutable,frozen_score_csr_integer_matrix_mutable,frozen_score_csr_none_mutable
    generic::score_mutable=>frozen_score_dense_real_mutable,frozen_score_dense_integer_mutable,frozen_score_dense_matrix_mutable,frozen_score_dense_integer_matrix_mutable,frozen_score_dense_none_mutable,frozen_score_csr_real_mutable,frozen_score_csr_integer_mutable,frozen_score_csr_matrix_mutable,frozen_score_csr_integer_matrix_mutable,frozen_score_csr_none_mutable
    procedure,private::frozen_samples_dense_public_mutable,frozen_samples_csr_public_mutable
    generic::score_samples_mutable=>frozen_samples_dense_public_mutable,frozen_samples_csr_public_mutable
    procedure,private::frozen_weighted_dense_mutable,frozen_weighted_csr_mutable
    generic::score_weighted_mutable=>frozen_weighted_dense_mutable,frozen_weighted_csr_mutable
    procedure :: set_params=>frozen_set
    procedure :: get_params=>frozen_get
    procedure :: get_estimator=>frozen_target
    procedure :: clone=>frozen_clone
    procedure :: fit=>frozen_fit
    procedure :: fit_data=>frozen_fit_data
    procedure::fit_storage=>frozen_fit_storage,fit_map_storage=>frozen_fit_map_storage,map_storage=>frozen_map_storage
    procedure::map_storage_mutable=>frozen_map_storage_mutable
    procedure::bridge_response_readonly=>frozen_response_readonly
    procedure::bridge_score_readonly=>frozen_score_readonly
    procedure::bridge_response_mutable=>frozen_response_mutable
    procedure::bridge_score_mutable=>frozen_score_mutable
    procedure::bridge_samples_mutable=>frozen_samples_mutable
    procedure::bridge_metadata=>frozen_metadata
    procedure::bridge_target_rank=>frozen_target_rank
    procedure::transform_mutable=>frozen_transform_mutable
    procedure,private::frozen_mixed_dense_mutable,frozen_mixed_csr_mutable
    generic::transform_mixed_mutable=>frozen_mixed_dense_mutable,frozen_mixed_csr_mutable
    procedure::bridge_weighted_score_storage=>frozen_weighted_score_storage
    procedure,private::frozen_weighted_score_dense,frozen_weighted_score_csr
    generic::score_weighted=>frozen_weighted_score_dense,frozen_weighted_score_csr
    procedure :: is_fitted=>frozen_fitted
    procedure :: has_method=>frozen_supports
    procedure :: bridge_supports=>frozen_supports
    procedure :: bridge_kind=>frozen_kind
    procedure :: bridge_allows_nan=>frozen_allows_nan
    procedure :: bridge_pairwise=>frozen_pairwise
    procedure :: bridge_fit_unsupervised=>frozen_fit_unsupervised
    procedure :: bridge_fit_regression=>frozen_fit_regression
    procedure :: bridge_regression=>frozen_regression
    procedure :: bridge_fit_classification_matrix=>frozen_fit_classification_matrix
    procedure :: bridge_fit_classification=>frozen_fit_classification
    procedure :: bridge_component_decision=>frozen_component_decision
    procedure :: bridge_prediction_rank=>frozen_prediction_rank
    procedure :: bridge_predict_distribution=>frozen_predict_distribution
    procedure :: bridge_importances=>frozen_importances
    procedure :: bridge_features=>frozen_features
    procedure :: can_transform=>frozen_can_transform
    procedure :: map_data=>frozen_transform
    procedure :: transform=>frozen_transform
    procedure :: can_inverse=>frozen_can_inverse
    procedure :: inverse_data=>frozen_inverse
    procedure :: inverse_transform=>frozen_inverse
    procedure :: feature_names=>frozen_names
    procedure :: get_feature_names_out=>frozen_names
    procedure :: predict=>frozen_predict
    procedure :: bridge_predict=>frozen_predict
    procedure :: predict_class=>frozen_labels
    procedure :: bridge_component_labels=>frozen_component_labels
    procedure :: bridge_component_proba=>frozen_component_proba
    procedure :: bridge_labels=>frozen_labels
    procedure :: predict_matrix=>frozen_matrix
    procedure :: predict_multioutput=>frozen_matrix
    procedure :: bridge_matrix=>frozen_matrix
    procedure :: predict_indicator=>frozen_indicator
    procedure,private::class_matrix_dense=>frozen_indicator,class_matrix_csr=>frozen_indicator_csr
    generic::predict_class_matrix=>class_matrix_dense,class_matrix_csr
    procedure,private::response_dense=>frozen_response_dense_readonly,response_csr=>frozen_response_csr_readonly
    generic::response_matrix=>response_dense,response_csr
    procedure :: predict_proba=>frozen_proba
    procedure :: bridge_proba=>frozen_proba
    procedure :: predict_log_proba=>frozen_log_proba
    procedure :: bridge_log_proba=>frozen_log_proba
    procedure :: decision_function=>frozen_decision
    procedure :: bridge_decision=>frozen_decision
    procedure :: get_classes=>frozen_classes
    procedure :: bridge_classes=>frozen_classes
    procedure :: bridge_score_real=>frozen_score_real
    procedure :: bridge_score_integer=>frozen_score_integer
    procedure :: bridge_score_matrix=>frozen_score_matrix
    procedure::bridge_score_storage=>frozen_score_storage,bridge_samples_storage=>frozen_samples_storage
    procedure,private::score_csr,frozen_samples_csr,score_csr_real,score_csr_integer,score_csr_matrix,score_csr_integer_matrix
    procedure :: bridge_score_unsupervised=>frozen_score_unsupervised
    procedure,private::frozen_score_samples
    generic::score_samples=>frozen_score_samples,frozen_samples_csr
    procedure :: bridge_score_samples=>frozen_score_samples
    procedure, private :: score_indicator=>frozen_score_indicator
    generic :: score=>bridge_score_real,bridge_score_integer,bridge_score_matrix,score_indicator,bridge_score_unsupervised, &
      score_csr,score_csr_real,score_csr_integer,score_csr_matrix,score_csr_integer_matrix
  end type
contains
  recursive integer function frozen_prediction_rank(self)result(rank)
    class(frozen_estimator),intent(in)::self
    rank=1;if(.not.associated(self%estimator))return
    select type(model=>self%estimator)
    class is(decision_tree_regressor)
      if(model%n_outputs_>1)rank=2
    class default
      rank=regressor_prediction_rank(model)
    end select
  end function
  recursive subroutine frozen_predict_distribution(self,x,mean,std)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable,intent(out)::mean(:),std(:)
    call ready(self,'predict')
    call regressor_predict_distribution(self%estimator,x,mean,std)
  end subroutine
  recursive function frozen_importances(self,path,norm_order,square)result(scores)
    class(frozen_estimator),intent(in)::self
    character(*),intent(in)::path
    real(dp),intent(in)::norm_order
    logical,optional,intent(in)::square
    real(dp),allocatable::scores(:)
    type(select_from_model)::delegate
    procedure(recursive_importance_callback),pointer::callback
    character(:),allocatable::tail
    call require(associated(self%estimator),'FrozenEstimator has no wrapped estimator')
    tail=path
    if(index(tail,'estimator.')==1)then
      tail=tail(len('estimator.')+1:)
      call require(tail/='auto'.and.tail/='callback','FrozenEstimator path requires a learned attribute')
    endif
    call require(len_trim(tail)>0,'FrozenEstimator importance path has no attribute')
    if(present(square))then
      if(square)then
        nullify(callback);scores=recursive_importances(self%estimator,tail,callback);return
      endif
    endif
    delegate%importance_getter=tail;delegate%norm_order=norm_order
    scores=selector_importance_scores(delegate,self%estimator)
  end function
  recursive logical function frozen_allows_nan(self)result(ok)
    class(frozen_estimator),intent(in)::self
    ok=.false.;if(.not.associated(self%estimator))return
    select type(model=>self%estimator)
    class is(dense_transformer);ok=model%bridge_allows_nan()
    class default;ok=recursive_allows_nan(model)
    end select
  end function
  recursive integer function frozen_target_rank(self)result(rank)
    class(frozen_estimator),intent(in)::self
    rank=1
    if(.not.associated(self%estimator))return
    select type(model=>self%estimator)
    class is(decision_tree_regressor);if(model%n_outputs_>1)rank=2
    class is(decision_tree_classifier);if(model%n_outputs_>1)rank=2
    class is(random_forest_regressor);if(model%n_outputs_>1)rank=2
    class is(random_forest_classifier);if(model%n_outputs_>1)rank=2
    type is(bagging_regressor);if(model%n_outputs_>1)rank=2
    type is(transformed_target_regressor);rank=model%bridge_target_rank()
    class is(linear_regression);rank=merge(2,1,model%matrix_target_)
    class is(dense_transformer);rank=model%bridge_target_rank()
    end select
  end function
  recursive function frozen_metadata(self)result(response)
    class(frozen_estimator),intent(in)::self
    type(matrix_prediction)::response
    call require(self%is_fitted(),'FrozenEstimator wrapped estimator is not fitted')
    select type(model=>self%estimator)
    type is(transformed_target_regressor);response=model%bridge_metadata();return
    class is(dense_transformer);response=model%bridge_metadata();return
    end select
    response%vector_response=self%bridge_target_rank()/=2
    if(self%bridge_kind()==1)then
      if(matrix_classifier_supported(self%estimator))then
        response=classifier_metadata(self%estimator)
      else
        response%array_classes=self%get_classes()
      end if
    end if
  end function
  recursive function frozen_response_readonly(self,x,method)result(response)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    real(dp),allocatable::vector(:)
    integer,allocatable::labels(:)
    call ready(self,method)
    if(outlier_leaf(self%estimator))then
      vector=outlier_response(self%estimator,x,method)
      response%values=reshape(vector,[size(vector),1]);response%vector_response=.true.;return
    end if
    select type(model=>self%estimator)
    type is(transformed_target_regressor)
      call require(method=='predict','target regressor has no requested response');response=model%bridge_metadata()
      if(allocated(x%dense))then
        response%values=model%predict_matrix(x%dense)
      else
        response%values=model%predict_matrix(x%sparse)
      endif
      return
    class is(dense_transformer);response=model%bridge_response_readonly(x,method);return
    end select
    if(self%bridge_kind()==1.and.matrix_classifier_supported(self%estimator))then
      if(allocated(x%dense))then
        response=classifier_matrix_response(self%estimator,x%dense,method)
      else
        response=classifier_matrix_response(self%estimator,x%sparse,method)
      end if
      return
    end if
    response=self%bridge_metadata()
    if(method=='predict'.and.self%bridge_kind()==2.and.matrix_regressor_supported(self%estimator))then
      if(allocated(x%dense))then
        response%values=predict_matrix_regressor(self%estimator,x%dense)
      else
        response%values=predict_matrix_regressor(self%estimator,x%sparse)
      end if
      if(size(response%values,2)>1)response%vector_response=.false.
      return
    end if
    select case(method)
    case('predict')
      if(component_predictor_supported(self))then
        labels=self%bridge_component_labels(x);response%values=reshape(real(labels,dp),[size(labels),1])
      else if(allocated(x%dense))then
        if(self%bridge_kind()==1)then
          labels=self%predict_class(x%dense);response%values=reshape(real(labels,dp),[size(labels),1])
        else
          response%values=self%predict_matrix(x%dense)
        end if
      else
        if(self%bridge_kind()==1)then
          labels=recursive_labels(self%estimator,stored=x%sparse);response%values=reshape(real(labels,dp),[size(labels),1])
        else
          vector=recursive_regression(self%estimator,stored=x%sparse);response%values=reshape(vector,[size(vector),1])
        endif
      end if
    case('predict_proba')
      response%values=self%bridge_component_proba(x);response%vector_response=.false.
    case('predict_log_proba')
      call require(allocated(x%dense),'frozen leaf log probabilities require dense input')
      response%values=self%predict_log_proba(x%dense);response%vector_response=.false.
    case('decision_function')
      response%values=self%bridge_component_decision(x);response%vector_response=size(response%values,2)==1
    case default;call require(.false.,'unsupported mutable frozen response method')
    end select
  end function
  recursive real(dp)function frozen_score_readonly(self,x,y,sample_weight,vector_target)result(value)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::y(:,:),sample_weight(:)
    logical,optional,intent(in)::vector_target
    type(matrix_prediction)::response
    logical::vector
    if(associated(self%estimator))then
      if(outlier_score_supported(self%estimator))then
        call ready(self,'score');call require(present(y),'frozen outlier score requires targets')
        response=self%bridge_response_readonly(x,'predict')
        value=accuracy_score(y,response%values,sample_weight=sample_weight);return
      end if
    end if
    if(.not.present(y))then
      value=self%bridge_weighted_score_storage(x,sample_weight);return
    endif
    call ready(self,'score')
    if(unsupervised_score_supported(self%estimator))then
      value=self%bridge_weighted_score_storage(x,sample_weight);return
    endif
    call require(size(y,2)>0,'frozen score target must have an output')
    vector=.false.;if(present(vector_target))vector=vector_target
    select type(model=>self%estimator)
    type is(transformed_target_regressor)
      if(allocated(x%dense))then
        if(vector)then
          value=model%score(x%dense,y(:,1),sample_weight)
        else
          value=model%score(x%dense,y,sample_weight)
        endif
      else
        if(vector)then
          value=model%score(x%sparse,y(:,1),sample_weight)
        else
          value=model%score(x%sparse,y,sample_weight)
        endif
      endif
      return
    class is(dense_transformer)
      value=model%bridge_score_readonly(x,y,sample_weight,vector_target);return
    class is(tweedie_regressor)
      call require(vector,'Tweedie score requires a one-dimensional target')
      call require(size(y,2)==1,'Tweedie score requires one response')
      if(allocated(x%dense))then
        value=recursive_score(model,x=x%dense,yr=y(:,1),sample_weight=sample_weight)
      else
        value=recursive_score(model,stored=x%sparse,yr=y(:,1),sample_weight=sample_weight)
      endif
      return
    end select
    response=self%bridge_response_readonly(x,'predict')
    call require(allocated(response%values),'frozen score requires an array prediction')
    if(self%bridge_kind()==1)then
      value=accuracy_score(y,response%values,sample_weight=sample_weight)
    else
      value=r2_score(y,response%values,sample_weight=sample_weight)
    endif
  end function
  recursive function frozen_response_dense_readonly(self,x,method)result(response)
    class(frozen_estimator),intent(in)::self
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::method
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x;response=self%bridge_response_readonly(input,method)
  end function
  recursive function frozen_response_csr_readonly(self,x,method)result(response)
    class(frozen_estimator),intent(in)::self
    type(csr_matrix),intent(in)::x
    character(*),intent(in)::method
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x;response=self%bridge_response_readonly(input,method)
  end function
  recursive function frozen_response_mutable(self,x,method)result(response)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    real(dp),allocatable::vector(:)
    integer,allocatable::labels(:)
    call ready(self,method)
    if(outlier_leaf(self%estimator))then
      vector=outlier_response_mutable(self%estimator,x,method)
      response%values=reshape(vector,[size(vector),1]);response%vector_response=.true.;return
    end if
    select type(model=>self%estimator)
    type is(transformed_target_regressor);response=model%bridge_response_mutable(x,method);return
    class is(dense_transformer);response=model%bridge_response_mutable(x,method);return
    end select
    if(self%bridge_kind()==1.and.matrix_classifier_supported(self%estimator))then
      if(allocated(x%dense))then
        response=classifier_matrix_response(self%estimator,x%dense,method)
      else
        response=classifier_matrix_response(self%estimator,x%sparse,method)
      end if
      return
    end if
    response=self%bridge_metadata()
    if(method=='predict'.and.self%bridge_kind()==2.and.matrix_regressor_supported(self%estimator))then
      if(allocated(x%dense))then
        response%values=predict_matrix_regressor(self%estimator,x%dense)
      else
        response%values=predict_matrix_regressor(self%estimator,x%sparse)
      end if
      if(size(response%values,2)>1)response%vector_response=.false.
      return
    end if
    select case(method)
    case('predict')
      if(component_predictor_supported(self))then
        labels=self%bridge_component_labels(x);response%values=reshape(real(labels,dp),[size(labels),1])
      else if(allocated(x%dense))then
        if(self%bridge_kind()==1)then
          labels=self%predict_class(x%dense);response%values=reshape(real(labels,dp),[size(labels),1])
        else
          response%values=self%predict_matrix(x%dense)
        end if
      else
        if(self%bridge_kind()==1)then
          labels=recursive_labels(self%estimator,stored=x%sparse);response%values=reshape(real(labels,dp),[size(labels),1])
        else
          vector=recursive_regression(self%estimator,stored=x%sparse);response%values=reshape(vector,[size(vector),1])
        endif
      end if
    case('predict_proba')
      response%values=self%bridge_component_proba(x);response%vector_response=.false.
    case('predict_log_proba')
      call require(allocated(x%dense),'frozen leaf log probabilities require dense input')
      response%values=self%predict_log_proba(x%dense);response%vector_response=.false.
    case('decision_function')
      response%values=self%bridge_component_decision(x);response%vector_response=size(response%values,2)==1
    case default;call require(.false.,'unsupported mutable frozen response method')
    end select
  end function
  recursive real(dp)function frozen_score_mutable(self,x,y,sample_weight,vector_target)result(value)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::y(:,:),sample_weight(:)
    logical,optional,intent(in)::vector_target
    type(matrix_prediction)::response
    logical::vector
    if(associated(self%estimator))then
      if(outlier_score_supported(self%estimator))then
        call ready(self,'score');call require(present(y),'frozen outlier score requires targets')
        response=self%bridge_response_mutable(x,'predict')
        value=accuracy_score(y,response%values,sample_weight=sample_weight);return
      end if
    end if
    call ready(self,'score')
    select type(model=>self%estimator)
    class is(tweedie_regressor)
      value=self%bridge_score_readonly(x,y,sample_weight,vector_target);return
    type is(transformed_target_regressor)
      value=model%bridge_score_mutable(x,y,sample_weight,vector_target);return
    class is(dense_transformer)
      value=model%bridge_score_mutable(x,y,sample_weight,vector_target);return
    end select
    if(.not.present(y).or.unsupervised_score_supported(self%estimator))then
      value=self%bridge_weighted_score_storage(x,sample_weight);return
    end if
    vector=.false.;if(present(vector_target))vector=vector_target
    if(.not.vector)then
      response=self%bridge_response_mutable(x,'predict')
      call require(all(shape(y)==shape(response%values)),'frozen score target shape mismatch')
      call score_weights(sample_weight,size(y,1),'FrozenEstimator')
      if(self%bridge_kind()==1)then
        value=accuracy_score(y,response%values,sample_weight=sample_weight)
      else
        value=r2_score(y,response%values,sample_weight=sample_weight)
      end if
      return
    end if
    if(allocated(x%dense))then
      if(vector)then
        call require(size(y,2)==1,'vector score bridge requires one target column')
        if(self%bridge_kind()==1)then
          call require(all(y==anint(y)),'classifier score requires integral labels')
          value=self%score(x%dense,int(y(:,1)),sample_weight)
        else
          value=self%score(x%dense,y(:,1),sample_weight)
        end if
      else
        value=self%score(x%dense,y,sample_weight)
      end if
    else
      response=self%bridge_response_mutable(x,'predict')
      call require(all(shape(y)==shape(response%values)),'frozen score target shape mismatch')
      call score_weights(sample_weight,size(y,1),'FrozenEstimator')
      if(self%bridge_kind()==1)then
        value=accuracy_score(y,response%values,sample_weight=sample_weight)
      else
        value=r2_score(y,response%values,sample_weight=sample_weight)
      end if
    end if
  end function
  recursive function frozen_samples_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    call ready(self,'score_samples')
    if(outlier_leaf(self%estimator))then
      values=outlier_response_mutable(self%estimator,x,'score_samples');return
    end if
    select type(model=>self%estimator)
    class is(dense_transformer);values=model%bridge_samples_mutable(x)
    class default;values=self%bridge_samples_storage(x)
    end select
  end function
  subroutine frozen_set(self,estimator)
    class(frozen_estimator), intent(inout) :: self
    class(*), target, optional, intent(inout) :: estimator
    if(present(estimator)) self%estimator=>estimator
  end subroutine
  function frozen_get(self,deep) result(params)
    class(frozen_estimator), intent(in) :: self
    logical, optional, intent(in) :: deep
    type(frozen_parameters) :: params
    params%estimator=>self%estimator
  end function
  function frozen_target(self) result(estimator)
    class(frozen_estimator), intent(in) :: self
    class(*), pointer :: estimator
    estimator=>self%estimator
  end function
  function frozen_clone(self) result(alias)
    class(frozen_estimator), target, intent(inout) :: self
    class(frozen_estimator), pointer :: alias
    alias=>self
  end function
  subroutine frozen_fit(self,x,y,sample_weight)
    class(frozen_estimator), intent(inout) :: self
    class(*), optional, intent(in) :: x(..),y(..),sample_weight(..)
    call require(self%is_fitted(),'FrozenEstimator wrapped estimator is not fitted')
  end subroutine
  recursive subroutine frozen_fit_unsupervised(self,x,sample_weight)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit()
  end subroutine
  recursive subroutine frozen_fit_regression(self,x,y,vector_target,sample_weight)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::vector_target
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit()
  end subroutine
  recursive function frozen_regression(self,x)result(values)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:),vector(:)
    call ready(self,'predict')
    if(outlier_leaf(self%estimator))then
      vector=outlier_response(self%estimator,x,'predict');values=reshape(vector,[size(vector),1]);return
    end if
    select type(model=>self%estimator)
    class is(dense_transformer)
      values=model%bridge_regression(x)
    class default
      if(allocated(x%dense))then
        values=self%predict_matrix(x%dense)
      else if(matrix_regressor_supported(model))then
        values=predict_matrix_regressor(model,x%sparse)
      else
        vector=recursive_regression(model,stored=x%sparse);values=reshape(vector,[size(vector),1])
      end if
    end select
  end function
  recursive subroutine frozen_fit_classification_matrix(self,x,y,sample_weight)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit()
  end subroutine
  recursive subroutine frozen_fit_classification(self,x,y,sample_weight)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit()
  end subroutine
  recursive function frozen_component_decision(self,x)result(values)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:),vector(:)
    call ready(self,'decision_function')
    if(outlier_leaf(self%estimator))then
      vector=outlier_response(self%estimator,x,'decision_function');values=reshape(vector,[size(vector),1]);return
    end if
    select type(model=>self%estimator)
    class is(dense_transformer);values=model%bridge_component_decision(x)
    class default
      if(allocated(x%dense))then
        values=self%decision_function(x%dense)
      else
        values=recursive_decisions(self%estimator,stored=x%sparse)
      endif
    end select
  end function
  subroutine frozen_fit_data(self,x,feature_names)
    class(frozen_estimator), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    call self%fit()
  end subroutine
  recursive logical function frozen_model_fitted(model) result(ok)
    class(*), intent(in) :: model
    ok=.false.
    if(covariance_leaf(model))then
      ok=covariance_fitted(model);return
    end if
    if(outlier_leaf(model))then
      ok=outlier_fitted(model);return
    end if
    if(transductive_supported(model))then
      ok=transductive_fitted(model);return
    end if
    if(kmeans_supported(model))then
      ok=kmeans_fitted(model);return
    end if
    select type(model)
    type is(hist_gradient_boosting_regressor);ok=allocated(model%predictors_)
    type is(hist_gradient_boosting_classifier);ok=allocated(model%predictors_)
    class is(random_forest_regressor);ok=allocated(model%estimators_)
    class is(random_forest_classifier);ok=allocated(model%estimators_)
    type is(bagging_regressor);ok=allocated(model%estimators_)
    type is(bagging_classifier);ok=allocated(model%estimators_)
    type is(kernel_density);ok=allocated(model%x_)
    type is(transformed_target_regressor);ok=allocated(model%regressor_).and.allocated(model%transformer_)
    class is(dense_transformer);ok=model%is_fitted()
    type is(function_transformer);ok=.true.
    type is(mlp_classifier);ok=allocated(model%layers_)
    type is(mlp_regressor);ok=allocated(model%layers_)
    type is(ransac_regressor);ok=allocated(model%inlier_mask_)
    class is(linear_regression);ok=allocated(model%coef_).or.allocated(model%coef_matrix_)
    type is(sgd_regressor);ok=allocated(model%coef_)
    type is(kneighbors_regressor);ok=allocated(model%y_matrix_)
    type is(kneighbors_classifier);ok=allocated(model%y_matrix_)
    class is(decision_tree_regressor);ok=allocated(model%nodes_)
    type is(kernel_ridge);ok=allocated(model%dual_coef_)
    type is(dummy_regressor);ok=model%fitted_
    type is(standard_scaler);ok=model%n_features_in_>0
    type is(minmax_scaler);ok=allocated(model%scale_)
    type is(maxabs_scaler);ok=allocated(model%scale_)
    type is(robust_scaler);ok=model%n_features_in_>0
    type is(simple_imputer);ok=allocated(model%statistics_)
    type is(one_hot_encoder);ok=allocated(model%categories_)
    type is(ordinal_encoder);ok=allocated(model%categories_)
    type is(iterative_imputer);ok=allocated(model%imputation_sequence_)
    type is(knn_imputer);ok=allocated(model%valid_mask_)
    type is(missing_indicator);ok=allocated(model%features_)
    type is(power_transformer);ok=allocated(model%lambdas_)
    type is(quantile_transformer);ok=allocated(model%quantiles_)
    type is(kbins_discretizer);ok=allocated(model%bin_edges_)
    type is(spline_transformer);ok=allocated(model%knots_)
    type is(gaussian_mixture);ok=allocated(model%weights_)
    type is(bayesian_gaussian_mixture);ok=allocated(model%weights_)
    type is(pca);ok=allocated(model%components_)
    type is(factor_analysis);ok=allocated(model%components_)
    type is(latent_dirichlet_allocation);ok=allocated(model%components_)
    type is(truncated_svd);ok=allocated(model%components_)
    type is(variance_threshold);ok=allocated(model%variances_)
    type is(column_transformer);ok=model%is_fitted()
    type is(feature_union);ok=model%is_fitted()
    class default;ok=base_fitted(model)
    end select
  end function
  recursive logical function frozen_fitted(self) result(ok)
    class(frozen_estimator), intent(in) :: self
    ok=.false.;if(associated(self%estimator)) ok=frozen_model_fitted(self%estimator)
  end function
  recursive logical function frozen_pairwise(self)result(value)
    class(frozen_estimator),intent(in)::self
    value=.false.
    if(associated(self%estimator))value=component_pairwise(self%estimator)
  end function
  recursive integer function frozen_kind(self) result(kind)
    class(frozen_estimator), intent(in) :: self
    kind=0;if(.not.associated(self%estimator)) return
    select type(model=>self%estimator)
    type is(transformed_target_regressor);kind=2
    class is(dense_transformer);kind=model%bridge_kind()
    type is(mlp_classifier);kind=1
    type is(mlp_regressor);kind=2
    class default
      if(recursive_supported(model,.true.)) kind=1
      if(recursive_supported(model,.false.)) kind=2
    end select
  end function
  recursive integer function frozen_model_features(model) result(n)
    class(*), intent(in) :: model
    n=0
    if(covariance_leaf(model))then
      n=covariance_features(model);return
    end if
    if(outlier_leaf(model))then
      n=outlier_features(model);return
    end if
    if(transductive_supported(model))then
      n=transductive_features(model);return
    end if
    if(kmeans_supported(model))then
      n=kmeans_features(model);return
    end if
    select type(model)
    type is(hist_gradient_boosting_regressor);n=model%n_features_in_
    type is(hist_gradient_boosting_classifier);n=model%n_features_in_
    class is(random_forest_regressor);n=model%n_features_in_
    class is(random_forest_classifier);n=model%n_features_in_
    type is(bagging_regressor);n=model%n_features_in_
    type is(bagging_classifier);n=model%n_features_in_
    type is(kernel_density);n=model%n_features_in_
    type is(gaussian_process_classifier);n=model%n_features_in_
    type is(gaussian_process_regressor);n=model%n_features_in_
    class is(quadratic_discriminant_analysis);n=model%n_features_in_
    type is(transformed_target_regressor);n=model%n_features_in_
    class is(dense_transformer);n=model%bridge_features()
    type is(mlp_classifier);n=model%n_features_in_
    type is(mlp_regressor);n=model%n_features_in_
    type is(ransac_regressor);n=model%n_features_in_
    class is(linear_regression)
      if(model%matrix_target_)then
        if(allocated(model%coef_matrix_))n=size(model%coef_matrix_,2)
      else
        if(allocated(model%coef_))n=size(model%coef_)
      endif
    type is(linear_svc);n=model%n_features_in_
    type is(linear_svr);n=model%n_features_in_
    type is(svc);n=model%n_features_in_
    type is(nu_svc);n=model%n_features_in_
    type is(svr);n=model%n_features_in_
    type is(nu_svr);n=model%n_features_in_
    class is(logistic_regression);if(allocated(model%coef_)) n=size(model%coef_,2)
    type is(perceptron);if(allocated(model%coef_)) n=size(model%coef_,2)
    type is(passive_aggressive_classifier);if(allocated(model%coef_)) n=size(model%coef_,2)
    type is(sgd_classifier);n=model%n_features_in_
    type is(sgd_regressor);n=model%n_features_in_
    class is(decision_tree_classifier);n=model%n_features_in_
    class is(decision_tree_regressor);n=model%n_features_in_
    type is(gaussian_nb);n=model%n_features_in_
    class is(multinomial_nb);if(allocated(model%feature_log_prob_)) n=size(model%feature_log_prob_,2)
    type is(kneighbors_classifier);n=model%n_features_in_
    type is(kneighbors_regressor);n=model%n_features_in_
    type is(kernel_ridge);if(allocated(model%x_fit_)) n=size(model%x_fit_,2)
    type is(function_transformer);n=model%n_features_in_
    type is(standard_scaler);n=model%n_features_in_
    type is(minmax_scaler);if(allocated(model%scale_)) n=size(model%scale_)
    type is(maxabs_scaler);if(allocated(model%scale_)) n=size(model%scale_)
    type is(robust_scaler);n=model%n_features_in_
    type is(simple_imputer);if(allocated(model%statistics_)) n=size(model%statistics_)
    type is(one_hot_encoder);if(allocated(model%categories_)) n=size(model%categories_)
    type is(ordinal_encoder);n=model%n_features_in_
    type is(iterative_imputer);n=model%n_features_in_
    type is(knn_imputer);n=model%n_features_in_
    type is(missing_indicator);n=model%n_features_in_
    type is(power_transformer);if(allocated(model%lambdas_)) n=size(model%lambdas_)
    type is(quantile_transformer);n=model%n_features_in_
    type is(kbins_discretizer);if(allocated(model%n_bins_)) n=size(model%n_bins_)
    type is(spline_transformer);n=model%n_features_in_
    type is(gaussian_mixture);if(allocated(model%means_))n=size(model%means_,2)
    type is(bayesian_gaussian_mixture);if(allocated(model%means_))n=size(model%means_,2)
    type is(pca);if(allocated(model%components_)) n=size(model%components_,2)
    type is(factor_analysis);if(allocated(model%components_))n=size(model%components_,2)
    type is(latent_dirichlet_allocation);n=model%n_features_in_
    type is(truncated_svd);if(allocated(model%components_)) n=size(model%components_,2)
    type is(variance_threshold);if(allocated(model%variances_)) n=size(model%variances_)
    type is(column_transformer);n=model%n_features_in_
    type is(feature_union);n=model%n_features_in_
    end select
  end function
  recursive integer function frozen_features(self) result(n)
    class(frozen_estimator), intent(in) :: self
    n=0;if(associated(self%estimator)) n=frozen_model_features(self%estimator)
  end function
  recursive logical function frozen_can_transform(self) result(ok)
    class(frozen_estimator), intent(in) :: self
    ok=.false.;if(associated(self%estimator)) ok=supported(self%estimator)
  end function
  recursive logical function frozen_can_inverse(self) result(ok)
    class(frozen_estimator), intent(in) :: self
    ok=.false.;if(.not.associated(self%estimator)) return
    select type(model=>self%estimator)
    class is(dense_transformer);ok=model%can_inverse()
    type is(function_transformer);ok=.true.
    type is(simple_imputer);ok=.true.
    type is(standard_scaler);ok=.true.
    type is(minmax_scaler);ok=.true.
    type is(maxabs_scaler);ok=.true.
    type is(robust_scaler);ok=.true.
    type is(power_transformer);ok=.true.
    type is(quantile_transformer);ok=.true.
    type is(kbins_discretizer);ok=.true.
    type is(ordinal_encoder);ok=.true.
    type is(pca);ok=.true.
    type is(truncated_svd);ok=.true.
    type is(variance_threshold);ok=.true.
    end select
  end function
  recursive logical function frozen_supports(self,name) result(ok)
    class(frozen_estimator), intent(in) :: self
    character(*), intent(in) :: name
    ok=.false.
    if(name=='fit') then
      ok=.true.;return
    end if
    if(name=='fit_regression')then
      ok=self%bridge_kind()==2;return
    endif
    if(name=='fit_classification'.or.name=='fit_classification_matrix')then
      ok=self%bridge_kind()==1;return
    endif
    if(name=='fit_predict'.or.name=='fit_transform') return
    if(.not.associated(self%estimator)) return
    if(outlier_leaf(self%estimator))then
      select case(name)
      case('outlier');ok=.true.
      case('outlier_score','score');ok=outlier_score_supported(self%estimator)
      case('component_predict');ok=outlier_method_supported(self%estimator,'predict')
      case default;ok=outlier_method_supported(self%estimator,name)
      end select
      return
    end if
    select type(model=>self%estimator)
    class is(dense_transformer)
      ok=model%bridge_supports(name);return
    end select
    select case(name)
    case('importance_l1_penalty')
      select type(model=>self%estimator)
      type is(linear_svc);ok=model%penalty=='l1'
      class is(logistic_regression);ok=model%penalty=='l1'
      type is(perceptron);ok=model%penalty=='l1'
      type is(sgd_regressor);ok=model%penalty=='l1'
      type is(sgd_classifier);ok=model%penalty=='l1'
      end select
    case('component_predict');ok=component_predictor_supported(self%estimator)
    case('predict');ok=self%bridge_kind()>0.or.component_predictor_supported(self%estimator)
    case('score','score_samples','score_unsupervised')
      if(name=='score_samples')then
        ok=score_samples_supported(self%estimator)
      else
        ok=unsupervised_score_supported(self%estimator)
        if(name=='score')ok=ok.or.self%bridge_kind()>0
      end if
    case('transform');ok=self%can_transform()
    case('get_feature_names_out')
      ok=self%can_transform()
      select type(model=>self%estimator)
      type is(function_transformer);ok=model%feature_names_out/='none'.or.associated(model%names_func)
      end select
    case('inverse_transform');ok=self%can_inverse()
    case('predict_proba','predict_log_proba')
      select type(model=>self%estimator)
      type is(gaussian_mixture);ok=name=='predict_proba'
      type is(bayesian_gaussian_mixture);ok=name=='predict_proba'
      type is(mlp_classifier);ok=.true.
      type is(kneighbors_classifier);ok=name=='predict_proba'
      class default;ok=matrix_classifier_method(model,name)
      end select
    case('decision_function');ok=matrix_classifier_method(self%estimator,name)
    end select
  end function
  subroutine ready(self,name)
    class(frozen_estimator), intent(in) :: self
    character(*), intent(in) :: name
    call require(self%has_method(name),'FrozenEstimator wrapped estimator has no '//name)
    call require(self%is_fitted(),'FrozenEstimator wrapped estimator is not fitted')
  end subroutine
  recursive function frozen_transform(self,x) result(z)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call ready(self,'transform');z=transform_model(self%estimator,x)
  end function
  recursive function frozen_names(self,input_features) result(names)
    class(frozen_estimator), intent(in) :: self
    type(feature_string), optional, intent(in) :: input_features(:)
    type(feature_string), allocatable :: names(:)
    type(feature_string), allocatable :: input(:)
    character(:),allocatable::text(:),output(:)
    integer :: p,i,width
    call ready(self,'get_feature_names_out')
    select type(model=>self%estimator)
    class is(dense_transformer)
      names=model%feature_names(input_features);return
    type is(feature_union)
      names=model%get_feature_names_out(input_features);return
    type is(column_transformer)
      names=model%get_feature_names_out(input_features);return
    type is(iterative_imputer)
      if(present(input_features))then
        width=1
        do i=1,size(input_features)
          call require(allocated(input_features(i)%text),'frozen input feature name is unallocated')
          width=max(width,len(input_features(i)%text))
        end do
        allocate(character(width)::text(size(input_features)))
        do i=1,size(input_features)
          text(i)=input_features(i)%text
        end do
        output=model%get_feature_names_out(text)
      else
        output=model%get_feature_names_out()
      end if
      allocate(names(size(output)))
      do i=1,size(output)
        names(i)%text=trim(output(i))
      end do
      return
    end select
    p=self%bridge_features()
    if(p==0) then
      call require(present(input_features),'frozen input feature names require explicit names')
      p=size(input_features)
    end if
    input=input_names(p,input_features);names=model_names(self%estimator,input)
  end function
  recursive function frozen_component_labels(self,x)result(values)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    integer,allocatable::values(:)
    call ready(self,'predict')
    if(outlier_leaf(self%estimator))then
      values=int(outlier_response(self%estimator,x,'predict'));return
    end if
    call require(component_predictor_supported(self%estimator),'frozen estimator has no component response')
    if(kmeans_supported(self%estimator))then
      values=labels_kmeans_storage(self%estimator,x);return
    end if
    select type(model=>self%estimator)
    type is(affinity_propagation)
      if(allocated(x%dense))then;values=model%predict(x%dense)
      else;values=model%predict(x%sparse);end if
    type is(mean_shift)
      call require(allocated(x%dense),'MeanShift requires dense feature input');values=model%predict(x%dense)
    type is(gaussian_mixture)
      call require(allocated(x%dense),'mixture response requires dense input');values=model%predict(x%dense)
    type is(bayesian_gaussian_mixture)
      call require(allocated(x%dense),'mixture response requires dense input');values=model%predict(x%dense)
    class is(dense_transformer);values=model%bridge_component_labels(x)
    end select
  end function
  recursive function frozen_component_proba(self,x)result(values)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    call ready(self,'predict_proba')
    if(self%bridge_kind()==1)then
      select type(model=>self%estimator)
      class is(dense_transformer);values=model%bridge_component_proba(x)
      class default
        if(allocated(x%dense))then
          values=self%predict_proba(x%dense)
        else
          values=recursive_probabilities(self%estimator,stored=x%sparse)
        endif
      end select
      return
    endif
    call require(component_predictor_supported(self%estimator),'frozen estimator has no component response')
    select type(model=>self%estimator)
    type is(gaussian_mixture)
      call require(allocated(x%dense),'mixture response requires dense input');values=model%predict_proba(x%dense)
    type is(bayesian_gaussian_mixture)
      call require(allocated(x%dense),'mixture response requires dense input');values=model%predict_proba(x%dense)
    class is(dense_transformer);values=model%bridge_component_proba(x)
    end select
  end function
  recursive function frozen_predict(self,x) result(y)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:)
    call ready(self,'predict')
    if(component_predictor_supported(self%estimator))then
      y=real(self%predict_class(x),dp);return
    end if
    call require(self%bridge_kind()==2,'use predict_class for a frozen classifier')
    select type(model=>self%estimator)
    type is(transformed_target_regressor);y=model%predict(x)
    class is(dense_transformer);y=model%bridge_predict(x)
    type is(mlp_regressor);y=model%predict(x)
    class default;y=recursive_regression(model,x=x)
    end select
  end function
  recursive function frozen_labels(self,x) result(y)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: y(:)
    type(composition_matrix)::input
    call ready(self,'predict');call require(self%bridge_kind()==1.or.component_predictor_supported(self%estimator),'use predict for a frozen regressor')
    if(outlier_leaf(self%estimator))then
      input%dense=x;y=int(outlier_response(self%estimator,input,'predict'));return
    end if
    if(kmeans_supported(self%estimator))then
      block
        type(composition_matrix)::input
        input%dense=x;y=labels_kmeans_storage(self%estimator,input)
      end block
      return
    end if
    select type(model=>self%estimator)
    type is(affinity_propagation);y=model%predict(x)
    type is(mean_shift);y=model%predict(x)
    type is(gaussian_mixture);y=model%predict(x)
    type is(bayesian_gaussian_mixture);y=model%predict(x)
    class is(dense_transformer);y=model%bridge_labels(x)
    type is(mlp_classifier);y=model%predict(x)
    class default;y=recursive_labels(model,x=x)
    end select
  end function
  recursive function frozen_matrix(self,x) result(y)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:),v(:)
    call ready(self,'predict')
    if(component_predictor_supported(self%estimator))then
      v=self%predict(x);y=reshape(v,[size(v),1]);return
    end if
    if(self%bridge_kind()==1)then
      y=real(self%predict_indicator(x),dp);return
    endif
    call require(self%bridge_kind()==2,'frozen matrix prediction requires a regressor')
    if(matrix_regressor_supported(self%estimator))then
      y=predict_matrix_regressor(self%estimator,x);return
    end if
    select type(model=>self%estimator)
    type is(transformed_target_regressor);y=model%predict_matrix(x)
    class is(dense_transformer);y=model%bridge_matrix(x)
    type is(mlp_regressor);y=model%predict_multioutput(x)
    type is(kneighbors_regressor);y=model%predict_matrix(x)
    class default;v=recursive_regression(model,x=x);y=reshape(v,[size(v),1])
    end select
  end function
  recursive function frozen_indicator(self,x)result(y)
    class(frozen_estimator),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::y(:,:)
    type(matrix_prediction)::response
    call require(self%bridge_kind()==1,'frozen class matrix requires a classifier')
    response=self%response_matrix(x,'predict');y=int(response%values)
  end function
  recursive function frozen_indicator_csr(self,x)result(y)
    class(frozen_estimator),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::y(:,:)
    type(matrix_prediction)::response
    call require(self%bridge_kind()==1,'frozen class matrix requires a classifier')
    response=self%response_matrix(x,'predict');y=int(response%values)
  end function
  recursive function frozen_proba(self,x) result(y)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:)
    call ready(self,'predict_proba')
    select type(model=>self%estimator)
    type is(gaussian_mixture);y=model%predict_proba(x)
    type is(bayesian_gaussian_mixture);y=model%predict_proba(x)
    class is(dense_transformer);y=model%bridge_proba(x)
    type is(mlp_classifier);y=model%predict_proba(x)
    class default;y=recursive_probabilities(model,x=x)
    end select
  end function
  recursive function frozen_log_proba(self,x) result(y)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:)
    integer :: i,j
    call ready(self,'predict_log_proba')
    select type(model=>self%estimator)
    class is(random_forest_classifier);y=model%predict_log_proba(x);return
    type is(bagging_classifier);y=model%predict_log_proba(x);return
    class is(quadratic_discriminant_analysis);y=model%predict_log_proba(x);return
    class is(dense_transformer);y=model%bridge_log_proba(x);return
    type is(gaussian_nb);y=model%predict_log_proba(x);return
    class is(multinomial_nb);y=model%predict_log_proba(x);return
    class is(logistic_regression);y=model%predict_log_proba(x);return
    type is(sgd_classifier);y=model%predict_log_proba(x);return
    type is(mlp_classifier);y=model%predict_log_proba(x);return
    end select
    y=self%predict_proba(x)
    do j=1,size(y,2)
      do i=1,size(y,1)
        if(y(i,j)==0) then
          y(i,j)=ieee_value(0._dp,ieee_negative_inf)
        else
          y(i,j)=log(y(i,j))
        end if
      end do
    end do
  end function
  recursive function frozen_decision(self,x) result(y)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:)
    type(composition_matrix)::input
    call ready(self,'decision_function')
    if(outlier_leaf(self%estimator))then
      input%dense=x;y=self%bridge_component_decision(input);return
    end if
    select type(model=>self%estimator)
    class is(dense_transformer);y=model%bridge_decision(x)
    class default;y=recursive_decisions(model,x=x)
    end select
  end function
  recursive function frozen_classes(self) result(values)
    class(frozen_estimator), intent(in) :: self
    integer, allocatable :: values(:)
    call require(self%is_fitted(),'FrozenEstimator wrapped estimator is not fitted')
    call require(self%bridge_kind()==1,'frozen estimator is not a classifier')
    select type(model=>self%estimator)
    class is(random_forest_classifier)
      call require(model%n_outputs_==1,'use frozen class metadata for multioutput forests');values=model%classes_
    type is(bagging_classifier);values=model%classes_
    class is(dense_transformer);values=model%bridge_classes()
    type is(mlp_classifier);values=model%classes_
    class default;values=base_classes(model)
    end select
  end function
  recursive real(dp)function frozen_score_real(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_readonly(input,reshape(y,[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function frozen_score_integer(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_readonly(input,reshape(real(y,dp),[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function frozen_score_matrix(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_readonly(input,y,sample_weight,.false.)
  end function
  recursive real(dp)function frozen_score_indicator(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_readonly(input,real(y,dp),sample_weight,.false.)
  end function
  recursive function frozen_inverse(self,x) result(z)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call ready(self,'inverse_transform')
    select type(model=>self%estimator)
    class is(dense_transformer);z=model%inverse_data(x)
    type is(function_transformer);z=model%inverse_transform(x)
    type is(simple_imputer);z=model%inverse_transform(x)
    type is(standard_scaler);z=model%inverse_transform(x)
    type is(minmax_scaler);z=model%inverse_transform(x)
    type is(maxabs_scaler);z=model%inverse_transform(x)
    type is(robust_scaler);z=model%inverse_transform(x)
    type is(power_transformer);z=model%inverse_transform(x)
    type is(quantile_transformer);z=model%inverse_transform(x)
    type is(kbins_discretizer);z=model%inverse_transform(x)
    type is(ordinal_encoder);z=model%inverse_transform(x)
    type is(pca);z=model%inverse_transform(x)
    type is(truncated_svd);z=model%inverse_transform(x)
    type is(variance_threshold);z=model%inverse_transform(x)
    end select
  end function
  recursive subroutine frozen_fit_storage(self,x,feature_names)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    call require(self%is_fitted(),'FrozenEstimator wrapped estimator is not fitted')
  end subroutine
  recursive function frozen_fit_map_storage(self,x,feature_names)result(z)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    call self%fit_storage(x,feature_names);z=self%map_storage_mutable(x)
  end function
  recursive function frozen_map_storage_mutable(self,x)result(z)
    class(frozen_estimator),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    call ready(self,'transform')
    ! A frozen fit is a no-op; evaluation still advances the live target.
    z=mutable_transform_model(self%estimator,x)
  end function
  recursive function frozen_transform_mutable(self,x)result(z)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::mapped
    mapped=self%transform_mixed_mutable(x);z=mapped%to_dense()
  end function
  recursive function frozen_mixed_dense_mutable(self,x)result(z)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input,z
    input%dense=x;z=self%map_storage_mutable(input)
  end function
  recursive function frozen_mixed_csr_mutable(self,x)result(z)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input,z
    input%sparse=x;z=self%map_storage_mutable(input)
  end function
  recursive function frozen_map_storage(self,x)result(z)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    call ready(self,'transform')
    if(allocated(x%dense))then
      z=mixed_transform_model(self%estimator,x%dense)
    else
      z=sparse_transform_model(self%estimator,x%sparse)
    end if
  end function
  recursive real(dp)function frozen_weighted_score_storage(self,x,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    call ready(self,'score_unsupervised');value=model_unsupervised_score(self%estimator,x,sample_weight)
  end function
  recursive real(dp)function frozen_weighted_score_dense(self,x,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    real(dp),intent(in)::x(:,:),sample_weight(:)
    type(composition_matrix)::input
    input%dense=x;value=self%bridge_weighted_score_storage(input,sample_weight)
  end function
  recursive real(dp)function frozen_weighted_score_csr(self,x,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=self%bridge_weighted_score_storage(input,sample_weight)
  end function
  recursive real(dp)function frozen_score_storage(self,x)result(value)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    call ready(self,'score_unsupervised');value=model_unsupervised_score(self%estimator,x)
  end function
  recursive function frozen_samples_storage(self,x)result(values)
    class(frozen_estimator),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    call ready(self,'score_samples');values=model_score_samples(self%estimator,x)
  end function
  recursive real(dp)function score_csr(self,x)result(value)
    class(frozen_estimator),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input
    input%sparse=x;value=self%bridge_score_storage(input)
  end function
  recursive function frozen_samples_csr(self,x)result(values)
    class(frozen_estimator),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input
    real(dp),allocatable::values(:)
    input%sparse=x;values=self%bridge_samples_storage(input)
  end function
  recursive real(dp)function score_csr_real(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_readonly(input,reshape(y,[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function score_csr_integer(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_readonly(input,reshape(real(y,dp),[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function score_csr_matrix(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_readonly(input,y,sample_weight,.false.)
  end function
  recursive real(dp)function score_csr_integer_matrix(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_readonly(input,real(y,dp),sample_weight,.false.)
  end function
  recursive real(dp) function frozen_score_unsupervised(self,x) result(value)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    type(composition_matrix)::input
    call ready(self,'score_unsupervised');input%dense=x
    value=model_unsupervised_score(self%estimator,input)
  end function
  recursive function frozen_score_samples(self,x) result(values)
    class(frozen_estimator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: values(:)
    type(composition_matrix)::input
    call ready(self,'score_samples');input%dense=x
    values=model_score_samples(self%estimator,input)
  end function
  recursive function frozen_predict_dense_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call ready(self,'predict')
    call require(self%bridge_kind()==2.or.component_predictor_supported(self),'use predict_class_mutable for a classifier')
    response=self%bridge_response_mutable(input,'predict')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    call require(size(response%values,2)==1,'frozen vector prediction requires one output; use matrix methods')
    values=response%values(:,1)
  end function
  recursive function frozen_predict_csr_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call ready(self,'predict')
    call require(self%bridge_kind()==2.or.component_predictor_supported(self),'use predict_class_mutable for a classifier')
    response=self%bridge_response_mutable(input,'predict')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    call require(size(response%values,2)==1,'frozen vector prediction requires one output; use matrix methods')
    values=response%values(:,1)
  end function
  recursive function frozen_predict_matrix_dense_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call ready(self,'predict')
    call require(self%bridge_kind()==2.or.component_predictor_supported(self),'use predict_class_matrix_mutable for a classifier')
    response=self%bridge_response_mutable(input,'predict')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=response%values
  end function
  recursive function frozen_predict_matrix_csr_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call ready(self,'predict')
    call require(self%bridge_kind()==2.or.component_predictor_supported(self),'use predict_class_matrix_mutable for a classifier')
    response=self%bridge_response_mutable(input,'predict')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=response%values
  end function
  recursive function frozen_predict_class_dense_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call ready(self,'predict')
    call require(self%bridge_kind()==1.or.component_predictor_supported(self),'use predict_mutable for a regressor')
    response=self%bridge_response_mutable(input,'predict')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    call require(size(response%values,2)==1,'frozen vector prediction requires one output; use matrix methods')
    values=int(response%values(:,1))
  end function
  recursive function frozen_predict_class_csr_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call ready(self,'predict')
    call require(self%bridge_kind()==1.or.component_predictor_supported(self),'use predict_mutable for a regressor')
    response=self%bridge_response_mutable(input,'predict')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    call require(size(response%values,2)==1,'frozen vector prediction requires one output; use matrix methods')
    values=int(response%values(:,1))
  end function
  recursive function frozen_predict_class_matrix_dense_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call ready(self,'predict')
    call require(self%bridge_kind()==1.or.component_predictor_supported(self),'use predict_mutable for a regressor')
    response=self%bridge_response_mutable(input,'predict')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=int(response%values)
  end function
  recursive function frozen_predict_class_matrix_csr_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call ready(self,'predict')
    call require(self%bridge_kind()==1.or.component_predictor_supported(self),'use predict_mutable for a regressor')
    response=self%bridge_response_mutable(input,'predict')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=int(response%values)
  end function
  recursive function frozen_predict_proba_dense_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    response=self%bridge_response_mutable(input,'predict_proba')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=response%values
  end function
  recursive function frozen_predict_proba_csr_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    response=self%bridge_response_mutable(input,'predict_proba')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=response%values
  end function
  recursive function frozen_predict_log_proba_dense_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    response=self%bridge_response_mutable(input,'predict_log_proba')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=response%values
  end function
  recursive function frozen_predict_log_proba_csr_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    response=self%bridge_response_mutable(input,'predict_log_proba')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=response%values
  end function
  recursive function frozen_decision_function_dense_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    response=self%bridge_response_mutable(input,'decision_function')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=response%values
  end function
  recursive function frozen_decision_function_csr_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    response=self%bridge_response_mutable(input,'decision_function')
    call require(allocated(response%values),'frozen response is a list; use multioutput probability methods')
    values=response%values
  end function
  recursive function frozen_predict_proba_multioutput_dense_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    response=self%bridge_response_mutable(input,'predict_proba')
    call require(allocated(response%outputs),'frozen probability response is an array; use ordinary probability methods')
    values=response%outputs
  end function
  recursive function frozen_predict_proba_multioutput_csr_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    response=self%bridge_response_mutable(input,'predict_proba')
    call require(allocated(response%outputs),'frozen probability response is an array; use ordinary probability methods')
    values=response%outputs
  end function
  recursive function frozen_predict_log_proba_multioutput_dense_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    response=self%bridge_response_mutable(input,'predict_log_proba')
    call require(allocated(response%outputs),'frozen probability response is an array; use ordinary probability methods')
    values=response%outputs
  end function
  recursive function frozen_predict_log_proba_multioutput_csr_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    response=self%bridge_response_mutable(input,'predict_log_proba')
    call require(allocated(response%outputs),'frozen probability response is an array; use ordinary probability methods')
    values=response%outputs
  end function
  recursive function frozen_response_dense_mutable(self,x,method)result(response)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::method
    type(matrix_prediction)::response
    type(composition_matrix)::input
    input%dense=x;response=self%bridge_response_mutable(input,method)
  end function
  recursive function frozen_response_csr_mutable(self,x,method)result(response)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    type(composition_matrix)::input
    input%sparse=x;response=self%bridge_response_mutable(input,method)
  end function
  recursive real(dp)function frozen_score_dense_real_mutable(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_mutable(input,reshape(y,[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function frozen_score_dense_integer_mutable(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_mutable(input,reshape(real(y,dp),[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function frozen_score_dense_matrix_mutable(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_mutable(input,y,sample_weight,.false.)
  end function
  recursive real(dp)function frozen_score_dense_integer_matrix_mutable(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_mutable(input,real(y,dp),sample_weight,.false.)
  end function
  recursive real(dp)function frozen_score_dense_none_mutable(self,x)result(value)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_mutable(input)
  end function
  recursive real(dp)function frozen_score_csr_real_mutable(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_mutable(input,reshape(y,[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function frozen_score_csr_integer_mutable(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_mutable(input,reshape(real(y,dp),[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function frozen_score_csr_matrix_mutable(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_mutable(input,y,sample_weight,.false.)
  end function
  recursive real(dp)function frozen_score_csr_integer_matrix_mutable(self,x,y,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_mutable(input,real(y,dp),sample_weight,.false.)
  end function
  recursive real(dp)function frozen_score_csr_none_mutable(self,x)result(value)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_mutable(input)
  end function
  recursive function frozen_samples_dense_public_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%dense=x;values=self%bridge_samples_mutable(input)
  end function
  recursive function frozen_samples_csr_public_mutable(self,x)result(values)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%sparse=x;values=self%bridge_samples_mutable(input)
  end function
  recursive real(dp)function frozen_weighted_dense_mutable(self,x,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_mutable(input,sample_weight=sample_weight)
  end function
  recursive real(dp)function frozen_weighted_csr_mutable(self,x,sample_weight)result(value)
    class(frozen_estimator),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_mutable(input,sample_weight=sample_weight)
  end function
end module
