! Sequential Pipeline contracts: sklearn 1.6.1 pipeline.py (BSD-3-Clause).
! Native typed adapters are original MIT; see THIRD_PARTY_NOTICES.md.
module sklearn_pipeline
  use sklearn_covariance_bridge
  use sklearn_outlier_bridge,only:outlier_leaf,outlier_method_supported,outlier_response_mutable,outlier_supported,outlier_score_supported,fit_outlier_storage,outlier_response
  use sklearn_embedding_composition,only:embedding_supported,embedding_fit_map
  use sklearn_linear_model,only:regressor_prediction_rank
  use sklearn_tree,only:decision_tree_regressor
  use sklearn_imputer_estimators,only:regressor_predict_distribution
  use sklearn_recursive_bases,only:recursive_importances,recursive_importance_callback
  use sklearn_model_selection_features,only:selector_importance_scores
  use sklearn_cluster,only:feature_agglomeration,birch,mean_shift,affinity_propagation
  use sklearn_density,only:kernel_density
  use sklearn_tsne,only:tsne
  ! Internal inverse adapters are shared with model-selection delegation.
  use sklearn_manifold_composition,only:manifold_fit_supported,fit_manifold_storage
  use sklearn_kmeans_composition
  use sklearn_transductive_composition,only:transductive_supported,fit_transductive_storage
  use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
  use sklearn_mixture_protocol,only:mixture_supported,component_predictor_supported
  use sklearn_pairwise_protocol,only:component_pairwise
  use sklearn_common, only: dp,require,check_xy
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csr_from_csc
  use sklearn_feature_storage,only:composition_matrix,move_composition
  use sklearn_sparse_base_dispatch,only:sparse_train_classifier,sparse_train_regressor,sparse_labels,sparse_regression,sparse_probabilities,sparse_decisions
  use sklearn_matrix_regression,only:matrix_regressor_supported,matrix_regressor_requires_matrix, &
    fit_matrix_regressor,predict_matrix_regressor,score_matrix_regressor
  use sklearn_matrix_classification,only:matrix_classifier_supported,matrix_classifier_method, &
    fit_matrix_classifier,classifier_metadata,classifier_matrix_response,classifier_integer_labels
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_multioutput,only:label_set,multioutput_probability
  use sklearn_metrics,only:accuracy_score
  use sklearn_naive_bayes, only: gaussian_nb,multinomial_nb
  use sklearn_sgd, only: sgd_classifier
  use sklearn_neighbors, only: kneighbors_classifier
  use sklearn_frozen, only: frozen_estimator,frozen_model_features
  use sklearn_feature_extraction, only: feature_string
  use sklearn_transformer_protocol, only: dense_transformer
  use sklearn_feature_composition, only: feature_union,transformer_branch,column_transformer, &
    composition_supported=>supported,composition_fit=>fit_model,composition_fit_transform=>fit_transform_model, &
    composition_transform=>transform_model,composition_names=>model_names,input_names,integer_text,real_text, &
    mixed_fit_model,mixed_transform_model,sparse_fit_model,sparse_transform_model,sparse_fit_map, &
    clone_model,mutable_transform_model,unsupervised_score_supported,score_samples_supported,model_unsupervised_score,model_score_samples
  use sklearn_function_transformer, only: function_transformer
  use sklearn_preprocessing, only: standard_scaler,minmax_scaler,maxabs_scaler,robust_scaler,power_transformer, &
    quantile_transformer,kbins_discretizer,ordinal_encoder,simple_imputer
  use sklearn_decomposition, only: pca,truncated_svd,fast_ica,kernel_pca, &
    incremental_pca,nmf,mini_batch_nmf,sparse_pca,mini_batch_sparse_pca
  use sklearn_feature_selection, only: select_k_best,variance_threshold,generic_univariate_select,select_from_model
  use sklearn_sequential_selection,only:sequential_feature_selector,reset_sequential_fit
  use sklearn_recursive_selection,only:rfe,reset_recursive_fit
  use sklearn_recursive_composition
  use sklearn_target_encoding, only: target_encoder
  use sklearn_base_dispatch, only: base_supported,train_classifier,train_regressor,regression,labels,probabilities, &
    decisions,base_classes,base_proba,base_decision
  use sklearn_compose, only: transformed_target_regressor,reset_target_clone
  use sklearn_linear_model, only: linear_regression,ridge,elastic_net,tweedie_regressor
  use sklearn_composite_scores, only: regression_score,score_weights
  use sklearn_ieee_math, only: ieee_mean
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public::inverse_model,inverse_supported
  public :: pipeline,pipeline_step,feature_union,transformer_branch
  type :: pipeline_step
    character(:), allocatable :: name
    character(16) :: action='model'
    class(*), allocatable :: model
    integer :: input_width_=0,output_width_=-1
    logical :: integer_target_=.false.
    type(feature_string), allocatable :: input_names_(:)
  end type
  type, extends(dense_transformer) :: pipeline
    type(pipeline_step), allocatable :: steps(:)
    integer :: n_features_in_=0,n_features_out_=-1,estimator_kind_=0,target_rank_=0
    integer, allocatable :: classes_(:)
    type(label_set),allocatable::classes_multi_(:)
    type(feature_string), allocatable :: feature_names_in_(:)
    logical, private :: fitted_=.false.
  contains
    procedure::bridge_prediction_rank=>pipeline_prediction_rank
    procedure::bridge_predict_distribution=>pipeline_predict_distribution
    procedure::map_storage_mutable=>pipeline_map_storage_mutable
    procedure::bridge_response_readonly=>pipeline_bridge_response_readonly
    procedure::bridge_score_readonly=>pipeline_bridge_score_readonly
    procedure::bridge_response_mutable=>pipeline_bridge_response_mutable
    procedure::bridge_score_mutable=>pipeline_bridge_score_mutable
    procedure::bridge_samples_mutable=>score_samples_storage_mutable
    procedure::bridge_importances=>pipeline_importances
    procedure::bridge_metadata=>pipeline_metadata
    procedure::bridge_target_rank=>pipeline_target_rank
    procedure::transform_mutable=>pipeline_transform_mutable
    procedure,private::mixed_map_dense_mutable,mixed_map_csr_mutable
    generic::transform_mixed_mutable=>mixed_map_dense_mutable,mixed_map_csr_mutable
    procedure,private::pipeline_predict_mutable,pipeline_predict_csr_mutable
    generic::predict_mutable=>pipeline_predict_mutable,pipeline_predict_csr_mutable
    procedure,private::pipeline_predict_matrix_mutable,pipeline_predict_matrix_csr_mutable
    generic::predict_matrix_mutable=>pipeline_predict_matrix_mutable,pipeline_predict_matrix_csr_mutable
    procedure,private::pipeline_labels_mutable,pipeline_labels_csr_mutable
    generic::predict_class_mutable=>pipeline_labels_mutable,pipeline_labels_csr_mutable
    procedure,private::pipeline_class_matrix_mutable,pipeline_class_matrix_csr_mutable
    generic::predict_class_matrix_mutable=>pipeline_class_matrix_mutable,pipeline_class_matrix_csr_mutable
    procedure,private::pipeline_response_matrix_mutable,pipeline_response_matrix_csr_mutable
    generic::response_matrix_mutable=>pipeline_response_matrix_mutable,pipeline_response_matrix_csr_mutable
    procedure,private::pipeline_proba_mutable,pipeline_proba_csr_mutable
    generic::predict_proba_mutable=>pipeline_proba_mutable,pipeline_proba_csr_mutable
    procedure,private::pipeline_log_proba_mutable,pipeline_log_proba_csr_mutable
    generic::predict_log_proba_mutable=>pipeline_log_proba_mutable,pipeline_log_proba_csr_mutable
    procedure,private::pipeline_decisions_mutable,pipeline_decisions_csr_mutable
    generic::decision_function_mutable=>pipeline_decisions_mutable,pipeline_decisions_csr_mutable
    procedure,private::pipeline_proba_multi_mutable,pipeline_proba_multi_csr_mutable
    generic::predict_proba_multioutput_mutable=>pipeline_proba_multi_mutable,pipeline_proba_multi_csr_mutable
    procedure,private::pipeline_log_proba_multi_mutable,pipeline_log_proba_multi_csr_mutable
    generic::predict_log_proba_multioutput_mutable=>pipeline_log_proba_multi_mutable,pipeline_log_proba_multi_csr_mutable
    procedure,private::pipeline_score_samples_mutable,pipeline_score_samples_csr_mutable
    generic::score_samples_mutable=>pipeline_score_samples_mutable,pipeline_score_samples_csr_mutable
    procedure,private::score_real_mutable,score_integer_mutable,score_matrix_mutable,score_integer_matrix_mutable,score_csr_real_mutable,score_csr_integer_mutable,score_csr_matrix_mutable,score_csr_integer_matrix_mutable,score_without_target_mutable,score_csr_without_target_mutable
    generic::score_mutable=>score_real_mutable,score_integer_mutable,score_matrix_mutable,score_integer_matrix_mutable,score_csr_real_mutable,score_csr_integer_mutable,score_csr_matrix_mutable,score_csr_integer_matrix_mutable,score_without_target_mutable,score_csr_without_target_mutable
    procedure :: bridge_reset=>pipeline_reset_clone
    procedure :: bridge_fit_unsupervised=>pipeline_bridge_fit_unsupervised
    procedure :: bridge_fit_regression=>pipeline_bridge_fit
    procedure :: bridge_fit_classification_matrix=>pipeline_bridge_fit_classification_matrix
    procedure :: bridge_fit_classification=>pipeline_bridge_fit_classification
    procedure :: bridge_pairwise=>pipeline_pairwise
    procedure :: bridge_regression=>pipeline_bridge_regression
    procedure :: is_fitted=>pipeline_is_fitted
    procedure :: can_transform=>pipeline_can_transform
    procedure :: bridge_kind=>pipeline_kind
    procedure :: bridge_features=>pipeline_features
    procedure :: bridge_supports=>pipeline_supports
    procedure :: bridge_classes=>pipeline_classes
    procedure :: bridge_predict=>pipeline_predict
    procedure :: bridge_component_labels=>pipeline_component_labels
    procedure :: bridge_component_proba=>pipeline_component_proba
    procedure :: bridge_component_decision=>pipeline_component_decision
    procedure :: bridge_labels=>pipeline_labels
    procedure :: bridge_matrix=>pipeline_predict_matrix
    procedure :: bridge_proba=>pipeline_proba
    procedure :: bridge_log_proba=>pipeline_log_proba
    procedure :: bridge_decision=>pipeline_decisions
    procedure :: bridge_weighted_score_storage=>pipeline_weighted_score_storage
    procedure :: bridge_score_storage=>score_unsupervised_storage
    procedure :: bridge_samples_storage=>score_samples_storage
    procedure :: bridge_score_unsupervised=>score_without_target
    procedure :: bridge_score_samples=>pipeline_score_samples
    procedure,private::score_without_target,score_csr_without_target,pipeline_score_samples,pipeline_score_samples_csr
    procedure,private::pipeline_weighted_score_dense,pipeline_weighted_score_csr
    generic::score_weighted=>pipeline_weighted_score_dense,pipeline_weighted_score_csr
    generic::score_samples=>pipeline_score_samples,pipeline_score_samples_csr
    procedure :: bridge_score_real=>score_real
    procedure :: bridge_score_integer=>score_integer
    procedure :: bridge_score_matrix=>score_matrix
    procedure::fit_storage=>pipeline_fit_storage
    procedure::fit_map_storage=>pipeline_fit_map_storage
    procedure::map_storage=>pipeline_map_storage
    procedure::inverse_storage=>pipeline_inverse_storage
    procedure :: fit_data=>pipeline_fit_data_bridge
    procedure,private::fit_unsupervised
    procedure, private :: fit_regression,fit_classification,fit_matrix,fit_integer_matrix
    generic :: fit=>fit_unsupervised,fit_regression,fit_classification,fit_matrix,fit_integer_matrix, &
      fit_csr_unsupervised,fit_csr_regression,fit_csr_classification,fit_csr_matrix,fit_csr_integer_matrix
    procedure,private::fit_csr_unsupervised,fit_csr_regression,fit_csr_classification,fit_csr_matrix,fit_csr_integer_matrix
    procedure :: fit_map_data=>pipeline_fit_map_data_bridge
    procedure,private::fit_transform_unsupervised
    procedure, private :: fit_transform_regression,fit_transform_classification
    procedure,private::mixture_fit_predict_dense_real
    procedure,private::mixture_fit_predict_dense_integer
    procedure,private::mixture_fit_predict_dense_matrix
    procedure,private::mixture_fit_predict_dense_integer_matrix
    procedure,private::mixture_fit_predict_csr_real
    procedure,private::mixture_fit_predict_csr_integer
    procedure,private::mixture_fit_predict_csr_matrix
    procedure,private::mixture_fit_predict_csr_integer_matrix
    generic::fit_predict=>mixture_fit_predict_dense_real, &
      mixture_fit_predict_dense_integer, &
      mixture_fit_predict_dense_matrix, &
      mixture_fit_predict_dense_integer_matrix, &
      mixture_fit_predict_csr_real, &
      mixture_fit_predict_csr_integer, &
      mixture_fit_predict_csr_matrix, &
      mixture_fit_predict_csr_integer_matrix
    generic :: fit_transform=>fit_transform_unsupervised,fit_transform_regression,fit_transform_classification
    procedure,private::mixed_fit_dd,mixed_fit_dr,mixed_fit_di,mixed_fit_dm,mixed_fit_dim
    procedure,private::mixed_fit_sd,mixed_fit_sr,mixed_fit_si,mixed_fit_sm,mixed_fit_sim
    generic::fit_transform_mixed=>mixed_fit_dd,mixed_fit_dr,mixed_fit_di,mixed_fit_dm,mixed_fit_dim, &
      mixed_fit_sd,mixed_fit_sr,mixed_fit_si,mixed_fit_sm,mixed_fit_sim
    procedure,private::mixed_map_dense,mixed_map_csr,mixed_inverse_dense,mixed_inverse_csr
    generic::transform_mixed=>mixed_map_dense,mixed_map_csr
    generic::inverse_transform_mixed=>mixed_inverse_dense,mixed_inverse_csr
    procedure :: map_data=>pipeline_transform
    procedure :: transform=>pipeline_transform
    procedure :: inverse_data=>pipeline_inverse
    procedure :: inverse_transform=>pipeline_inverse
    procedure :: can_inverse=>pipeline_can_inverse
    procedure :: feature_names=>pipeline_names
    procedure :: get_feature_names_out=>pipeline_names
    procedure,private::predict_dense=>pipeline_predict,predict_csr=>pipeline_predict_csr
    generic::predict=>predict_dense,predict_csr
    procedure,private::predict_matrix_dense=>pipeline_predict_matrix,predict_matrix_csr=>pipeline_predict_matrix_csr
    generic::predict_matrix=>predict_matrix_dense,predict_matrix_csr
    procedure,private::predict_class_matrix_dense=>pipeline_class_matrix,predict_class_matrix_csr=>pipeline_class_matrix_csr
    generic::predict_class_matrix=>predict_class_matrix_dense,predict_class_matrix_csr
    procedure,private::response_matrix_dense=>pipeline_response_matrix,response_matrix_csr=>pipeline_response_matrix_csr
    generic::response_matrix=>response_matrix_dense,response_matrix_csr
    procedure :: transform_prefix=>pipeline_prefix
    procedure,private::prefix_mixed_dense,prefix_mixed_csr
    generic::transform_prefix_mixed=>prefix_mixed_dense,prefix_mixed_csr
    procedure,private::predict_proba_multioutput_dense=>pipeline_proba_multi,predict_proba_multioutput_csr=>pipeline_proba_multi_csr
    generic::predict_proba_multioutput=>predict_proba_multioutput_dense,predict_proba_multioutput_csr
    procedure,private::predict_log_proba_multioutput_dense=>pipeline_log_proba_multi,predict_log_proba_multioutput_csr=>pipeline_log_proba_multi_csr
    generic::predict_log_proba_multioutput=>predict_log_proba_multioutput_dense,predict_log_proba_multioutput_csr
    procedure,private::predict_class_dense=>pipeline_labels,predict_class_csr=>pipeline_labels_csr
    generic::predict_class=>predict_class_dense,predict_class_csr
    procedure,private::predict_proba_dense=>pipeline_proba,predict_proba_csr=>pipeline_proba_csr
    generic::predict_proba=>predict_proba_dense,predict_proba_csr
    procedure,private::predict_log_proba_dense=>pipeline_log_proba,predict_log_proba_csr=>pipeline_log_proba_csr
    generic::predict_log_proba=>predict_log_proba_dense,predict_log_proba_csr
    procedure,private::decision_function_dense=>pipeline_decisions,decision_function_csr=>pipeline_decisions_csr
    generic::decision_function=>decision_function_dense,decision_function_csr
    procedure, private :: score_real,score_integer,score_matrix,score_integer_matrix
    generic :: score=>score_without_target,score_csr_without_target,score_real,score_integer,score_matrix,score_integer_matrix, &
      score_csr_real,score_csr_integer,score_csr_matrix,score_csr_integer_matrix
    procedure,private::score_csr_real,score_csr_integer,score_csr_matrix,score_csr_integer_matrix
    procedure :: named_step_index
    procedure :: slice=>pipeline_slice
  end type
contains
  recursive function pipeline_importances(self,path,norm_order,square)result(scores)
    class(pipeline),intent(in)::self
    character(*),intent(in)::path
    real(dp),intent(in)::norm_order
    logical,optional,intent(in)::square
    procedure(recursive_importance_callback),pointer::callback
    real(dp),allocatable::scores(:)
    type(select_from_model)::delegate
    character(:),allocatable::tail,name
    integer::dot,i
    call require(self%is_fitted(),'Pipeline importance estimator is not fitted')
    call require(index(path,'named_steps.')==1,'Pipeline importance getter requires named_steps.<name>.<attribute>')
    tail=path(13:);dot=index(tail,'.')
    if(dot>0)call require(tail(dot+1:)/='auto'.and.tail(dot+1:)/='callback','Pipeline path requires a learned attribute')
    call require(dot>1.and.dot<len(tail),'Pipeline malformed named_steps importance path')
    name=tail(:dot-1)
    do i=1,size(self%steps)
      if(.not.allocated(self%steps(i)%name))cycle
      if(self%steps(i)%name/=name)cycle
      call require(self%steps(i)%action=='model'.and.allocated(self%steps(i)%model),'Pipeline importance step has no estimator')
      delegate%importance_getter=tail(dot+1:);delegate%norm_order=norm_order
      if(present(square))then
        if(square)then
          nullify(callback)
          scores=recursive_importances(self%steps(i)%model,tail(dot+1:),callback);return
        endif
      endif
      scores=selector_importance_scores(delegate,self%steps(i)%model);return
    enddo
    call require(.false.,'Pipeline importance step name is unknown')
  end function
  recursive subroutine pipeline_reset_clone(self)
    class(pipeline),intent(inout)::self
    integer::i
    class(*),allocatable::cloned
    self%n_features_in_=0;self%n_features_out_=-1;self%estimator_kind_=0;self%target_rank_=0;self%fitted_=.false.
    if(allocated(self%classes_))deallocate(self%classes_)
    if(allocated(self%classes_multi_))deallocate(self%classes_multi_)
    if(allocated(self%feature_names_in_))deallocate(self%feature_names_in_)
    if(.not.allocated(self%steps))return
    do i=1,size(self%steps)
      self%steps(i)%input_width_=0;self%steps(i)%output_width_=-1;self%steps(i)%integer_target_=.false.
      if(allocated(self%steps(i)%input_names_))deallocate(self%steps(i)%input_names_)
      if(allocated(self%steps(i)%model))then
        call clone_model(self%steps(i)%model,cloned)
        call move_alloc(cloned,self%steps(i)%model)
        call reset_target_clone(self%steps(i)%model)
        call reset_sequential_fit(self%steps(i)%model)
        call reset_recursive_fit(self%steps(i)%model)
      endif
    end do
  end subroutine
  recursive logical function pipeline_pairwise(self)result(value)
    class(pipeline),intent(in)::self
    value=.false.
    if(.not.allocated(self%steps))return
    if(size(self%steps)==0)return
    ! Source uses the first step, including a leading passthrough/None step.
    if(self%steps(1)%action/='model')return
    if(allocated(self%steps(1)%model))value=component_pairwise(self%steps(1)%model)
  end function
  recursive subroutine pipeline_bridge_fit_unsupervised(self,x,sample_weight)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,result
    input=x
    call fit_storage_core(self,input,transform_final=.false.,z=result,weights=sample_weight)
  end subroutine
  recursive subroutine pipeline_bridge_fit_classification_matrix(self,x,y,sample_weight)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,result
    call require(self%bridge_kind()==1,'Pipeline matrix classifier bridge requires a classification tail')
    input=x
    call fit_storage_core(self,input,transform_final=.false.,z=result,ym=real(y,dp),weights=sample_weight)
  end subroutine
  recursive subroutine pipeline_bridge_fit_classification(self,x,y,sample_weight)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,result
    call require(self%bridge_kind()==1,'Pipeline classifier bridge requires a classification tail')
    input=x
    call fit_storage_core(self,input,transform_final=.false.,z=result,yi=y,weights=sample_weight)
  end subroutine
  recursive subroutine pipeline_bridge_fit(self,x,y,vector_target,sample_weight)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::vector_target
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::result,input
    input=x
    call require(self%bridge_kind()==2,'Pipeline target regressor requires a regression tail')
    if(vector_target)then
      call require(size(y,2)==1,'Pipeline vector bridge requires one target')
      call fit_storage_core(self,input,transform_final=.false.,z=result,yr=y(:,1),weights=sample_weight)
    else
      call fit_storage_core(self,input,transform_final=.false.,z=result,ym=y,weights=sample_weight)
    end if
  end subroutine
  recursive function pipeline_bridge_regression(self,x)result(values)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    values=predict_matrix_storage_core(self,x)
  end function
  recursive subroutine pipeline_fit_storage(self,x,feature_names)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::input,result
    input=x;call fit_storage_core(self,input,feature_names,.false.,result)
  end subroutine
  recursive function pipeline_fit_map_storage(self,x,feature_names)result(z)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::input,z
    input=x;call fit_storage_core(self,input,feature_names,.true.,z)
  end function
  recursive function pipeline_map_storage(self,x)result(z)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    call require(transform_supported(self),'Pipeline final estimator has no transform')
    z=through_storage(self,x,.true.)
  end function
  recursive function pipeline_inverse_storage(self,x)result(z)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z,next
    integer::i
    call require(self%is_fitted(),'Pipeline is not fitted')
    call require(self%can_inverse(),'Pipeline step has no inverse_transform')
    z=x
    do i=size(self%steps),1,-1
      if(self%steps(i)%action=='passthrough')cycle
      next=inverse_step_storage(self%steps(i)%model,z);call move_composition(next,z)
    end do
  end function
  recursive function train_transform_storage(model,x,names,do_transform,yr,yi,ym,weights)result(z)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::names(:)
    logical,intent(in)::do_transform
    real(dp),optional,intent(in)::yr(:)
    integer,optional,intent(in)::yi(:)
    real(dp),optional,intent(in)::ym(:,:)
    real(dp),optional,intent(in)::weights(:)
    type(composition_matrix)::z,input
    select type(model)
    type is(pipeline)
      input=x;call fit_storage_core(model,input,names,do_transform,z,yr,yi,ym)
    class default
      if(allocated(x%dense))then
        select type(model)
        type is(select_from_model)
          z%dense=train_transform(model,x%dense,names,do_transform,yr,yi)
        class is(rfe)
          z=recursive_fit_input(model,x,names,do_transform,yr,yi,ym=ym)
        type is(sequential_feature_selector)
          if(present(ym).or.present(weights).or.(.not.present(yr).and..not.present(yi)))then
            if(present(ym))then
              call model%fit(x%dense,ym,sample_weight=weights)
            else if(present(yi))then
              call model%fit(x%dense,yi,sample_weight=weights)
            else if(present(yr))then
              call model%fit(x%dense,yr,sample_weight=weights)
            else
              call model%fit(x%dense,sample_weight=weights)
            endif
            if(do_transform)z%dense=model%transform(x%dense)
          else
            z%dense=train_transform(model,x%dense,names,do_transform,yr,yi)
          endif
        type is(select_k_best)
          z%dense=train_transform(model,x%dense,names,do_transform,yr,yi)
        class is(generic_univariate_select)
          z%dense=train_transform(model,x%dense,names,do_transform,yr,yi)
        type is(target_encoder)
          z%dense=train_transform(model,x%dense,names,do_transform,yr,yi)
        class default
          if(do_transform)then
            z=mixed_fit_model(model,x%dense,names)
          else
            call composition_fit(model,x%dense,names)
          end if
        end select
      else
        select type(model)
        type is(select_from_model)
          if(present(yi))then
            call model%fit(x%sparse,yi,feature_names=names)
          else if(present(yr))then
            call model%fit(x%sparse,yr,feature_names=names)
          else
            call model%fit(x%sparse,feature_names=names)
          end if
          if(do_transform)z%sparse=model%transform(x%sparse)
        class is(rfe)
          z=recursive_fit_input(model,x,names,do_transform,yr,yi,ym=ym)
        type is(sequential_feature_selector)
          if(present(ym))then
            call model%fit(x%sparse,ym,sample_weight=weights)
          else if(present(yi))then
            call model%fit(x%sparse,yi,sample_weight=weights)
          else if(present(yr))then
            call model%fit(x%sparse,yr,sample_weight=weights)
          else
            call model%fit(x%sparse,sample_weight=weights)
          end if
          if(do_transform)z%sparse=model%transform(x%sparse)
        type is(select_k_best)
          call require(present(yr).or.present(yi),'Pipeline supervised transformer requires a vector target')
          if(present(yi))then
            call model%fit(x%sparse,yi)
          else
            call model%fit(x%sparse,yr)
          end if
          if(do_transform)z%sparse=model%transform(x%sparse)
        class is(generic_univariate_select)
          call require(present(yr).or.present(yi),'Pipeline supervised transformer requires a vector target')
          if(present(yi))then
            call model%fit(x%sparse,yi)
          else
            call model%fit(x%sparse,yr)
          end if
          if(do_transform)z%sparse=model%transform(x%sparse)
        class default
          if(do_transform)then
            z=sparse_fit_map(model,x%sparse,names)
          else
            call sparse_fit_model(model,x%sparse,names)
          end if
        end select
      end if
    end select
    if(.not.allocated(z%dense).and..not.allocated(z%sparse))allocate(z%dense(0,0))
  end function
  recursive function map_step_storage(model,x)result(z)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    if(allocated(x%dense))then
      select type(model)
      type is(select_from_model)
        z%dense=model%transform(x%dense)
      class is(rfe)
        z=recursive_map_input(model,x)
      type is(sequential_feature_selector)
        z%dense=model%transform(x%dense)
      type is(select_k_best)
        z%dense=model%transform(x%dense)
      class is(generic_univariate_select)
        z%dense=model%transform(x%dense)
      type is(target_encoder)
        z%dense=model%transform(x%dense)
      class default
        z=mixed_transform_model(model,x%dense)
      end select
    else
      select type(model)
      type is(select_from_model)
        z%sparse=model%transform(x%sparse)
      class is(rfe)
        z=recursive_map_input(model,x)
      type is(sequential_feature_selector)
        z%sparse=model%transform(x%sparse)
      type is(select_k_best)
        z%sparse=model%transform(x%sparse)
      class is(generic_univariate_select)
        z%sparse=model%transform(x%sparse)
      class default
        z=sparse_transform_model(model,x%sparse)
      end select
    end if
  end function
  recursive function through_storage(self,x,include_final)result(z)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    logical,intent(in)::include_final
    type(composition_matrix)::z,next
    integer::i,last
    call require(self%is_fitted(),'Pipeline is not fitted')
    call require(allocated(self%steps),'Pipeline steps are unallocated')
    call require(size(self%steps)>0,'Pipeline requires at least one step')
    last=size(self%steps);if(.not.include_final)last=last-1
    z=x
    do i=1,last
      if(self%steps(i)%action=='passthrough')cycle
      next=map_step_storage(self%steps(i)%model,z);call move_composition(next,z)
    end do
  end function
  recursive subroutine fit_sparse_tail(self,model,x,names,yr,yi,ym,weights)
    class(pipeline),intent(inout)::self
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::names(:)
    real(dp),optional,intent(in)::yr(:),ym(:,:),weights(:)
    integer,optional,intent(in)::yi(:)
    type(composition_matrix)::input,discard
    integer,allocatable::labels(:)
    input%sparse=x
    select type(model)
    type is(kernel_density)
      call require(.false.,'KernelDensity fitting requires dense input');return
    class is(rfe)
      discard=recursive_fit_input(model,input,names,.false.,yr,yi,weights,ym)
      if(recursive_kind(model)==1)call record_classes(self,model)
      return
    type is(sequential_feature_selector)
      discard=train_transform_storage(model,input,names,.false.,yr,yi,ym,weights)
      return
    type is(pipeline)
      call fit_storage_core(model,input,names,.false.,discard,yr,yi,ym,weights)
      if(model%estimator_kind_==1)call record_classes(self,model)
      return
    type is(frozen_estimator)
      call model%fit()
      if(model%bridge_kind()==1)call record_classes(self,model)
      return
    type is(transformed_target_regressor)
      call require(present(ym).or.present(yi).or.present(yr),'Pipeline regressor requires a target')
      if(present(ym))then
        call model%fit(x,ym,weights)
      else if(present(yi))then
        call model%fit(x,real(yi,dp),weights)
      else
        call model%fit(x,yr,weights)
      end if
      return
    end select
    select case(estimator_kind(model))
    case(1)
      call require(present(ym).or.present(yi).or.present(yr),'Pipeline classifier requires a target')
      if(present(ym))then
        call fit_matrix_classifier(model,x,ym,weights)
      else
        if(present(yi))then
          labels=yi
        else
          labels=integer_labels(yr)
        end if
        if(matrix_classifier_supported(model))then
          call fit_matrix_classifier(model,x,reshape(real(labels,dp),[size(labels),1]),weights)
        else
          call sparse_train_classifier(model,x,labels,weights)
        end if
      end if
      call record_classes(self,model)
    case(2)
      call require(present(ym).or.present(yi).or.present(yr),'Pipeline regressor requires a target')
      if(present(ym))then
        call fit_matrix_regressor(model,x,ym,weights)
      else if(present(yi))then
        call sparse_train_regressor(model,x,real(yi,dp),weights)
      else
        call sparse_train_regressor(model,x,yr,weights)
      end if
    case default
      call require(.not.present(weights),'Pipeline final transformer has no native fit weights')
      discard=train_transform_storage(model,input,names,.false.,yr,yi)
    end select
  end subroutine
  recursive function inverse_step_storage(model,x)result(z)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    if(allocated(x%dense))then
      select type(model)
      type is(function_transformer)
        if(associated(model%inverse_func_dense_to_csr))then
          z%sparse=model%inverse_to_csr(x%dense)
        else
          z%dense=model%inverse_transform(x%dense)
        end if
      class is(dense_transformer)
        z=model%inverse_storage(x)
      class default
        z%dense=inverse_model(model,x%dense)
      end select
    else
      select type(model)
      type is(function_transformer)
        if(associated(model%inverse_func_csr_to_dense))then
          z%dense=model%inverse_to_dense(x%sparse)
        else
          z%sparse=model%inverse_transform(x%sparse)
        end if
      type is(standard_scaler);z%sparse=model%inverse_transform(x%sparse)
      type is(maxabs_scaler);z%sparse=model%inverse_transform(x%sparse)
      type is(robust_scaler);z%sparse=model%inverse_transform(x%sparse)
      type is(quantile_transformer);z%sparse=model%inverse_transform(x%sparse)
      type is(variance_threshold);z%sparse=csr_from_csc(model%inverse_transform(x%sparse));call z%set_source_format(2)
      type is(select_from_model);z%sparse=csr_from_csc(model%inverse_transform(x%sparse));call z%set_source_format(2)
      class is(rfe);z=recursive_inverse_input(model,x)
      type is(sequential_feature_selector);z%sparse=csr_from_csc(model%inverse_transform(x%sparse));call z%set_source_format(2)
      type is(select_k_best);z%sparse=csr_from_csc(model%inverse_transform(x%sparse));call z%set_source_format(2)
      class is(generic_univariate_select);z%sparse=csr_from_csc(model%inverse_transform(x%sparse));call z%set_source_format(2)
      type is(pca);z%dense=model%inverse_transform(x%sparse)
      class is(dense_transformer);z=model%inverse_storage(x)
      class default;call require(.false.,'Pipeline step has no native CSR inverse bridge')
      end select
    end if
  end function
  recursive subroutine fit_csr_unsupervised(self,x,feature_names,sample_weight)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,result
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.false.,result,weights=sample_weight)
  end subroutine
  recursive subroutine fit_csr_regression(self,x,y,sample_weight,feature_names)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::input,result
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.false.,result,yr=y,weights=sample_weight)
  end subroutine
  recursive subroutine fit_csr_classification(self,x,y,sample_weight,feature_names)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::input,result
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.false.,result,yi=y,weights=sample_weight)
  end subroutine
  recursive subroutine fit_csr_matrix(self,x,y,sample_weight,feature_names)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::input,result
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.false.,result,ym=y,weights=sample_weight)
  end subroutine
  recursive subroutine fit_csr_integer_matrix(self,x,y,sample_weight,feature_names)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::input,result
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.false.,result,ym=real(y,dp),weights=sample_weight)
  end subroutine
  recursive function mixed_fit_dd(self,x,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%dense=x
    call fit_storage_core(self,input,feature_names,.true.,z,weights=sample_weight)
  end function
  recursive function mixed_fit_dr(self,x,y,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%dense=x
    call fit_storage_core(self,input,feature_names,.true.,z,yr=y,weights=sample_weight)
  end function
  recursive function mixed_fit_di(self,x,y,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%dense=x
    call fit_storage_core(self,input,feature_names,.true.,z,yi=y,weights=sample_weight)
  end function
  recursive function mixed_fit_dm(self,x,y,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%dense=x
    call fit_storage_core(self,input,feature_names,.true.,z,ym=y,weights=sample_weight)
  end function
  recursive function mixed_fit_dim(self,x,y,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%dense=x
    call fit_storage_core(self,input,feature_names,.true.,z,ym=real(y,dp),weights=sample_weight)
  end function
  recursive function mixed_map_dense(self,x)result(z)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input,z
    input%dense=x;z=self%map_storage(input)
  end function
  recursive function mixed_inverse_dense(self,x)result(z)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input,z
    input%dense=x;z=self%inverse_storage(input)
  end function
  recursive function mixed_fit_sd(self,x,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.true.,z,weights=sample_weight)
  end function
  recursive function mixed_fit_sr(self,x,y,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.true.,z,yr=y,weights=sample_weight)
  end function
  recursive function mixed_fit_si(self,x,y,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.true.,z,yi=y,weights=sample_weight)
  end function
  recursive function mixed_fit_sm(self,x,y,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.true.,z,ym=y,weights=sample_weight)
  end function
  recursive function mixed_fit_sim(self,x,y,feature_names,sample_weight)result(z)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input,z
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.true.,z,ym=real(y,dp),weights=sample_weight)
  end function
  recursive function mixed_map_csr(self,x)result(z)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input,z
    input%sparse=x;z=self%map_storage(input)
  end function
  recursive function mixed_inverse_csr(self,x)result(z)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input,z
    input%sparse=x;z=self%inverse_storage(input)
  end function
  recursive function regression_storage(model,x)result(values)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:),matrix(:,:)
    if(kmeans_supported(model))then
      values=real(labels_kmeans_storage(model,x),dp);return
    end if
    if(outlier_leaf(model))then
      values=outlier_response(model,x,'predict');return
    end if
    select type(model)
    type is(affinity_propagation)
      if(allocated(x%dense))then;values=real(model%predict(x%dense),dp)
      else;values=real(model%predict(x%sparse),dp);end if
      return
    type is(mean_shift)
      call require(allocated(x%dense),'MeanShift requires dense feature input');values=real(model%predict(x%dense),dp);return
    type is(birch)
      values=real(model%bridge_component_labels(x),dp);return
    type is(gaussian_mixture)
      call require(allocated(x%dense),'mixture prediction requires dense input');values=real(model%predict(x%dense),dp);return
    type is(bayesian_gaussian_mixture)
      call require(allocated(x%dense),'mixture prediction requires dense input');values=real(model%predict(x%dense),dp);return
    type is(frozen_estimator)
      if(component_predictor_supported(model))then
        values=real(model%bridge_component_labels(x),dp);return
      endif
      matrix=model%bridge_regression(x)
      call require(size(matrix,2)==1,'Pipeline vector prediction requires one output; use predict_matrix')
      values=matrix(:,1);return
    class is(rfe)
      values=recursive_predict_input(model,x);return
    type is(pipeline)
      values=predict_storage_core(model,x);return
    type is(transformed_target_regressor)
      if(allocated(x%dense))then
        values=model%predict(x%dense)
      else
        values=model%predict(x%sparse)
      end if
      return
    end select
    if(allocated(x%dense))then
      values=regression_values(model,x%dense)
    else if(matrix_regressor_supported(model))then
      matrix=predict_matrix_regressor(model,x%sparse)
      call require(size(matrix,2)==1,'Pipeline vector prediction requires one output; use predict_matrix')
      values=matrix(:,1)
    else
      values=sparse_regression(model,x%sparse)
    end if
  end function
  recursive function class_response_storage(model,x,method)result(response)
    class(*),intent(in)::model
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    if(kmeans_supported(model))then
      call require(method=='predict','clustering estimator has no requested response')
      response%values=reshape(real(labels_kmeans_storage(model,x),dp),[x%n_rows(),1]);response%vector_response=.true.;return
    end if
    if(outlier_leaf(model))then
      response%values=reshape(outlier_response(model,x,method),[x%n_rows(),1]);response%vector_response=.true.;return
    end if
    select type(model)
    type is(affinity_propagation)
      call require(method=='predict','AffinityPropagation has no requested response')
      if(allocated(x%dense))then
        response%values=reshape(real(model%predict(x%dense),dp),[x%n_rows(),1])
      else
        response%values=reshape(real(model%predict(x%sparse),dp),[x%n_rows(),1])
      end if
      response%vector_response=.true.
    type is(mean_shift)
      call require(method=='predict','MeanShift has no requested response')
      call require(allocated(x%dense),'MeanShift requires dense feature input')
      response%values=reshape(real(model%predict(x%dense),dp),[x%n_rows(),1]);response%vector_response=.true.
    type is(birch)
      call require(method=='predict','BIRCH has no requested response')
      response%values=reshape(real(model%bridge_component_labels(x),dp),[x%n_rows(),1]);response%vector_response=.true.
    class is(rfe)
      response=recursive_response_input(model,x,method)
    type is(gaussian_mixture)
      call require(allocated(x%dense),'mixture response requires dense input')
      select case(method)
      case('predict');response%values=reshape(real(model%predict(x%dense),dp),[x%n_rows(),1]);response%vector_response=.true.
      case('predict_proba');response%values=model%predict_proba(x%dense)
      case default;call require(.false.,'mixture has no requested response')
      end select
    type is(bayesian_gaussian_mixture)
      call require(allocated(x%dense),'mixture response requires dense input')
      select case(method)
      case('predict');response%values=reshape(real(model%predict(x%dense),dp),[x%n_rows(),1]);response%vector_response=.true.
      case('predict_proba');response%values=model%predict_proba(x%dense)
      case default;call require(.false.,'mixture has no requested response')
      end select
    type is(pipeline)
      response=response_storage_core(model,x,method)
    type is(frozen_estimator)
      response=model%bridge_response_readonly(x,method)
    class default
      if(allocated(x%dense))then
        response=classifier_matrix_response(model,x%dense,method)
      else
        response=classifier_matrix_response(model,x%sparse,method)
      end if
    end select
  end function
  recursive function predict_storage_core(self,x)result(y)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::y(:)
    type(composition_matrix)::z
    integer::n
    z=through_storage(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no predict')
    call require(estimator_kind(self%steps(n)%model)==2.or.component_predictor_supported(self%steps(n)%model),'Pipeline vector predict requires a regressor')
    y=regression_storage(self%steps(n)%model,z)
  end function
  recursive function predict_matrix_storage_core(self,x)result(y)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::y(:,:),vector(:)
    type(composition_matrix)::z
    type(matrix_prediction)::response
    integer::n
    z=through_storage(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no predict')
    select type(model=>self%steps(n)%model)
    type is(pipeline)
      y=predict_matrix_storage_core(model,z)
    class is(rfe)
      y=recursive_matrix_predict_input(model,z)
    type is(frozen_estimator)
      if(component_predictor_supported(model))then
        vector=real(model%bridge_component_labels(z),dp);y=reshape(vector,[size(vector),1]);return
      end if
      response=model%bridge_response_readonly(z,'predict');y=response%values
    type is(transformed_target_regressor)
      if(allocated(z%dense))then
        y=model%predict_matrix(z%dense)
      else
        y=model%predict_matrix(z%sparse)
      end if
    class default
      if(estimator_kind(model)==1)then
        response=class_response_storage(model,z,'predict');y=response%values
      else if(matrix_regressor_supported(model))then
        if(allocated(z%dense))then
          y=predict_matrix_regressor(model,z%dense)
        else
          y=predict_matrix_regressor(model,z%sparse)
        end if
      else
        vector=regression_storage(model,z);y=reshape(vector,[size(vector),1])
      end if
    end select
  end function
  recursive function response_storage_core(self,x,method)result(response)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    type(composition_matrix)::z
    integer::n
    z=through_storage(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no response')
    call require(estimator_kind(self%steps(n)%model)==1.or.component_predictor_supported(self%steps(n)%model),'Pipeline classification response requires a classifier')
    response=class_response_storage(self%steps(n)%model,z,method)
  end function
  recursive real(dp)function score_storage_core(self,x,y,sample_weight)result(value)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::z
    type(matrix_prediction)::response
    integer,allocatable::target(:),predicted(:)
    integer::n
    call require(.not.outlier_supported(self).or.outlier_score_supported(self),'outlier pipeline has no default score')
    if(unsupervised_score_supported(self))then
      value=self%bridge_weighted_score_storage(x,sample_weight);return
    end if
    z=through_storage(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no score')
    if(outlier_score_supported(self%steps(n)%model))then
      response=class_response_storage(self%steps(n)%model,z,'predict')
      value=accuracy_score(y,response%values,sample_weight=sample_weight);return
    end if
    select type(model=>self%steps(n)%model)
    type is(frozen_estimator)
      value=model%bridge_score_readonly(z,reshape(y,[size(y),1]),sample_weight,.true.);return
    class is(rfe)
      value=recursive_score_input(model,z,y,sample_weight);return
    end select
    select case(estimator_kind(self%steps(n)%model))
    case(1)
      target=integer_labels(y);response=class_response_storage(self%steps(n)%model,z,'predict')
      call require(size(response%values,2)==1,'Pipeline vector labels require one output; use score with matrix targets')
      predicted=int(response%values(:,1));call require(size(predicted)==size(target),'Pipeline score target length mismatch')
      call score_weights(sample_weight,size(target),'Pipeline');value=ieee_mean(merge(1._dp,0._dp,predicted==target),sample_weight)
    case(2)
      select type(model=>self%steps(n)%model)
      type is(pipeline);value=score_storage_core(model,z,y,sample_weight)
      class is(tweedie_regressor)
        if(allocated(z%dense))then
          value=model%score(z%dense,y,sample_weight)
        else
          value=model%score(z%sparse,y,sample_weight)
        end if
      class default
        if(allocated(z%dense))then
          value=regression_model_score(model,z%dense,y,sample_weight)
        else
          value=regression_score(y,regression_storage(model,z),sample_weight,'Pipeline')
        end if
      end select
    case default;call require(.false.,'Pipeline final transformer has no score')
    end select
  end function
  recursive real(dp)function score_matrix_storage_core(self,x,y,sample_weight)result(value)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::z
    type(matrix_prediction)::response
    integer,allocatable::observed(:,:)
    integer::n
    call require(.not.outlier_supported(self).or.outlier_score_supported(self),'outlier pipeline has no default score')
    if(unsupervised_score_supported(self))then
      value=self%bridge_weighted_score_storage(x,sample_weight);return
    end if
    z=through_storage(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no score')
    if(outlier_score_supported(self%steps(n)%model))then
      response=class_response_storage(self%steps(n)%model,z,'predict')
      value=accuracy_score(y,response%values,sample_weight=sample_weight);return
    end if
    select type(model=>self%steps(n)%model)
    class is(tweedie_regressor)
      call require(.false.,'Tweedie score requires a one-dimensional target')
    type is(pipeline);value=score_matrix_storage_core(model,z,y,sample_weight)
    class is(rfe);value=recursive_matrix_score_input(model,z,y,sample_weight)
    type is(frozen_estimator)
      value=model%bridge_score_readonly(z,y,sample_weight,.false.)
    type is(transformed_target_regressor)
      if(allocated(z%dense))then
        value=model%score(z%dense,y,sample_weight)
      else
        value=model%score(z%sparse,y,sample_weight)
      end if
    class default
      if(estimator_kind(model)==1)then
        observed=classifier_integer_labels(y);response=class_response_storage(model,z,'predict')
        value=accuracy_score(observed,int(response%values),sample_weight=sample_weight)
      else if(allocated(z%dense))then
        value=score_matrix_regressor(model,z%dense,y,sample_weight)
      else
        value=score_matrix_regressor(model,z%sparse,y,sample_weight)
      end if
    end select
  end function
  recursive function pipeline_predict_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%sparse=x
    values=predict_storage_core(self,input)
  end function
  recursive function pipeline_predict_matrix_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    input%sparse=x
    values=predict_matrix_storage_core(self,input)
  end function
  recursive function pipeline_response_matrix_csr(self,x,method)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::values
    type(composition_matrix)::input
    input%sparse=x
    values=response_storage_core(self,input,method)
  end function
  recursive function pipeline_class_matrix_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    response=response_storage_core(self,input,'predict')
    values=int(response%values)
  end function
  recursive function pipeline_labels_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    response=response_storage_core(self,input,'predict')
    call require(size(response%values,2)==1,'Pipeline vector labels require one output; use predict_class_matrix')
    values=int(response%values(:,1))
  end function
  recursive function pipeline_proba_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('predict_proba'),'Pipeline final estimator has no predict_proba')
    response=response_storage_core(self,input,'predict_proba')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_log_proba_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('predict_log_proba'),'Pipeline final estimator has no predict_log_proba')
    response=response_storage_core(self,input,'predict_log_proba')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_decisions_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('decision_function'),'Pipeline final estimator has no decision_function')
    response=response_storage_core(self,input,'decision_function')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_proba_multi_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('predict_proba'),'Pipeline final estimator has no predict_proba')
    response=response_storage_core(self,input,'predict_proba')
    call require(allocated(response%outputs),'Pipeline probability response is an array')
    values=response%outputs
  end function
  recursive function pipeline_log_proba_multi_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('predict_log_proba'),'Pipeline final estimator has no predict_log_proba')
    response=response_storage_core(self,input,'predict_log_proba')
    call require(allocated(response%outputs),'Pipeline probability response is an array')
    values=response%outputs
  end function
  recursive real(dp) function score_csr_real(self,x,y,sample_weight)result(value)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=score_storage_core(self,input,y,sample_weight)
  end function
  recursive real(dp) function score_csr_integer(self,x,y,sample_weight)result(value)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=score_storage_core(self,input,real(y,dp),sample_weight)
  end function
  recursive real(dp) function score_csr_matrix(self,x,y,sample_weight)result(value)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=score_matrix_storage_core(self,input,y,sample_weight)
  end function
  recursive real(dp) function score_csr_integer_matrix(self,x,y,sample_weight)result(value)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=score_matrix_storage_core(self,input,real(y,dp),sample_weight)
  end function
  recursive function prefix_mixed_dense(self,x)result(z)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input,z
    input%dense=x;z=through_storage(self,input,.false.)
  end function
  recursive function prefix_mixed_csr(self,x)result(z)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input,z
    input%sparse=x;z=through_storage(self,input,.false.)
  end function
  logical function same_name(a,b) result(equal)
    character(*), intent(in) :: a,b
    equal=len(a)==len(b)
    if(equal) equal=a==b
  end function
  recursive logical function transform_supported(model) result(ok)
    class(*), intent(in) :: model
    ok=.false.
    select type(model)
    type is(pipeline)
      ok=.false.
      if(allocated(model%steps)) then
        if(size(model%steps)>0) then
          associate(last=>model%steps(size(model%steps)))
            ok=last%action=='passthrough'
            if(.not.ok.and.allocated(last%model)) ok=transform_supported(last%model)
          end associate
        end if
      end if
    type is(select_from_model)
      ok=.true.
    class is(rfe)
      ok=.true.
    type is(sequential_feature_selector)
      ok=.true.
    type is(select_k_best)
      ok=.true.
    class is(generic_univariate_select)
      ok=.true.
    type is(target_encoder)
      ok=.true.
    class default
      ok=composition_supported(model)
    end select
  end function
  recursive integer function estimator_kind(model) result(kind)
    class(*), intent(in) :: model
    kind=0
    select type(model)
    type is(pipeline)
      if(allocated(model%steps)) then
        if(size(model%steps)>0) then
          associate(last=>model%steps(size(model%steps)))
            if(last%action=='model'.and.allocated(last%model)) kind=estimator_kind(last%model)
          end associate
        end if
      end if
    class is(rfe)
      kind=recursive_kind(model)
    type is(frozen_estimator)
      kind=model%bridge_kind()
    type is(transformed_target_regressor)
      kind=2
    class default
      if(base_supported(model,.false.).or.matrix_regressor_supported(model)) kind=2
      if(base_supported(model,.true.).or.matrix_classifier_supported(model)) kind=1
    end select
  end function
  recursive logical function transductive_tail(model)result(ok)
    class(*),intent(in)::model
    integer::n
    ok=transductive_supported(model)
    select type(model)
    type is(pipeline)
      if(.not.allocated(model%steps))return
      n=size(model%steps);if(n==0)return
      if(model%steps(n)%action/='model'.or..not.allocated(model%steps(n)%model))return
      ok=transductive_tail(model%steps(n)%model)
    type is(frozen_estimator)
      if(associated(model%estimator))ok=transductive_tail(model%estimator)
    end select
  end function
  recursive logical function fit_transform_supported(model)result(ok)
    class(*),intent(in)::model
    integer::n
    ok=manifold_fit_supported(model).or.transform_supported(model)
    select type(model)
    type is(pipeline)
      ok=.false.;if(.not.allocated(model%steps))return
      n=size(model%steps);if(n==0)return
      if(model%steps(n)%action=='passthrough')then
        ok=.true.
      else if(allocated(model%steps(n)%model))then
        ok=fit_transform_supported(model%steps(n)%model)
      end if
    end select
  end function
  recursive logical function names_supported(model)result(ok)
    class(*),intent(in)::model
    integer::n
    ok=transform_supported(model)
    select type(model)
    type is(tsne);ok=.true.
    type is(pipeline)
      ok=.false.;if(.not.allocated(model%steps))return
      n=size(model%steps);if(n==0)return
      if(model%steps(n)%action=='passthrough')then
        ok=.true.
      else if(allocated(model%steps(n)%model))then
        ok=names_supported(model%steps(n)%model)
      end if
    end select
  end function
  recursive logical function final_fit_supported(model)result(ok)
    class(*),intent(in)::model
    ok=transform_supported(model).or.estimator_kind(model)>0.or.component_predictor_supported(model).or.transductive_supported(model).or.manifold_fit_supported(model).or.outlier_leaf(model).or.covariance_leaf(model)
    select type(model)
    type is(kernel_density);ok=.true.
    type is(pipeline);ok=model%bridge_supports('fit')
    type is(frozen_estimator);ok=model%has_method('fit')
    end select
  end function
  subroutine validate(self,transform_final)
    class(pipeline), intent(in) :: self
    logical, intent(in) :: transform_final
    character(15), parameter :: reserved(4)=[character(15)::'steps','memory','verbose','transform_input']
    integer :: i,j,n
    call require(allocated(self%steps),'Pipeline steps are unallocated')
    n=size(self%steps);call require(n>0,'Pipeline requires at least one step')
    do i=1,n
      associate(step=>self%steps(i))
        call require(allocated(step%name),'Pipeline step name is unallocated')
        call require(index(step%name,'__')==0,'Pipeline step name contains __')
        do j=1,size(reserved)
          call require(.not.same_name(step%name,trim(reserved(j))),'Pipeline step name conflicts with a control')
        end do
        do j=1,i-1
          call require(.not.same_name(step%name,self%steps(j)%name),'Pipeline step names must be unique')
        end do
        call require(any(step%action==['model           ','passthrough     ']),'Pipeline invalid step action')
        if(step%action=='passthrough') cycle
        call require(allocated(step%model),'Pipeline step model is unallocated')
        if(i<n) then
          call require(transform_supported(step%model),'Pipeline step must support transform')
        else if(transform_final)then
          call require(fit_transform_supported(step%model),'Pipeline final estimator must support fit_transform')
        else
          call require(final_fit_supported(step%model),'Pipeline unsupported final model')
        end if
      end associate
    end do
  end subroutine
  recursive logical function preserves_names(model,sparse_input) result(preserved)
    class(*), intent(in) :: model
    logical,optional,intent(in)::sparse_input
    logical::sparse
    integer :: i
    sparse=.false.;if(present(sparse_input))sparse=sparse_input
    preserved=.false.
    select type(model)
    type is(function_transformer)
      if(sparse)then
        preserved=.not.model%validate.and..not.associated(model%func_csr).and..not.associated(model%func_csr_to_dense)
      else
        preserved=.not.model%validate.and..not.associated(model%func).and..not.associated(model%func_dense_to_csr)
      end if
    type is(pipeline)
      preserved=.true.
      do i=1,size(model%steps)
        if(model%steps(i)%action=='passthrough') cycle
        if(.not.preserves_names(model%steps(i)%model,sparse)) preserved=.false.
      end do
    end select
  end function
  function integer_labels(y) result(values)
    real(dp), intent(in) :: y(:)
    integer, allocatable :: values(:)
    call require(all(ieee_is_finite(y)),'Pipeline classifier targets must be finite')
    call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
      'Pipeline classifier target exceeds native integer range')
    call require(all(modulo(y,1._dp)==0),'Pipeline classifier requires integral targets')
    values=int(y)
  end function
  recursive function train_transform(model,x,names,do_transform,yr,yi) result(z)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: names(:)
    logical, intent(in) :: do_transform
    real(dp), optional, intent(in) :: yr(:)
    integer, optional, intent(in) :: yi(:)
    real(dp), allocatable :: z(:,:)
    select type(model)
    type is(pipeline)
      if(do_transform) then
        if(present(yi)) then
          z=model%fit_transform(x,yi,feature_names=names)
        else if(present(yr)) then
          z=model%fit_transform(x,yr,feature_names=names)
        else
          z=model%fit_transform(x,names)
        end if
      else
        if(present(yi)) then
          call model%fit(x,yi,feature_names=names)
        else if(present(yr)) then
          call model%fit(x,yr,feature_names=names)
        else
          call model%fit(x,names)
        end if
      end if
    type is(target_encoder)
      call require(present(yr).or.present(yi),'Pipeline supervised transformer requires a vector target')
      if(do_transform) then
        if(present(yi)) then
          z=model%fit_transform(x,yi)
        else
          z=model%fit_transform(x,yr)
        end if
      else
        if(present(yi)) then
          call model%fit(x,yi)
        else
          call model%fit(x,yr)
        end if
      end if
    type is(select_from_model)
      if(present(yi)) then
        call model%fit(x,yi,feature_names=names)
      else if(present(yr)) then
        call model%fit(x,yr,feature_names=names)
      else
        call model%fit(x,feature_names=names)
      end if
      if(do_transform) z=model%transform(x)
    class is(rfe)
      block
        type(composition_matrix)::input,output
        input%dense=x;output=recursive_fit_input(model,input,names,do_transform,yr,yi)
        if(do_transform)z=output%dense
      end block
    type is(sequential_feature_selector)
      call require(present(yr).or.present(yi),'Pipeline supervised transformer requires a vector target')
      if(present(yi)) then
        call model%fit(x,yi)
      else
        call model%fit(x,yr)
      end if
      if(do_transform) z=model%transform(x)
    type is(select_k_best)
      call require(present(yr).or.present(yi),'Pipeline supervised transformer requires a vector target')
      if(present(yi)) then
        call model%fit(x,yi)
      else
        call model%fit(x,yr)
      end if
      if(do_transform) z=model%transform(x)
    class is(generic_univariate_select)
      call require(present(yr).or.present(yi),'Pipeline supervised transformer requires a vector target')
      if(present(yi)) then
        call model%fit(x,yi)
      else
        call model%fit(x,yr)
      end if
      if(do_transform) z=model%transform(x)
    class default
      if(do_transform) then
        z=composition_fit_transform(model,x,names)
      else
        call composition_fit(model,x,names)
      end if
    end select
    if(.not.allocated(z)) allocate(z(0,0))
  end function
  recursive function map_step(model,x) result(z)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    select type(model)
    type is(select_from_model)
      z=model%transform(x)
    class is(rfe)
      z=model%transform(x)
    type is(sequential_feature_selector)
      z=model%transform(x)
    type is(select_k_best)
      z=model%transform(x)
    class is(generic_univariate_select)
      z=model%transform(x)
    type is(target_encoder)
      z=model%transform(x)
    class default
      z=composition_transform(model,x)
    end select
  end function
  recursive subroutine fit_regressor(model,x,y,weights,names)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: weights(:)
    type(feature_string), optional, intent(in) :: names(:)
    select type(model)
    type is(pipeline)
      call model%fit(x,y,weights,feature_names=names);return
    type is(transformed_target_regressor)
      call model%fit(x,y,weights);return
    end select
    if(matrix_regressor_supported(model).and..not.base_supported(model,.false.))then
      call require(.not.matrix_regressor_requires_matrix(model),'Pipeline multi-task regressor requires matrix targets')
      call fit_matrix_regressor(model,x,reshape(y,[size(y),1]),weights);return
    end if
    select type(model)
    type is(frozen_estimator)
      call model%fit(x,y,weights)
    type is(linear_regression)
      call linear_fit()
    type is(ridge)
      call linear_fit()
    class is(elastic_net)
      call linear_fit()
    class default
      call train_regressor(model,x,y,weights)
    end select
  contains
    subroutine linear_fit()
      call check_xy(x,size(y));call require(all(ieee_is_finite(y)),'Pipeline regression targets must be finite')
      if(present(weights)) then
        call require(size(weights)==size(y),'Pipeline fit weight length mismatch')
        call require(all(ieee_is_finite(weights)),'Pipeline fit weights must be finite')
      end if
      select type(model)
      class is(linear_regression)
        if(present(weights))then
          call model%fit(x,y,weights)
        else
          call model%fit(x,y)
        end if
      end select
    end subroutine
  end subroutine
  recursive subroutine fit_core(self,x,feature_names,transform_final,z,yr,yi,ym,weights)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    logical,intent(in)::transform_final
    real(dp),allocatable,intent(out)::z(:,:)
    real(dp),optional,intent(in)::yr(:),ym(:,:),weights(:)
    integer,optional,intent(in)::yi(:)
    type(composition_matrix)::input,result
    input%dense=x
    call fit_storage_core(self,input,feature_names,transform_final,result,yr,yi,ym,weights)
    if(transform_final)then
      call require(allocated(result%dense),'Pipeline sparse result requires fit_transform_mixed')
      call move_alloc(result%dense,z)
    else
      allocate(z(0,0))
    end if
  end subroutine
  recursive subroutine fit_storage_core(self,x,feature_names,transform_final,z,yr,yi,ym,weights,training_labels)
    class(pipeline), intent(inout) :: self
    type(composition_matrix),intent(inout)::x
    type(feature_string), optional, intent(in) :: feature_names(:)
    logical, intent(in) :: transform_final
    type(composition_matrix),intent(out)::z
    real(dp), optional, intent(in) :: yr(:),ym(:,:),weights(:)
    integer, optional, intent(in) :: yi(:)
    integer,allocatable,optional,intent(out)::training_labels(:)
    type(feature_string), allocatable :: names(:),checked(:)
    type(composition_matrix)::work,discard
    integer, allocatable :: target(:)
    integer :: i,n,kind
    call validate(self,transform_final);self%fitted_=.false.
    if(allocated(self%classes_)) deallocate(self%classes_)
    if(allocated(self%classes_multi_))deallocate(self%classes_multi_)
    if(allocated(self%feature_names_in_)) deallocate(self%feature_names_in_)
    if(present(feature_names)) then
      checked=input_names(x%n_cols(),feature_names);names=checked;self%feature_names_in_=checked
    end if
    self%n_features_in_=x%n_cols();self%n_features_out_=-1;self%target_rank_=0
    if(present(yr).or.present(yi)) self%target_rank_=1
    if(present(ym)) self%target_rank_=2
    call move_composition(x,work);n=size(self%steps)
    do i=1,n
      associate(step=>self%steps(i))
        step%input_width_=work%n_cols();step%output_width_=-1;step%integer_target_=present(yi)
        if(allocated(step%input_names_)) deallocate(step%input_names_)
        if(allocated(names)) step%input_names_=names
        if(step%action=='passthrough') then
          step%output_width_=work%n_cols();cycle
        end if
        if(i==n)then
          select type(child=>step%model)
          type is(pipeline)
            if(child%bridge_supports('fit_predict'))then
              block
                type(composition_matrix)::inner_input
                inner_input=work
                call fit_storage_core(child,inner_input,names,transform_final,discard,yr,yi,ym,weights,training_labels)
              end block
              if(transform_final)then
                call move_composition(discard,work);step%output_width_=work%n_cols()
              end if
              cycle
            end if
          end select
        end if
        if(i==n.and.covariance_leaf(step%model))then
          call fit_covariance_storage(step%model,work,weights);cycle
        end if
        if(i==n.and.outlier_leaf(step%model))then
          call fit_outlier_storage(step%model,work,weights,training_labels);cycle
        end if
        if(i==n.and.embedding_supported(step%model))then
          discard=embedding_fit_map(step%model,work,names,transform_final,weights)
          if(transform_final)then
            call move_composition(discard,work);step%output_width_=work%n_cols()
          end if
          cycle
        end if
        if(i==n.and.manifold_fit_supported(step%model))then
          discard=fit_manifold_storage(step%model,work,transform_final,weights)
          if(transform_final)then
            call move_composition(discard,work);step%output_width_=work%n_cols()
          end if
          cycle
        end if
        if(i==n.and.transductive_supported(step%model))then
          call fit_transductive_storage(step%model,work,weights,training_labels)
          cycle
        end if
        if(i==n.and..not.transform_final)then
          select type(model=>step%model)
          type is(kernel_density)
            call require(allocated(work%dense),'KernelDensity fitting requires dense input')
            call model%fit(work%dense,weights)
            cycle
          end select
        endif
        if(i==n.and.present(training_labels))then
          select type(model=>step%model)
          type is(birch)
            call require(.not.present(weights),'BIRCH fit does not accept sample_weight')
            if(allocated(work%dense))then
              training_labels=model%fit_predict(work%dense)
            else
              training_labels=model%fit_predict(work%sparse)
            end if
            cycle
          end select
        end if
        if(i==n.and.kmeans_supported(step%model))then
          if(transform_final)then
            discard%dense=fit_map_kmeans_storage(step%model,work,weights)
            call move_composition(discard,work);step%output_width_=work%n_cols()
          else
            call fit_kmeans_storage(step%model,work,weights,training_labels)
          end if
          cycle
        end if
        if(i<n.or.transform_final) then
          if(i==n.and.present(weights))then
            select type(tail=>step%model)
            type is(frozen_estimator)
              ! Frozen fitting is a no-op and accepts ignored fit parameters.
            class default
              call require(.false.,'Pipeline final transformer has no native fit weights')
            end select
          end if
          if(i==n)then
            discard=train_transform_storage(step%model,work,names,.true.,yr,yi,ym,weights)
          else
            discard=train_transform_storage(step%model,work,names,.true.,yr,yi,ym)
          endif
          if(.not.preserves_names(step%model,allocated(work%sparse))) then
            if(allocated(names)) deallocate(names)
          end if
          call move_composition(discard,work);step%output_width_=work%n_cols()
        else
          select type(model=>step%model)
          type is(gaussian_mixture)
            call require(.not.present(weights),'mixture fit does not accept sample_weight')
            call require(allocated(work%dense),'mixture fitting requires dense input')
            if(present(training_labels))then
              training_labels=model%fit_predict(work%dense)
            else
              call model%fit(work%dense)
            end if
            cycle
          type is(bayesian_gaussian_mixture)
            call require(.not.present(weights),'mixture fit does not accept sample_weight')
            call require(allocated(work%dense),'mixture fitting requires dense input')
            if(present(training_labels))then
              training_labels=model%fit_predict(work%dense)
            else
              call model%fit(work%dense)
            end if
            cycle
          type is(pipeline)
            if(present(training_labels).or.model%bridge_kind()==0)then
              block
                type(composition_matrix)::inner_input,inner_result
                inner_input=work
                call fit_storage_core(model,inner_input,names,.false.,inner_result,yr,yi,ym,weights,training_labels)
              end block
              cycle
            end if
          end select
          if(allocated(work%sparse))then
            call fit_sparse_tail(self,step%model,work%sparse,names,yr,yi,ym,weights)
            select type(model=>step%model)
            type is(frozen_estimator)
              if(i==1.and.(component_predictor_supported(model).or.transductive_tail(model)))then
                if(model%bridge_features()>0)self%n_features_in_=model%bridge_features()
              end if
            end select
            cycle
          end if
          select type(model=>step%model)
          class is(rfe)
            discard=recursive_fit_input(model,work,names,.false.,yr,yi,weights,ym)
            if(recursive_kind(model)==1)call record_classes(self,model)
            cycle
          type is(sequential_feature_selector)
            discard=train_transform_storage(model,work,names,.false.,yr,yi,ym,weights)
            cycle
          end select
          kind=estimator_kind(step%model)
          select type(model=>step%model)
          type is(frozen_estimator)
            call model%fit(work%dense)
            if(kind==1)call record_classes(self,model)
            if(i==1) then
              if(model%bridge_features()>0) self%n_features_in_=model%bridge_features()
            end if
            cycle
          end select
          select case(kind)
          case(1)
            call require(present(yi).or.present(yr).or.present(ym),'Pipeline classifier requires a target')
            if(present(ym))then
              select type(model=>step%model)
              type is(pipeline);call model%fit(work%dense,ym,weights,feature_names=names)
              class default;call fit_matrix_classifier(model,work%dense,ym,weights)
              end select
              call record_classes(self,step%model)
              cycle
            else if(present(yi)) then
              target=yi
            else
              target=integer_labels(yr)
            end if
            select type(model=>step%model)
            type is(pipeline)
              if(present(yi)) then
                call model%fit(work%dense,yi,weights,feature_names=names)
              else
                call model%fit(work%dense,yr,weights,feature_names=names)
              end if
            class default
              if(matrix_classifier_supported(model))then
                call fit_matrix_classifier(model,work%dense,reshape(real(target,dp),[size(target),1]),weights)
              else
                call train_classifier(model,work%dense,target,weights)
              end if
            end select
            call record_classes(self,step%model)
          case(2)
            if(present(ym)) then
              select type(model=>step%model)
              type is(transformed_target_regressor)
                call model%fit(work%dense,ym,weights)
              type is(pipeline)
                call model%fit(work%dense,ym,weights,feature_names=names)
              class default
                call fit_matrix_regressor(model,work%dense,ym,weights)
              end select
            else
              call require(present(yr).or.present(yi),'Pipeline regressor requires a target')
              if(present(yi)) then
                select type(model=>step%model)
                type is(pipeline)
                  call model%fit(work%dense,yi,weights,feature_names=names)
                class default
                  call fit_regressor(model,work%dense,real(yi,dp),weights,names)
                end select
              else
                call fit_regressor(step%model,work%dense,yr,weights,names)
              end if
            end if
          case default
            call require(.not.present(weights),'Pipeline final transformer has no native fit weights')
            discard=train_transform_storage(step%model,work,names,.false.,yr,yi)
          end select
        end if
      end associate
    end do
    self%estimator_kind_=0
    associate(last=>self%steps(n))
      if(last%action=='model') self%estimator_kind_=estimator_kind(last%model)
      if(transform_final.or.last%action=='passthrough') self%n_features_out_=work%n_cols()
    end associate
    call move_composition(work,z);self%fitted_=.true.
  end subroutine
  subroutine record_classes(self,model)
    class(pipeline),intent(inout)::self
    class(*),intent(in)::model
    type(matrix_prediction)::metadata
    select type(model)
    class is(rfe)
      call require(allocated(model%estimator_),'RFE is not fitted')
      metadata=classifier_metadata(model%estimator_)
      if(allocated(metadata%array_classes))self%classes_=metadata%array_classes
      if(allocated(metadata%classes))self%classes_multi_=metadata%classes
    type is(frozen_estimator)
      metadata=model%bridge_metadata()
      if(allocated(metadata%array_classes))self%classes_=metadata%array_classes
      if(allocated(metadata%classes))self%classes_multi_=metadata%classes
    type is(pipeline)
      if(allocated(model%classes_))self%classes_=model%classes_
      if(allocated(model%classes_multi_))self%classes_multi_=model%classes_multi_
    class default
      metadata=classifier_metadata(model)
      if(allocated(metadata%array_classes))self%classes_=metadata%array_classes
      if(allocated(metadata%classes))self%classes_multi_=metadata%classes
    end select
  end subroutine
  recursive function mixture_fit_predict_dense_real(self,x,y,sample_weight,feature_names)result(labels)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer,allocatable::labels(:)
    type(composition_matrix)::input,result
    call require(self%bridge_supports('fit_predict'),'Pipeline final estimator has no fit_predict')
    input%dense=x
    call fit_storage_core(self,input,feature_names,.false.,result,yr=y,weights=sample_weight,training_labels=labels)
  end function
  recursive function mixture_fit_predict_dense_integer(self,x,y,sample_weight,feature_names)result(labels)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer,allocatable::labels(:)
    type(composition_matrix)::input,result
    call require(self%bridge_supports('fit_predict'),'Pipeline final estimator has no fit_predict')
    input%dense=x
    call fit_storage_core(self,input,feature_names,.false.,result,yi=y,weights=sample_weight,training_labels=labels)
  end function
  recursive function mixture_fit_predict_dense_matrix(self,x,y,sample_weight,feature_names)result(labels)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer,allocatable::labels(:)
    type(composition_matrix)::input,result
    call require(self%bridge_supports('fit_predict'),'Pipeline final estimator has no fit_predict')
    input%dense=x
    call fit_storage_core(self,input,feature_names,.false.,result,ym=y,weights=sample_weight,training_labels=labels)
  end function
  recursive function mixture_fit_predict_dense_integer_matrix(self,x,y,sample_weight,feature_names)result(labels)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer,allocatable::labels(:)
    type(composition_matrix)::input,result
    call require(self%bridge_supports('fit_predict'),'Pipeline final estimator has no fit_predict')
    input%dense=x
    call fit_storage_core(self,input,feature_names,.false.,result,ym=real(y,dp),weights=sample_weight,training_labels=labels)
  end function
  recursive function mixture_fit_predict_csr_real(self,x,y,sample_weight,feature_names)result(labels)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer,allocatable::labels(:)
    type(composition_matrix)::input,result
    call require(self%bridge_supports('fit_predict'),'Pipeline final estimator has no fit_predict')
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.false.,result,yr=y,weights=sample_weight,training_labels=labels)
  end function
  recursive function mixture_fit_predict_csr_integer(self,x,y,sample_weight,feature_names)result(labels)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer,allocatable::labels(:)
    type(composition_matrix)::input,result
    call require(self%bridge_supports('fit_predict'),'Pipeline final estimator has no fit_predict')
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.false.,result,yi=y,weights=sample_weight,training_labels=labels)
  end function
  recursive function mixture_fit_predict_csr_matrix(self,x,y,sample_weight,feature_names)result(labels)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer,allocatable::labels(:)
    type(composition_matrix)::input,result
    call require(self%bridge_supports('fit_predict'),'Pipeline final estimator has no fit_predict')
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.false.,result,ym=y,weights=sample_weight,training_labels=labels)
  end function
  recursive function mixture_fit_predict_csr_integer_matrix(self,x,y,sample_weight,feature_names)result(labels)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer,allocatable::labels(:)
    type(composition_matrix)::input,result
    call require(self%bridge_supports('fit_predict'),'Pipeline final estimator has no fit_predict')
    input%sparse=x
    call fit_storage_core(self,input,feature_names,.false.,result,ym=real(y,dp),weights=sample_weight,training_labels=labels)
  end function
  recursive subroutine pipeline_fit_data_bridge(self,x,feature_names)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    call fit_unsupervised(self,x,feature_names)
  end subroutine
  recursive function pipeline_fit_map_data_bridge(self,x,feature_names)result(z)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::z(:,:)
    z=fit_transform_unsupervised(self,x,feature_names)
  end function
  recursive subroutine fit_unsupervised(self,x,feature_names,sample_weight)
    class(pipeline), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp), allocatable :: discarded(:,:)
    call fit_core(self,x,feature_names,.false.,discarded,weights=sample_weight)
  end subroutine
  recursive subroutine fit_regression(self,x,y,sample_weight,feature_names)
    class(pipeline), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp), allocatable :: discarded(:,:)
    call fit_core(self,x,feature_names,.false.,discarded,yr=y,weights=sample_weight)
  end subroutine
  recursive subroutine fit_classification(self,x,y,sample_weight,feature_names)
    class(pipeline), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp), allocatable :: discarded(:,:)
    call fit_core(self,x,feature_names,.false.,discarded,yi=y,weights=sample_weight)
  end subroutine
  recursive subroutine fit_matrix(self,x,y,sample_weight,feature_names)
    class(pipeline), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in) :: y(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp), allocatable :: discarded(:,:)
    call fit_core(self,x,feature_names,.false.,discarded,ym=y,weights=sample_weight)
  end subroutine
  recursive subroutine fit_integer_matrix(self,x,y,sample_weight,feature_names)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    call self%fit(x,real(y,dp),sample_weight,feature_names)
  end subroutine
  recursive function fit_transform_unsupervised(self,x,feature_names,sample_weight) result(z)
    class(pipeline), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp), allocatable :: z(:,:)
    call fit_core(self,x,feature_names,.true.,z,weights=sample_weight)
  end function
  recursive function fit_transform_regression(self,x,y,feature_names,sample_weight) result(z)
    class(pipeline), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in) :: y(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp), allocatable :: z(:,:)
    call fit_core(self,x,feature_names,.true.,z,yr=y,weights=sample_weight)
  end function
  recursive function fit_transform_classification(self,x,y,feature_names,sample_weight) result(z)
    class(pipeline), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp), allocatable :: z(:,:)
    call fit_core(self,x,feature_names,.true.,z,yi=y,weights=sample_weight)
  end function
  recursive function through(self,x,include_final)result(z)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    logical,intent(in)::include_final
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::input,result
    input%dense=x;result=through_storage(self,input,include_final)
    call require(allocated(result%dense),'Pipeline sparse result requires a mixed storage method')
    call move_alloc(result%dense,z)
  end function
  recursive function pipeline_transform(self,x) result(z)
    class(pipeline), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call require(transform_supported(self),'Pipeline final estimator has no transform')
    z=through(self,x,.true.)
  end function
  recursive function regression_values(model,x) result(y)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:),matrix(:,:)
    if(matrix_regressor_supported(model))then
      matrix=predict_matrix_regressor(model,x)
      call require(size(matrix,2)==1,'Pipeline vector prediction requires one output; use predict_matrix')
      y=matrix(:,1);return
    end if
    select type(model)
    class is(rfe)
      y=model%predict(x)
    type is(frozen_estimator)
      y=model%predict(x)
    type is(pipeline)
      y=model%predict(x)
    type is(transformed_target_regressor)
      y=model%predict(x)
    class default
      y=regression(model,x)
    end select
  end function
  recursive function pipeline_predict(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%dense=x
    values=predict_storage_core(self,input)
  end function
  recursive function pipeline_predict_matrix(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    input%dense=x
    values=predict_matrix_storage_core(self,input)
  end function
  recursive function pipeline_response_matrix(self,x,method)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::method
    type(matrix_prediction)::values
    type(composition_matrix)::input
    input%dense=x
    values=response_storage_core(self,input,method)
  end function
  recursive function pipeline_class_matrix(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    response=response_storage_core(self,input,'predict')
    values=int(response%values)
  end function
  recursive function pipeline_prefix(self,x)result(z)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    z=through(self,x,.false.)
  end function
  recursive function pipeline_proba_multi(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('predict_proba'),'Pipeline final estimator has no predict_proba')
    response=response_storage_core(self,input,'predict_proba')
    call require(allocated(response%outputs),'Pipeline probability response is an array')
    values=response%outputs
  end function
  recursive function pipeline_log_proba_multi(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('predict_log_proba'),'Pipeline final estimator has no predict_log_proba')
    response=response_storage_core(self,input,'predict_log_proba')
    call require(allocated(response%outputs),'Pipeline probability response is an array')
    values=response%outputs
  end function
  recursive function classifier_values(model,x) result(y)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: y(:)
    select type(model)
    class is(rfe)
      y=model%predict_classes(x)
    type is(frozen_estimator)
      y=model%predict_class(x)
    type is(pipeline)
      y=model%predict_class(x)
    class default
      if(matrix_classifier_supported(model))then
        block
          type(matrix_prediction)::response
          response=classifier_matrix_response(model,x,'predict')
          call require(size(response%values,2)==1,'Pipeline vector labels require one output; use predict_class_matrix')
          y=int(response%values(:,1))
        end block
      else
        y=labels(model,x)
      end if
    end select
  end function
  recursive function pipeline_component_labels(self,x)result(values)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    integer,allocatable::values(:)
    type(matrix_prediction)::response
    call require(self%bridge_supports('component_predict'),'Pipeline has no component response')
    response=response_storage_core(self,x,'predict');values=int(response%values(:,1))
  end function
  recursive function pipeline_component_decision(self,x)result(values)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(matrix_prediction)::response
    call require(self%bridge_supports('decision_function'),'Pipeline final estimator has no decision_function')
    response=response_storage_core(self,x,'decision_function')
    call require(allocated(response%values),'Pipeline decision response is a list')
    values=response%values
  end function
  recursive function pipeline_component_proba(self,x)result(values)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(matrix_prediction)::response
    call require(self%bridge_supports('predict_proba'),'Pipeline final estimator has no predict_proba')
    response=response_storage_core(self,x,'predict_proba')
    call require(allocated(response%values),'Pipeline probability response is a list')
    values=response%values
  end function
  recursive function pipeline_labels(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    response=response_storage_core(self,input,'predict')
    call require(size(response%values,2)==1,'Pipeline vector labels require one output; use predict_class_matrix')
    values=int(response%values(:,1))
  end function
  recursive function pipeline_proba(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('predict_proba'),'Pipeline final estimator has no predict_proba')
    response=response_storage_core(self,input,'predict_proba')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_decisions(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('decision_function'),'Pipeline final estimator has no decision_function')
    response=response_storage_core(self,input,'decision_function')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive real(dp) function regression_model_score(model,x,y,w) result(value)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: w(:)
    select type(model)
    class is(rfe)
      value=model%score(x,y,w)
    type is(frozen_estimator)
      value=model%score(x,y,w)
    type is(pipeline)
      value=model%score(x,y,w)
    type is(transformed_target_regressor)
      value=model%score(x,y,w)
    class is(tweedie_regressor)
      if(present(w))then
        value=model%score(x,y,w)
      else
        value=model%score(x,y)
      end if
    class default
      value=regression_score(y,regression_values(model,x),w,'Pipeline')
    end select
  end function
  recursive real(dp)function pipeline_weighted_score_storage(self,x,sample_weight)result(value)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::z
    integer::n
    call require(self%bridge_supports('score_unsupervised'),'Pipeline final estimator has no target-free score')
    z=through_storage(self,x,.false.);n=size(self%steps)
    value=model_unsupervised_score(self%steps(n)%model,z,sample_weight)
  end function
  recursive real(dp)function pipeline_weighted_score_dense(self,x,sample_weight)result(value)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:),sample_weight(:)
    type(composition_matrix)::input
    input%dense=x;value=self%bridge_weighted_score_storage(input,sample_weight)
  end function
  recursive real(dp)function pipeline_weighted_score_csr(self,x,sample_weight)result(value)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=self%bridge_weighted_score_storage(input,sample_weight)
  end function
  recursive real(dp)function score_unsupervised_storage(self,x)result(value)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    integer::n
    call require(self%bridge_supports('score_unsupervised'),'Pipeline final estimator has no target-free score')
    z=through_storage(self,x,.false.);n=size(self%steps)
    select type(model=>self%steps(n)%model)
    type is(pipeline);value=score_unsupervised_storage(model,z)
    class default;value=model_unsupervised_score(model,z)
    end select
  end function
  recursive real(dp)function score_without_target(self,x)result(value)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input
    input%dense=x;value=score_unsupervised_storage(self,input)
  end function
  recursive real(dp)function score_csr_without_target(self,x)result(value)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input
    input%sparse=x;value=score_unsupervised_storage(self,input)
  end function
  recursive function score_samples_storage(self,x)result(values)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    real(dp),allocatable::values(:)
    integer::n
    call require(self%bridge_supports('score_samples'),'Pipeline final estimator has no score_samples')
    z=through_storage(self,x,.false.);n=size(self%steps)
    select type(model=>self%steps(n)%model)
    type is(pipeline);values=score_samples_storage(model,z)
    class default;values=model_score_samples(model,z)
    end select
  end function
  recursive function pipeline_score_samples(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%dense=x;values=score_samples_storage(self,input)
  end function
  recursive function pipeline_score_samples_csr(self,x)result(values)
    class(pipeline),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%sparse=x;values=score_samples_storage(self,input)
  end function
  recursive real(dp) function score_real(self,x,y,sample_weight)result(value)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x;value=score_storage_core(self,input,y,sample_weight)
  end function
  recursive real(dp) function score_integer(self,x,y,sample_weight) result(value)
    class(pipeline), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    value=score_real(self,x,real(y,dp),sample_weight)
  end function
  recursive real(dp) function score_matrix(self,x,y,sample_weight)result(value)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x;value=score_matrix_storage_core(self,input,y,sample_weight)
  end function
  recursive real(dp) function score_integer_matrix(self,x,y,sample_weight)result(value)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score(x,real(y,dp),sample_weight)
  end function
  recursive logical function inverse_supported(model) result(available)
    class(*), intent(in) :: model
    available=.true.
    select type(model)
    type is(function_transformer)
    type is(simple_imputer)
    type is(standard_scaler)
    type is(minmax_scaler)
    type is(maxabs_scaler)
    type is(robust_scaler)
    type is(power_transformer)
    type is(quantile_transformer)
    type is(kbins_discretizer)
    type is(ordinal_encoder)
    type is(feature_agglomeration)
    type is(pca)
    type is(truncated_svd)
    type is(fast_ica)
    type is(kernel_pca)
    type is(incremental_pca)
    type is(nmf)
    type is(mini_batch_nmf)
    type is(sparse_pca)
    type is(mini_batch_sparse_pca)
    type is(variance_threshold)
    type is(select_from_model)
    class is(rfe)
    type is(sequential_feature_selector)
    type is(select_k_best)
    class is(generic_univariate_select)
    class is(dense_transformer)
      available=model%can_inverse()
    class default
      available=.false.
    end select
  end function
  recursive logical function pipeline_can_inverse(self) result(available)
    class(pipeline), intent(in) :: self
    integer :: i
    available=.false.
    if(.not.allocated(self%steps)) return
    if(size(self%steps)==0) return
    do i=1,size(self%steps)
      if(self%steps(i)%action=='passthrough') cycle
      if(.not.allocated(self%steps(i)%model)) return
      if(.not.inverse_supported(self%steps(i)%model)) return
    end do
    available=.true.
  end function
  recursive function inverse_model(model,x) result(z)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    select type(model)
    type is(function_transformer)
      z=model%inverse_transform(x)
    type is(simple_imputer)
      z=model%inverse_transform(x)
    type is(standard_scaler)
      z=model%inverse_transform(x)
    type is(minmax_scaler)
      z=model%inverse_transform(x)
    type is(maxabs_scaler)
      z=model%inverse_transform(x)
    type is(robust_scaler)
      z=model%inverse_transform(x)
    type is(power_transformer)
      z=model%inverse_transform(x)
    type is(quantile_transformer)
      z=model%inverse_transform(x)
    type is(kbins_discretizer)
      z=model%inverse_transform(x)
    type is(ordinal_encoder)
      z=model%inverse_transform(x)
    type is(feature_agglomeration)
      z=model%inverse_transform(x)
    type is(pca)
      z=model%inverse_transform(x)
    type is(truncated_svd)
      z=model%inverse_transform(x)
    type is(fast_ica)
      z=model%inverse_transform(x)
    type is(kernel_pca)
      z=model%inverse_transform(x)
    type is(incremental_pca)
      z=model%inverse_transform(x)
    type is(nmf)
      z=model%inverse_transform(x)
    type is(mini_batch_nmf)
      z=model%inverse_transform(x)
    type is(sparse_pca)
      z=model%inverse_transform(x)
    type is(mini_batch_sparse_pca)
      z=model%inverse_transform(x)
    type is(variance_threshold)
      z=model%inverse_transform(x)
    type is(select_from_model)
      z=model%inverse_transform(x)
    class is(rfe)
      z=model%inverse_transform(x)
    type is(sequential_feature_selector)
      z=model%inverse_transform(x)
    type is(select_k_best)
      z=model%inverse_transform(x)
    class is(generic_univariate_select)
      z=model%inverse_transform(x)
    class is(dense_transformer)
      z=model%inverse_data(x)
    class default
      call require(.false.,'Pipeline step has no inverse_transform')
    end select
  end function
  recursive function pipeline_inverse(self,x)result(z)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::input,result
    input%dense=x;result=self%inverse_storage(input)
    call require(allocated(result%dense),'Pipeline sparse inverse result requires inverse_transform_mixed')
    call move_alloc(result%dense,z)
  end function
  recursive function step_names(step,input) result(names)
    type(pipeline_step), intent(in) :: step
    type(feature_string), intent(in) :: input(:)
    type(feature_string), allocatable :: names(:)
    integer :: i,j,k
    character(:), allocatable :: suffix
    if(step%action=='passthrough') then
      names=input;return
    end if
    select type(model=>step%model)
    type is(tsne)
      call require(size(input)==model%n_features_in_,'t-SNE input feature name count mismatch')
      names=model%get_feature_names_out()
    type is(pipeline)
      names=model%get_feature_names_out(input)
    type is(select_from_model)
      names=model%get_feature_names_out(input)
    class is(rfe)
      names=pack(input,model%get_support())
    type is(sequential_feature_selector)
      names=pack(input,model%get_support())
    type is(select_k_best)
      names=pack(input,model%get_support())
    class is(generic_univariate_select)
      names=pack(input,model%get_support())
    type is(target_encoder)
      if(model%target_type_/='multiclass') then
        names=input
      else
        allocate(names(size(input)*size(model%classes_)));k=0
        do i=1,size(input)
          do j=1,size(model%classes_)
            if(step%integer_target_) then
              suffix=integer_text(int(model%classes_(j)))
            else
              suffix=real_text(model%classes_(j))
            end if
            k=k+1;names(k)%text=input(i)%text//'_'//suffix
          end do
        end do
      end if
    class default
      names=composition_names(model,input)
    end select
  end function
  recursive function pipeline_names(self,input_features) result(names)
    class(pipeline), intent(in) :: self
    type(feature_string), optional, intent(in) :: input_features(:)
    type(feature_string), allocatable :: names(:),next(:)
    integer :: i
    call require(self%is_fitted(),'Pipeline is not fitted')
    call require(names_supported(self),'Pipeline final estimator has no output feature names')
    names=input_names(self%n_features_in_,input_features,self%feature_names_in_)
    do i=1,size(self%steps)
      next=step_names(self%steps(i),names);call move_alloc(next,names)
    end do
  end function
  integer function named_step_index(self,name) result(found)
    class(pipeline), intent(in) :: self
    character(*), intent(in) :: name
    integer :: i
    found=0
    if(.not.allocated(self%steps)) return
    do i=1,size(self%steps)
      if(.not.allocated(self%steps(i)%name)) cycle
      if(same_name(self%steps(i)%name,name)) found=i
    end do
  end function
  function pipeline_slice(self,first,last) result(selected)
    class(pipeline), intent(in) :: self
    integer, intent(in) :: first,last
    type(pipeline) :: selected
    call require(allocated(self%steps),'Pipeline steps are unallocated')
    call require(first>=1.and.last>=first.and.last<=size(self%steps),'Pipeline slice indices out of bounds')
    selected%steps=self%steps(first:last);selected%fitted_=self%fitted_
    selected%n_features_in_=self%steps(first)%input_width_
    if(allocated(self%steps(first)%input_names_)) selected%feature_names_in_=self%steps(first)%input_names_
    selected%n_features_out_=self%steps(last)%output_width_
    selected%target_rank_=self%target_rank_
    if(selected%steps(size(selected%steps))%action=='model') then
      selected%estimator_kind_=estimator_kind(selected%steps(size(selected%steps))%model)
    end if
    if(selected%estimator_kind_==1.and.allocated(self%classes_)) selected%classes_=self%classes_
    if(selected%estimator_kind_==1.and.allocated(self%classes_multi_))selected%classes_multi_=self%classes_multi_
  end function
  recursive logical function pipeline_is_fitted(self) result(ok)
    class(pipeline), intent(in) :: self
    integer::i
    ok=self%fitted_
    if(.not.allocated(self%steps))return
    do i=size(self%steps),1,-1
      if(self%steps(i)%action=='passthrough')cycle
      if(.not.allocated(self%steps(i)%model))return
      select type(model=>self%steps(i)%model)
      type is(frozen_estimator);ok=model%is_fitted()
      type is(pipeline);ok=model%is_fitted()
      end select
      return
    end do
  end function
  recursive logical function pipeline_can_transform(self) result(ok)
    class(pipeline), intent(in) :: self
    ok=transform_supported(self)
  end function
  recursive integer function pipeline_kind(self) result(kind)
    class(pipeline), intent(in) :: self
    kind=estimator_kind(self)
  end function
  recursive integer function pipeline_features(self) result(n)
    class(pipeline), intent(in) :: self
    n=self%n_features_in_
    if(.not.allocated(self%steps))return
    if(size(self%steps)==0)return
    if(self%steps(1)%action/='model'.or..not.allocated(self%steps(1)%model))return
    select type(model=>self%steps(1)%model)
    type is(frozen_estimator);n=model%bridge_features()
    type is(pipeline);n=model%bridge_features()
    end select
  end function
  recursive function pipeline_classes(self) result(values)
    class(pipeline), intent(in) :: self
    integer, allocatable :: values(:)
    type(matrix_prediction)::metadata
    call require(self%is_fitted(),'Pipeline is not fitted')
    call require(allocated(self%classes_),'Pipeline is not a classifier')
    select type(model=>self%steps(size(self%steps))%model)
    class is(rfe);values=recursive_classes(model)
    type is(frozen_estimator);values=model%get_classes()
    type is(pipeline);values=model%bridge_classes()
    class default
      metadata=classifier_metadata(model)
      call require(allocated(metadata%array_classes),'Pipeline class metadata is a list; use classes_multi_')
      values=metadata%array_classes
    end select
  end function
  recursive logical function pipeline_supports(self,name) result(ok)
    class(pipeline), intent(in) :: self
    character(*), intent(in) :: name
    integer :: n,kind
    ok=.false.;if(.not.allocated(self%steps)) return
    n=size(self%steps);if(n==0) return
    select case(name)
    case('outlier_score')
      if(self%steps(n)%action=='model'.and.allocated(self%steps(n)%model))ok=outlier_score_supported(self%steps(n)%model)
    case('outlier')
      if(self%steps(n)%action=='model'.and.allocated(self%steps(n)%model))ok=outlier_supported(self%steps(n)%model)
    case('fit');ok=.true.
    case('fit_regression');ok=estimator_kind(self)==2
    case('fit_classification','fit_classification_matrix');ok=estimator_kind(self)==1
    case('get_feature_names_out');ok=.true.
    case('transform');ok=transform_supported(self)
    case('fit_transform');ok=fit_transform_supported(self)
    case('inverse_transform');ok=self%can_inverse()
    case('component_predict','fit_predict')
      if(self%steps(n)%action/='model')return
      if(.not.allocated(self%steps(n)%model))return
      if(name=='component_predict')then
        ok=component_predictor_supported(self%steps(n)%model)
      else
        select type(model=>self%steps(n)%model)
        type is(pipeline);ok=model%bridge_supports('fit_predict')
        type is(birch);ok=.true.
        class default;ok=mixture_supported(model).or.kmeans_supported(model).or.transductive_supported(model).or.outlier_method_supported(model,'fit_predict')
        end select
      end if
    case('predict');ok=estimator_kind(self)>0.or.self%bridge_supports('component_predict')
    case('score','score_unsupervised','score_samples')
      if(name=='score')ok=estimator_kind(self)>0.or.outlier_score_supported(self)
      if(self%steps(n)%action/='model')return
      if(.not.allocated(self%steps(n)%model))return
      if(name=='score_samples')then
        ok=score_samples_supported(self%steps(n)%model)
      else
        ok=ok.or.unsupervised_score_supported(self%steps(n)%model)
      end if
    case('predict_proba','predict_log_proba','decision_function')
      if(self%steps(n)%action/='model') return
      if(.not.allocated(self%steps(n)%model)) return
      select type(model=>self%steps(n)%model)
      class is(rfe);ok=recursive_method(model,name)
      type is(pipeline);ok=model%bridge_supports(name)
      type is(frozen_estimator);ok=model%has_method(name)
      type is(gaussian_mixture);ok=name=='predict_proba'
      type is(bayesian_gaussian_mixture);ok=name=='predict_proba'
      type is(kneighbors_classifier);ok=name=='predict_proba'
      class default
        if(outlier_leaf(model))then
          ok=name=='decision_function'.and.outlier_method_supported(model,name);return
        end if
        ok=matrix_classifier_method(model,name)
      end select
    end select
  end function
  recursive function pipeline_log_proba(self,x)result(values)
    class(pipeline),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('predict_log_proba'),'Pipeline final estimator has no predict_log_proba')
    response=response_storage_core(self,input,'predict_log_proba')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function

  recursive integer function pipeline_prediction_rank(self)result(rank)
    class(pipeline),intent(in)::self
    integer::n
    rank=self%target_rank_
    if(.not.allocated(self%steps))return
    n=size(self%steps);if(n==0)return
    if(.not.allocated(self%steps(n)%model))return
    select type(model=>self%steps(n)%model)
    class is(decision_tree_regressor)
      rank=1;if(model%n_outputs_>1)rank=2
    class default
      rank=regressor_prediction_rank(model)
    end select
  end function
  recursive integer function pipeline_target_rank(self)result(rank)
    class(pipeline),intent(in)::self
    integer::n
    rank=self%target_rank_
    if(.not.allocated(self%steps))return
    n=size(self%steps);if(n==0)return
    if(.not.allocated(self%steps(n)%model))return
    select type(model=>self%steps(n)%model)
    type is(frozen_estimator);rank=model%bridge_target_rank()
    end select
  end function
  recursive function pipeline_metadata(self)result(response)
    class(pipeline),intent(in)::self
    type(matrix_prediction)::response
    call require(self%is_fitted(),'Pipeline is not fitted')
    response%vector_response=self%bridge_target_rank()/=2
    if(allocated(self%classes_))response%array_classes=self%classes_
    if(allocated(self%classes_multi_))response%classes=self%classes_multi_
  end function
  recursive function pipeline_bridge_response_readonly(self,x,method)result(response)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    if(self%bridge_kind()==1.or.component_predictor_supported(self))then
      response=response_storage_core(self,x,method)
    else
      call require(method=='predict'.and.self%bridge_supports(method),'Pipeline has no requested regression response')
      response=self%bridge_metadata();response%values=predict_matrix_storage_core(self,x)
    end if
  end function
  recursive function pipeline_bridge_response_mutable(self,x,method)result(response)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    if(self%bridge_kind()==1.or.component_predictor_supported(self))then
      response=response_storage_core_mutable(self,x,method)
    else
      call require(method=='predict'.and.self%bridge_supports(method),'Pipeline has no requested regression response')
      response=self%bridge_metadata();response%values=predict_matrix_storage_core_mutable(self,x)
    end if
  end function
  recursive real(dp)function pipeline_bridge_score_readonly(self,x,y,sample_weight,vector_target)result(value)
    class(pipeline),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::y(:,:),sample_weight(:)
    logical,optional,intent(in)::vector_target
    logical::vector
    if(.not.present(y))then
      value=self%bridge_weighted_score_storage(x,sample_weight);return
    end if
    vector=.false.;if(present(vector_target))vector=vector_target
    if(vector)then
      call require(size(y,2)==1,'vector score bridge requires one target column')
      value=score_storage_core(self,x,y(:,1),sample_weight)
    else
      value=score_matrix_storage_core(self,x,y,sample_weight)
    end if
  end function
  recursive real(dp)function pipeline_bridge_score_mutable(self,x,y,sample_weight,vector_target)result(value)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::y(:,:),sample_weight(:)
    logical,optional,intent(in)::vector_target
    logical::vector
    if(.not.present(y))then
      value=score_unsupervised_storage_mutable(self,x,sample_weight);return
    end if
    vector=.false.;if(present(vector_target))vector=vector_target
    if(vector)then
      call require(size(y,2)==1,'vector score bridge requires one target column')
      value=score_storage_core_mutable(self,x,y(:,1),sample_weight)
    else
      value=score_matrix_storage_core_mutable(self,x,y,sample_weight)
    end if
  end function
  ! Mutable counterparts keep learned branch/RNG ownership during evaluation.
  recursive function map_step_storage_mutable(model,x)result(z)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    if(allocated(x%dense))then
      select type(model)
      type is(select_from_model)
        z%dense=model%transform(x%dense)
      class is(rfe)
        z=recursive_map_input(model,x)
      type is(sequential_feature_selector)
        z%dense=model%transform(x%dense)
      type is(select_k_best)
        z%dense=model%transform(x%dense)
      class is(generic_univariate_select)
        z%dense=model%transform(x%dense)
      type is(target_encoder)
        z%dense=model%transform(x%dense)
      class default
        z=mutable_transform_model(model,x)
      end select
    else
      select type(model)
      type is(select_from_model)
        z%sparse=model%transform(x%sparse)
      class is(rfe)
        z=recursive_map_input(model,x)
      type is(sequential_feature_selector)
        z%sparse=model%transform(x%sparse)
      type is(select_k_best)
        z%sparse=model%transform(x%sparse)
      class is(generic_univariate_select)
        z%sparse=model%transform(x%sparse)
      class default
        z=mutable_transform_model(model,x)
      end select
    end if
  end function
  recursive subroutine pipeline_predict_distribution(self,x,mean,std)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable,intent(out)::mean(:),std(:)
    type(composition_matrix)::z
    integer::n
    z=through_storage_mutable(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no predict return_std')
    call regressor_predict_distribution(self%steps(n)%model,z,mean,std)
  end subroutine
  recursive function through_storage_mutable(self,x,include_final)result(z)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    logical,intent(in)::include_final
    type(composition_matrix)::z,next
    integer::i,last
    call require(self%is_fitted(),'Pipeline is not fitted')
    call require(allocated(self%steps),'Pipeline steps are unallocated')
    call require(size(self%steps)>0,'Pipeline requires at least one step')
    last=size(self%steps);if(.not.include_final)last=last-1
    z=x
    do i=1,last
      if(self%steps(i)%action=='passthrough')cycle
      next=map_step_storage_mutable(self%steps(i)%model,z);call move_composition(next,z)
    end do
  end function
  recursive function pipeline_map_storage_mutable(self,x)result(z)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    call require(transform_supported(self),'Pipeline final estimator has no transform')
    z=through_storage_mutable(self,x,.true.)
  end function
  recursive function predict_storage_core_mutable(self,x)result(y)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::y(:)
    type(composition_matrix)::z
    integer::n
    z=through_storage_mutable(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no predict')
    call require(estimator_kind(self%steps(n)%model)==2.or.component_predictor_supported(self%steps(n)%model),'Pipeline vector predict requires a regressor')
    y=regression_storage_mutable(self%steps(n)%model,z)
  end function
  recursive function predict_matrix_storage_core_mutable(self,x)result(y)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::y(:,:),vector(:)
    type(composition_matrix)::z
    type(matrix_prediction)::response
    integer::n
    z=through_storage_mutable(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no predict')
    select type(model=>self%steps(n)%model)
    type is(pipeline)
      y=predict_matrix_storage_core_mutable(model,z)
    class is(rfe)
      y=recursive_matrix_predict_input(model,z)
    type is(frozen_estimator)
      response=model%bridge_response_mutable(z,'predict');y=response%values
    type is(transformed_target_regressor)
      if(allocated(z%dense))then
        y=model%predict_matrix_mutable(z%dense)
      else
        y=model%predict_matrix_mutable(z%sparse)
      end if
    class default
      if(estimator_kind(model)==1)then
        response=class_response_storage_mutable(model,z,'predict');y=response%values
      else if(matrix_regressor_supported(model))then
        if(allocated(z%dense))then
          y=predict_matrix_regressor(model,z%dense)
        else
          y=predict_matrix_regressor(model,z%sparse)
        end if
      else
        vector=regression_storage_mutable(model,z);y=reshape(vector,[size(vector),1])
      end if
    end select
  end function
  recursive function response_storage_core_mutable(self,x,method)result(response)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    type(composition_matrix)::z
    integer::n
    z=through_storage_mutable(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no response')
    call require(estimator_kind(self%steps(n)%model)==1.or.component_predictor_supported(self%steps(n)%model),'Pipeline classification response requires a classifier')
    response=class_response_storage_mutable(self%steps(n)%model,z,method)
  end function
  recursive real(dp)function score_storage_core_mutable(self,x,y,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::z
    type(matrix_prediction)::response
    integer,allocatable::target(:),predicted(:)
    integer::n
    call require(.not.outlier_supported(self).or.outlier_score_supported(self),'outlier pipeline has no default score')
    if(unsupervised_score_supported(self))then
      value=score_unsupervised_storage_mutable(self,x,sample_weight);return
    end if
    z=through_storage_mutable(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no score')
    if(outlier_score_supported(self%steps(n)%model))then
      response=class_response_storage_mutable(self%steps(n)%model,z,'predict')
      value=accuracy_score(y,response%values,sample_weight=sample_weight);return
    end if
    select type(model=>self%steps(n)%model)
    class is(rfe)
      value=recursive_score_input(model,z,y,sample_weight);return
    end select
    select case(estimator_kind(self%steps(n)%model))
    case(1)
      target=integer_labels(y);response=class_response_storage_mutable(self%steps(n)%model,z,'predict')
      call require(size(response%values,2)==1,'Pipeline vector labels require one output; use score with matrix targets')
      predicted=int(response%values(:,1));call require(size(predicted)==size(target),'Pipeline score target length mismatch')
      call score_weights(sample_weight,size(target),'Pipeline');value=ieee_mean(merge(1._dp,0._dp,predicted==target),sample_weight)
    case(2)
      select type(model=>self%steps(n)%model)
      type is(pipeline);value=score_storage_core_mutable(model,z,y,sample_weight)
      type is(transformed_target_regressor)
        if(allocated(z%dense))then
          value=model%score_mutable(z%dense,y,sample_weight)
        else
          value=model%score_mutable(z%sparse,y,sample_weight)
        end if
      type is(frozen_estimator);value=model%bridge_score_mutable(z,reshape(y,[size(y),1]),sample_weight,.true.)
      class is(tweedie_regressor)
        if(allocated(z%dense))then
          value=model%score(z%dense,y,sample_weight)
        else
          value=model%score(z%sparse,y,sample_weight)
        end if
      class default
        if(allocated(z%dense))then
          value=regression_model_score(model,z%dense,y,sample_weight)
        else
          value=regression_score(y,regression_storage_mutable(model,z),sample_weight,'Pipeline')
        end if
      end select
    case default;call require(.false.,'Pipeline final transformer has no score')
    end select
  end function
  recursive real(dp)function score_matrix_storage_core_mutable(self,x,y,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::z
    type(matrix_prediction)::response
    integer,allocatable::observed(:,:)
    integer::n
    call require(.not.outlier_supported(self).or.outlier_score_supported(self),'outlier pipeline has no default score')
    if(unsupervised_score_supported(self))then
      value=score_unsupervised_storage_mutable(self,x,sample_weight);return
    end if
    z=through_storage_mutable(self,x,.false.);n=size(self%steps)
    call require(self%steps(n)%action=='model','Pipeline final passthrough has no score')
    if(outlier_score_supported(self%steps(n)%model))then
      response=class_response_storage_mutable(self%steps(n)%model,z,'predict')
      value=accuracy_score(y,response%values,sample_weight=sample_weight);return
    end if
    select type(model=>self%steps(n)%model)
    class is(tweedie_regressor)
      call require(.false.,'Tweedie score requires a one-dimensional target')
    type is(pipeline);value=score_matrix_storage_core_mutable(model,z,y,sample_weight)
    class is(rfe);value=recursive_matrix_score_input(model,z,y,sample_weight)
    type is(frozen_estimator)
      value=model%bridge_score_mutable(z,y,sample_weight,.false.)
    type is(transformed_target_regressor)
      if(allocated(z%dense))then
        value=model%score_mutable(z%dense,y,sample_weight)
      else
        value=model%score_mutable(z%sparse,y,sample_weight)
      end if
    class default
      if(estimator_kind(model)==1)then
        observed=classifier_integer_labels(y);response=class_response_storage_mutable(model,z,'predict')
        value=accuracy_score(observed,int(response%values),sample_weight=sample_weight)
      else if(allocated(z%dense))then
        value=score_matrix_regressor(model,z%dense,y,sample_weight)
      else
        value=score_matrix_regressor(model,z%sparse,y,sample_weight)
      end if
    end select
  end function
  recursive real(dp)function score_unsupervised_storage_mutable(self,x,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::z
    integer::n
    call require(self%bridge_supports('score_unsupervised'),'Pipeline final estimator has no target-free score')
    z=through_storage_mutable(self,x,.false.);n=size(self%steps)
    select type(model=>self%steps(n)%model)
    type is(pipeline);value=score_unsupervised_storage_mutable(model,z,sample_weight)
    type is(frozen_estimator);value=model%bridge_score_mutable(z,sample_weight=sample_weight)
    class default;value=model_unsupervised_score(model,z,sample_weight)
    end select
  end function
  recursive function score_samples_storage_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    real(dp),allocatable::values(:)
    integer::n
    call require(self%bridge_supports('score_samples'),'Pipeline final estimator has no score_samples')
    z=through_storage_mutable(self,x,.false.);n=size(self%steps)
    select type(model=>self%steps(n)%model)
    type is(pipeline);values=score_samples_storage_mutable(model,z)
    type is(frozen_estimator);values=model%bridge_samples_mutable(z)
    class default;values=model_score_samples(model,z)
    end select
  end function
  recursive function pipeline_component_labels_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(composition_matrix),intent(in)::x
    integer,allocatable::values(:)
    type(matrix_prediction)::response
    call require(self%bridge_supports('component_predict'),'Pipeline has no component response')
    response=response_storage_core_mutable(self,x,'predict');values=int(response%values(:,1))
  end function
  recursive function pipeline_predict_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%dense=x
    values=predict_storage_core_mutable(self,input)
  end function
  recursive function pipeline_predict_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%sparse=x
    values=predict_storage_core_mutable(self,input)
  end function
  recursive function pipeline_predict_matrix_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    input%dense=x
    values=predict_matrix_storage_core_mutable(self,input)
  end function
  recursive function pipeline_predict_matrix_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    input%sparse=x
    values=predict_matrix_storage_core_mutable(self,input)
  end function
  recursive function pipeline_response_matrix_mutable(self,x,method)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::method
    type(matrix_prediction)::values
    type(composition_matrix)::input
    input%dense=x
    values=response_storage_core_mutable(self,input,method)
  end function
  recursive function pipeline_response_matrix_csr_mutable(self,x,method)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::values
    type(composition_matrix)::input
    input%sparse=x
    values=response_storage_core_mutable(self,input,method)
  end function
  recursive function pipeline_class_matrix_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    response=response_storage_core_mutable(self,input,'predict')
    values=int(response%values)
  end function
  recursive function pipeline_class_matrix_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    response=response_storage_core_mutable(self,input,'predict')
    values=int(response%values)
  end function
  recursive function pipeline_labels_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    response=response_storage_core_mutable(self,input,'predict')
    call require(size(response%values,2)==1,'Pipeline vector labels require one output; use predict_class_matrix')
    values=int(response%values(:,1))
  end function
  recursive function pipeline_labels_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    response=response_storage_core_mutable(self,input,'predict')
    call require(size(response%values,2)==1,'Pipeline vector labels require one output; use predict_class_matrix')
    values=int(response%values(:,1))
  end function
  recursive function pipeline_proba_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('predict_proba'),'Pipeline final estimator has no predict_proba')
    response=response_storage_core_mutable(self,input,'predict_proba')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_proba_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('predict_proba'),'Pipeline final estimator has no predict_proba')
    response=response_storage_core_mutable(self,input,'predict_proba')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_log_proba_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('predict_log_proba'),'Pipeline final estimator has no predict_log_proba')
    response=response_storage_core_mutable(self,input,'predict_log_proba')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_log_proba_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('predict_log_proba'),'Pipeline final estimator has no predict_log_proba')
    response=response_storage_core_mutable(self,input,'predict_log_proba')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_decisions_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('decision_function'),'Pipeline final estimator has no decision_function')
    response=response_storage_core_mutable(self,input,'decision_function')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_decisions_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('decision_function'),'Pipeline final estimator has no decision_function')
    response=response_storage_core_mutable(self,input,'decision_function')
    call require(allocated(response%values),'Pipeline probability response is a list; use multioutput methods')
    values=response%values
  end function
  recursive function pipeline_proba_multi_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('predict_proba'),'Pipeline final estimator has no predict_proba')
    response=response_storage_core_mutable(self,input,'predict_proba')
    call require(allocated(response%outputs),'Pipeline probability response is an array')
    values=response%outputs
  end function
  recursive function pipeline_proba_multi_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('predict_proba'),'Pipeline final estimator has no predict_proba')
    response=response_storage_core_mutable(self,input,'predict_proba')
    call require(allocated(response%outputs),'Pipeline probability response is an array')
    values=response%outputs
  end function
  recursive function pipeline_log_proba_multi_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%dense=x
    call require(self%bridge_supports('predict_log_proba'),'Pipeline final estimator has no predict_log_proba')
    response=response_storage_core_mutable(self,input,'predict_log_proba')
    call require(allocated(response%outputs),'Pipeline probability response is an array')
    values=response%outputs
  end function
  recursive function pipeline_log_proba_multi_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(multioutput_probability),allocatable::values(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    input%sparse=x
    call require(self%bridge_supports('predict_log_proba'),'Pipeline final estimator has no predict_log_proba')
    response=response_storage_core_mutable(self,input,'predict_log_proba')
    call require(allocated(response%outputs),'Pipeline probability response is an array')
    values=response%outputs
  end function
  recursive real(dp) function score_real_mutable(self,x,y,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x;value=score_storage_core_mutable(self,input,y,sample_weight)
  end function
  recursive real(dp) function score_integer_mutable(self,x,y,sample_weight) result(value)
    class(pipeline), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    value=score_real_mutable(self,x,real(y,dp),sample_weight)
  end function
  recursive real(dp) function score_matrix_mutable(self,x,y,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x;value=score_matrix_storage_core_mutable(self,input,y,sample_weight)
  end function
  recursive real(dp) function score_integer_matrix_mutable(self,x,y,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score_mutable(x,real(y,dp),sample_weight)
  end function
  recursive real(dp) function score_csr_real_mutable(self,x,y,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=score_storage_core_mutable(self,input,y,sample_weight)
  end function
  recursive real(dp) function score_csr_integer_mutable(self,x,y,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=score_storage_core_mutable(self,input,real(y,dp),sample_weight)
  end function
  recursive real(dp) function score_csr_matrix_mutable(self,x,y,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=score_matrix_storage_core_mutable(self,input,y,sample_weight)
  end function
  recursive real(dp) function score_csr_integer_matrix_mutable(self,x,y,sample_weight)result(value)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x;value=score_matrix_storage_core_mutable(self,input,real(y,dp),sample_weight)
  end function
  recursive real(dp)function score_without_target_mutable(self,x)result(value)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input
    input%dense=x;value=score_unsupervised_storage_mutable(self,input)
  end function
  recursive real(dp)function score_csr_without_target_mutable(self,x)result(value)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input
    input%sparse=x;value=score_unsupervised_storage_mutable(self,input)
  end function
  recursive function pipeline_score_samples_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%dense=x;values=score_samples_storage_mutable(self,input)
  end function
  recursive function pipeline_score_samples_csr_mutable(self,x)result(values)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    input%sparse=x;values=score_samples_storage_mutable(self,input)
  end function
  recursive function mixed_map_dense_mutable(self,x)result(z)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input,z
    input%dense=x;z=self%map_storage_mutable(input)
  end function
  recursive function mixed_map_csr_mutable(self,x)result(z)
    class(pipeline),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(composition_matrix)::input,z
    input%sparse=x;z=self%map_storage_mutable(input)
  end function
  recursive function regression_storage_mutable(model,x)result(values)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    if(outlier_leaf(model))then
      values=outlier_response_mutable(model,x,'predict');return
    end if
    select type(model)
    type is(pipeline);values=predict_storage_core_mutable(model,x)
    type is(transformed_target_regressor)
      if(allocated(x%dense))then
        values=model%predict_mutable(x%dense)
      else
        values=model%predict_mutable(x%sparse)
      end if
    type is(frozen_estimator)
      block
        type(matrix_prediction)::response
        response=model%bridge_response_mutable(x,'predict')
        call require(size(response%values,2)==1,'Pipeline vector prediction requires one output; use predict_matrix')
        values=response%values(:,1)
      end block
    class default;values=regression_storage(model,x)
    end select
  end function
  recursive function class_response_storage_mutable(model,x,method)result(response)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    if(outlier_leaf(model))then
      response%values=reshape(outlier_response_mutable(model,x,method),[x%n_rows(),1]);response%vector_response=.true.;return
    end if
    select type(model)
    type is(pipeline);response=response_storage_core_mutable(model,x,method)
    type is(frozen_estimator);response=model%bridge_response_mutable(x,method)
    class default;response=class_response_storage(model,x,method)
    end select
  end function
  recursive function pipeline_transform_mutable(self,x)result(z)
    class(pipeline),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::input,output
    input%dense=x;output=self%map_storage_mutable(input)
    call require(allocated(output%dense),'mutable CSR output requires transform_mixed_mutable')
    call move_alloc(output%dense,z)
  end function
end module
