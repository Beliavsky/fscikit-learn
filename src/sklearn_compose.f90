! TransformedTargetRegressor: sklearn 1.6.1 compose/_target.py (BSD-3-Clause).
! See THIRD_PARTY_NOTICES.md. Native clone/storage adapters are original MIT code.
module sklearn_compose
  use sklearn_model_selection_features,only:select_from_model,selector_importance_scores
  use sklearn_recursive_bases,only:recursive_importances,recursive_importance_callback
  use sklearn_feature_extraction,only:feature_string
  use sklearn_transductive_composition,only:reset_transductive_fit
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_classic_gradient_boosting,only:reset_boosting_fit
  use sklearn_bagging,only:bagging_regressor
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_svm_clone,only:reset_svm_regression_clone
  use sklearn_feature_composition, only: column_transformer,transformer_branch,column_selector,feature_name_formatter
  use sklearn_kmeans_search,only:reset_kmeans_fit
  use sklearn_common, only: dp,require,check_x,check_xy
  use sklearn_sparse,only:csr_matrix
  use sklearn_sparse_base_dispatch,only:sparse_train_regressor,sparse_regression
  use sklearn_matrix_regression,only:matrix_regressor_supported,matrix_regressor_requires_matrix, &
    fit_matrix_regressor,predict_matrix_regressor,reset_matrix_regressor_clone
  use sklearn_function_transformer, only: function_transformer,matrix_function,matrices_close
  use sklearn_preprocessing, only: standard_scaler,minmax_scaler,maxabs_scaler,robust_scaler
  use sklearn_power_transform, only: power_transformer
  use sklearn_quantile_transform, only: quantile_transformer
  use sklearn_linear_model, only: linear_regression,ridge,elastic_net,lasso
  use sklearn_neighbors, only: kneighbors_regressor,radius_neighbors_regressor
  use sklearn_kernel_ridge, only: kernel_ridge
  use sklearn_dummy, only: dummy_regressor
  use sklearn_base_dispatch, only: base_supported,train_regressor,regression
  use sklearn_composite_scores, only: regression_score
  use sklearn_ieee_math, only: ieee_mean
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sklearn_neural_network,only:mlp_regressor
  use sklearn_gaussian_process,only:gaussian_process_regressor
  use sklearn_ensemble,only:random_forest_regressor,reset_forest_fit
  use sklearn_mlp_adapters,only:reset_mlp_fit
  implicit none
  private
  public :: column_transformer,transformer_branch,column_selector,feature_name_formatter
  public :: transformed_target_regressor,target_regressor_slot,target_regressor_bundle,reset_target_clone
  type :: target_regressor_slot
    class(*), allocatable :: model_
  end type
  type :: target_regressor_bundle
    type(target_regressor_slot), allocatable :: estimators_(:)
  end type
  type,extends(dense_transformer) :: transformed_target_regressor
    class(*), allocatable :: regressor,transformer,regressor_,transformer_
    procedure(matrix_function), pointer, nopass :: func=>null(),inverse_func=>null()
    logical :: check_inverse=.true.,inverse_checked_=.false.,inverse_consistent_=.true.
    integer :: training_dim_=0,n_outputs_=0,n_transformed_outputs_=0,n_features_in_=0
  contains
    procedure::fit_data=>target_no_fit_data
    procedure::map_data=>target_no_map
    procedure::feature_names=>target_no_names
    procedure::can_transform=>target_no_transform
    procedure::is_fitted=>target_is_fitted
    procedure::bridge_kind=>target_kind
    procedure::bridge_predict=>target_predict
    procedure::bridge_matrix=>target_predict_matrix
    procedure::bridge_score_real=>score_vector
    procedure::bridge_score_matrix=>score_matrix
    procedure::bridge_features=>target_features
    procedure::bridge_supports=>target_supports
    procedure::bridge_reset=>target_reset_bridge
    procedure::bridge_fit_regression=>target_fit_bridge
    procedure::bridge_response_readonly=>target_response_readonly
    procedure::bridge_importances=>target_importances
    procedure::bridge_response_mutable=>target_response_mutable
    procedure::bridge_score_readonly=>target_score_storage_readonly
    procedure::bridge_score_mutable=>target_score_storage_mutable
    procedure::bridge_metadata=>target_metadata
    procedure::bridge_target_rank=>target_rank
    procedure,private::target_vector_dense_mutable,target_vector_csr_mutable
    generic::predict_mutable=>target_vector_dense_mutable,target_vector_csr_mutable
    procedure,private::target_matrix_dense_mutable,target_matrix_csr_mutable
    generic::predict_matrix_mutable=>target_matrix_dense_mutable,target_matrix_csr_mutable
    procedure,private::target_transformed_dense_mutable,target_transformed_csr_mutable
    generic::transformed_predict_mutable=>target_transformed_dense_mutable,target_transformed_csr_mutable
    procedure,private::target_score_dense_vector_mutable,target_score_dense_matrix_mutable,target_score_csr_vector_mutable,target_score_csr_matrix_mutable
    generic::score_mutable=>target_score_dense_vector_mutable,target_score_dense_matrix_mutable,target_score_csr_vector_mutable,target_score_csr_matrix_mutable
    procedure, private :: fit_vector,fit_matrix,score_vector,score_matrix
    procedure,private::fit_csr_vector,fit_csr_matrix,score_csr_vector,score_csr_matrix
    generic :: fit=>fit_vector,fit_matrix,fit_csr_vector,fit_csr_matrix
    generic :: score=>score_vector,score_matrix,score_csr_vector,score_csr_matrix
    procedure,private::target_predict,target_predict_csr,target_predict_matrix,target_predict_matrix_csr
    procedure,private::target_transformed_predict,target_transformed_predict_csr
    generic::predict=>target_predict,target_predict_csr
    generic::predict_matrix=>target_predict_matrix,target_predict_matrix_csr
    generic::transformed_predict=>target_transformed_predict,target_transformed_predict_csr
  end type
contains
  recursive subroutine target_no_fit_data(self,x,feature_names)
    class(transformed_target_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    call require(.false.,'TransformedTargetRegressor fit requires supervised targets')
  end subroutine
  recursive function target_no_map(self,x)result(z)
    class(transformed_target_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    call require(.false.,'TransformedTargetRegressor has no transform method')
  end function
  recursive function target_no_names(self,input_features)result(names)
    class(transformed_target_regressor),intent(in)::self
    type(feature_string),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:)
    call require(.false.,'TransformedTargetRegressor has no get_feature_names_out method')
  end function
  recursive logical function target_no_transform(self)result(ok)
    class(transformed_target_regressor),intent(in)::self
    ok=.false.
  end function
  recursive logical function target_is_fitted(self)result(ok)
    class(transformed_target_regressor),intent(in)::self
    ok=allocated(self%regressor_).and.allocated(self%transformer_)
  end function
  recursive integer function target_kind(self)result(kind)
    class(transformed_target_regressor),intent(in)::self
    kind=2
  end function
  recursive integer function target_features(self)result(width)
    class(transformed_target_regressor),intent(in)::self
    width=self%n_features_in_
  end function
  recursive logical function target_supports(self,name)result(ok)
    class(transformed_target_regressor),intent(in)::self
    character(*),intent(in)::name
    ok=any(name==[character(24)::'fit','fit_regression','predict','score'])
  end function
  recursive subroutine target_reset_bridge(self)
    class(transformed_target_regressor),intent(inout)::self
    if(allocated(self%regressor_))deallocate(self%regressor_)
    if(allocated(self%transformer_))deallocate(self%transformer_)
    self%training_dim_=0;self%n_outputs_=0;self%n_transformed_outputs_=0;self%n_features_in_=0
    self%inverse_checked_=.false.;self%inverse_consistent_=.true.
    if(allocated(self%regressor))call reset_target_clone(self%regressor)
  end subroutine
  recursive subroutine target_fit_bridge(self,x,y,vector_target,sample_weight)
    class(transformed_target_regressor),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::vector_target
    real(dp),optional,intent(in)::sample_weight(:)
    if(vector_target)call require(size(y,2)==1,'TransformedTargetRegressor vector bridge requires one target')
    if(allocated(x%dense))then
      if(vector_target)then
        call self%fit(x%dense,y(:,1),sample_weight)
      else
        call self%fit(x%dense,y,sample_weight)
      endif
    else
      if(vector_target)then
        call self%fit(x%sparse,y(:,1),sample_weight)
      else
        call self%fit(x%sparse,y,sample_weight)
      endif
    endif
  end subroutine
  recursive function target_response_readonly(self,x,method)result(response)
    class(transformed_target_regressor),intent(in)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    call require(method=='predict','TransformedTargetRegressor has no requested response method')
    response=self%bridge_metadata()
    if(allocated(x%dense))then
      response%values=self%predict_matrix(x%dense)
    else
      response%values=self%predict_matrix(x%sparse)
    endif
  end function
  recursive function target_importances(self,path,norm_order,square)result(scores)
    class(transformed_target_regressor),intent(in)::self
    character(*),intent(in)::path
    real(dp),intent(in)::norm_order
    logical,optional,intent(in)::square
    real(dp),allocatable::scores(:)
    type(select_from_model)::delegate
    procedure(recursive_importance_callback),pointer::callback
    character(:),allocatable::tail
    call require(self%is_fitted(),'TransformedTargetRegressor importance estimator is not fitted')
    call require(index(path,'regressor_.')==1,'TransformedTargetRegressor importance getter requires regressor_.<attribute>')
    tail=path(len('regressor_.')+1:)
    call require(len_trim(tail)>0,'TransformedTargetRegressor importance path has no attribute')
    call require(tail/='auto'.and.tail/='callback','TransformedTargetRegressor path requires a learned attribute')
    if(present(square))then
      if(square)then
        nullify(callback);scores=recursive_importances(self%regressor_,tail,callback);return
      endif
    endif
    delegate%importance_getter=tail;delegate%norm_order=norm_order
    scores=selector_importance_scores(delegate,self%regressor_)
  end function
  recursive integer function target_rank(self)result(rank)
    class(transformed_target_regressor),intent(in)::self
    rank=self%training_dim_
  end function
  recursive function target_metadata(self)result(response)
    class(transformed_target_regressor),intent(in)::self
    type(matrix_prediction)::response
    call require(allocated(self%regressor_).and.allocated(self%transformer_),'TransformedTargetRegressor is not fitted')
    response%vector_response=self%training_dim_/=2
  end function
  recursive function mutable_target_base(model,x)result(values)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:),vector(:)
    type(matrix_prediction)::response
    integer::j
    select type(model)
    type is(transformed_target_regressor);values=target_prediction_storage_mutable(model,x)
    class is(dense_transformer)
      response=model%bridge_response_mutable(x,'predict')
      call require(allocated(response%values),'target regressor prediction must be an array')
      values=response%values
    type is(target_regressor_bundle)
      allocate(values(x%n_rows(),size(model%estimators_)))
      do j=1,size(model%estimators_)
        block
          real(dp),allocatable::column(:,:)
          column=mutable_target_base(model%estimators_(j)%model_,x)
          call require(size(column,2)==1,'independent target regressor must return one output')
          values(:,j)=column(:,1)
        end block
      end do
    class default
      if(matrix_regressor_supported(model))then
        if(allocated(x%dense))then
          values=predict_matrix_regressor(model,x%dense)
        else
          values=predict_matrix_regressor(model,x%sparse)
        end if
      else
        if(allocated(x%dense))then
          vector=regression(model,x%dense)
        else
          vector=sparse_regression(model,x%sparse)
        end if
        values=reshape(vector,[size(vector),1])
      end if
    end select
  end function
  recursive function target_transformed_storage_mutable(self,x)result(values)
    class(transformed_target_regressor),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    call require(allocated(self%regressor_).and.allocated(self%transformer_),'TransformedTargetRegressor is not fitted')
    if(allocated(x%dense))then
      call check_x(x%dense)
    else
      call check_csr_features(x%sparse)
    end if
    call require(x%n_cols()==self%n_features_in_,'TransformedTargetRegressor query feature width mismatch')
    values=mutable_target_base(self%regressor_,x)
  end function
  recursive function target_prediction_storage_mutable(self,x)result(values)
    class(transformed_target_regressor),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:),transformed(:,:)
    transformed=target_transformed_storage_mutable(self,x)
    values=target_map(self%transformer_,transformed,.true.)
  end function
  recursive function target_response_mutable(self,x,method)result(response)
    class(transformed_target_regressor),intent(inout)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    call require(method=='predict','TransformedTargetRegressor has no requested response method')
    response=self%bridge_metadata();response%values=target_prediction_storage_mutable(self,x)
  end function
  recursive real(dp)function target_score_storage_readonly(self,x,y,sample_weight,vector_target)result(value)
    class(transformed_target_regressor),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::y(:,:),sample_weight(:)
    logical,optional,intent(in)::vector_target
    call require(present(y),'TransformedTargetRegressor score requires targets')
    if(allocated(x%dense))then
      value=score_matrix(self,x%dense,y,sample_weight)
    else
      call require(allocated(x%sparse),'TransformedTargetRegressor score input has no storage')
      value=score_csr_matrix(self,x%sparse,y,sample_weight)
    endif
  end function
  recursive real(dp)function target_score_storage_mutable(self,x,y,sample_weight,vector_target)result(value)
    class(transformed_target_regressor),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::y(:,:),sample_weight(:)
    logical,optional,intent(in)::vector_target
    real(dp),allocatable::prediction(:,:),scores(:)
    integer::j
    call require(present(y),'TransformedTargetRegressor score requires targets')
    prediction=target_prediction_storage_mutable(self,x)
    call require(all(shape(prediction)==shape(y)),'TransformedTargetRegressor score output shape mismatch')
    call require(size(y,2)>0,'TransformedTargetRegressor score needs an output')
    allocate(scores(size(y,2)))
    do j=1,size(y,2)
      scores(j)=regression_score(y(:,j),prediction(:,j),sample_weight,'TransformedTargetRegressor')
    end do
    value=ieee_mean(scores)
  end function
  recursive function target_vector_dense_mutable(self,x)result(values)
    class(transformed_target_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    real(dp),allocatable::matrix(:,:)
    input%dense=x
    matrix=target_prediction_storage_mutable(self,input)
    call require(size(matrix,2)==1,'TransformedTargetRegressor vector prediction requires one output')
    values=matrix(:,1)
  end function
  recursive function target_vector_csr_mutable(self,x)result(values)
    class(transformed_target_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    real(dp),allocatable::matrix(:,:)
    input%sparse=x
    matrix=target_prediction_storage_mutable(self,input)
    call require(size(matrix,2)==1,'TransformedTargetRegressor vector prediction requires one output')
    values=matrix(:,1)
  end function
  recursive function target_matrix_dense_mutable(self,x)result(values)
    class(transformed_target_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    input%dense=x
    values=target_prediction_storage_mutable(self,input)
  end function
  recursive function target_matrix_csr_mutable(self,x)result(values)
    class(transformed_target_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    input%sparse=x
    values=target_prediction_storage_mutable(self,input)
  end function
  recursive function target_transformed_dense_mutable(self,x)result(values)
    class(transformed_target_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    input%dense=x
    values=target_transformed_storage_mutable(self,input)
  end function
  recursive function target_transformed_csr_mutable(self,x)result(values)
    class(transformed_target_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    input%sparse=x
    values=target_transformed_storage_mutable(self,input)
  end function
  recursive real(dp)function target_score_dense_vector_mutable(self,x,y,sample_weight)result(value)
    class(transformed_target_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_mutable(input,reshape(y,[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function target_score_dense_matrix_mutable(self,x,y,sample_weight)result(value)
    class(transformed_target_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%dense=x
    value=self%bridge_score_mutable(input,y,sample_weight,.false.)
  end function
  recursive real(dp)function target_score_csr_vector_mutable(self,x,y,sample_weight)result(value)
    class(transformed_target_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_mutable(input,reshape(y,[size(y),1]),sample_weight,.true.)
  end function
  recursive real(dp)function target_score_csr_matrix_mutable(self,x,y,sample_weight)result(value)
    class(transformed_target_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(composition_matrix)::input
    input%sparse=x
    value=self%bridge_score_mutable(input,y,sample_weight,.false.)
  end function
  subroutine transformer_fit(model,y)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: y(:,:)
    select type(model)
    type is(function_transformer)
      call model%fit(y)
    type is(standard_scaler)
      call model%fit(y)
    type is(minmax_scaler)
      call model%fit(y)
    type is(maxabs_scaler)
      call model%fit(y)
    type is(robust_scaler)
      call model%fit(y)
    type is(power_transformer)
      call model%fit(y)
    type is(quantile_transformer)
      call model%fit(y)
    class default
      call require(.false.,'unsupported TransformedTargetRegressor transformer')
    end select
  end subroutine
  function target_map(model,y,inverse) result(z)
    class(*), intent(in) :: model
    real(dp), intent(in) :: y(:,:)
    logical, intent(in) :: inverse
    real(dp), allocatable :: z(:,:)
    select type(model)
    type is(function_transformer)
      if(inverse) then
        z=model%inverse_transform(y)
      else
        z=model%transform(y)
      end if
    type is(standard_scaler)
      if(inverse) then
        z=model%inverse_transform(y)
      else
        z=model%transform(y)
      end if
    type is(minmax_scaler)
      if(inverse) then
        z=model%inverse_transform(y)
      else
        z=model%transform(y)
      end if
    type is(maxabs_scaler)
      if(inverse) then
        z=model%inverse_transform(y)
      else
        z=model%transform(y)
      end if
    type is(robust_scaler)
      if(inverse) then
        z=model%inverse_transform(y)
      else
        z=model%transform(y)
      end if
    type is(power_transformer)
      if(inverse) then
        z=model%inverse_transform(y)
      else
        z=model%transform(y)
      end if
    type is(quantile_transformer)
      if(inverse) then
        z=model%inverse_transform(y)
      else
        z=model%transform(y)
      end if
    class default
      call require(.false.,'unsupported TransformedTargetRegressor transformer')
    end select
  end function
  subroutine prepare_transformer(self,y)
    class(transformed_target_regressor), intent(inout) :: self
    real(dp), intent(in) :: y(:,:)
    type(function_transformer) :: fresh
    real(dp), allocatable :: z(:,:),roundtrip(:,:)
    integer :: step
    if(allocated(self%transformer)) then
      call require(.not.associated(self%func).and..not.associated(self%inverse_func), &
        'TransformedTargetRegressor cannot combine transformer and functions')
      if(allocated(self%transformer_)) deallocate(self%transformer_)
      select type(prototype=>self%transformer)
      type is(function_transformer)
        fresh=prototype
        fresh%n_features_in_=0;fresh%inverse_checked_=.false.;fresh%inverse_consistent_=.true.
        if(allocated(fresh%feature_names_in_))deallocate(fresh%feature_names_in_)
        allocate(self%transformer_,source=fresh)
      class default
        allocate(self%transformer_,source=self%transformer)
      end select
    else
      call require(associated(self%func).eqv.associated(self%inverse_func), &
        'TransformedTargetRegressor requires both func and inverse_func')
      fresh%func=>self%func;fresh%inverse_func=>self%inverse_func
      fresh%validate=.true.;fresh%check_inverse=self%check_inverse
      if(allocated(self%transformer_)) deallocate(self%transformer_)
      allocate(self%transformer_,source=fresh)
    end if
    call transformer_fit(self%transformer_,y)
    self%inverse_checked_=.false.;self%inverse_consistent_=.true.
    if(self%check_inverse) then
      step=max(1,size(y,1)/10)
      z=target_map(self%transformer_,y(1:size(y,1):step,:),.false.)
      roundtrip=target_map(self%transformer_,z,.true.)
      self%inverse_checked_=.true.
      self%inverse_consistent_=matrices_close(y(1:size(y,1):step,:),roundtrip,1.e-5_dp,1.e-8_dp)
    end if
  end subroutine
  logical function independent_targets(model) result(ok)
    class(*), intent(in) :: model
    ok=.true.
    select type(model)
    type is(linear_regression)
    type is(ridge)
    type is(elastic_net)
    type is(lasso)
    type is(kneighbors_regressor)
    type is(kernel_ridge)
    type is(dummy_regressor)
    class default
      ok=.false.
    end select
  end function
  logical function target_base_supported(model)result(ok)
    class(*),intent(in)::model
    ok=base_supported(model,.false.).or.matrix_regressor_supported(model)
    select type(model)
    type is(radius_neighbors_regressor);ok=.true.
    type is(transformed_target_regressor);ok=.true.
    class is(dense_transformer);ok=model%bridge_supports('fit_regression')
    end select
  end function
  recursive subroutine reset_target_clone(model)
    class(*),intent(inout)::model
    logical::kmeans_handled
    select type(model)
    type is(transformed_target_regressor)
      call target_reset_bridge(model);return
    end select
    call reset_matrix_regressor_clone(model)
    call reset_sgd_fit(model);call reset_svm_regression_clone(model)
    call reset_mlp_fit(model);call reset_forest_fit(model)
    call reset_boosting_fit(model)
    call reset_kmeans_fit(model,kmeans_handled);if(kmeans_handled)return
    call reset_transductive_fit(model,kmeans_handled);if(kmeans_handled)return
    select type(model)
    class is(dense_transformer)
      call model%bridge_reset()
    end select
  end subroutine
  recursive subroutine fit_base(model,x,y,weights)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: weights(:)
    call reset_target_clone(model)
    select type(model)
    type is(bagging_regressor);call model%fit(x,y,sample_weight=weights)
    type is(linear_regression)
      if(present(weights))then
        call model%fit(x,y,weights)
      else
        call model%fit(x,y)
      end if
    type is(ridge)
      if(present(weights))then
        call model%fit(x,y,weights)
      else
        call model%fit(x,y)
      end if
    class is(elastic_net)
      if(present(weights))then
        call model%fit(x,y,weights)
      else
        call model%fit(x,y)
      end if
    type is(gaussian_process_regressor)
      call require(.not.present(weights),'GPR fit does not accept sample_weight')
      call model%fit(x,y)
    class is(random_forest_regressor)
      call model%fit(x,y,weights)
    type is(radius_neighbors_regressor)
      call require(.not.present(weights),'RadiusNeighborsRegressor fit does not accept sample_weight')
      call model%fit(x,y)
    class default
      call train_regressor(model,x,y,weights)
    end select
  end subroutine
  recursive subroutine fit_vector(self,x,y,sample_weight)
    class(transformed_target_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    call fit_matrix(self,x,reshape(y,[size(y),1]),sample_weight)
    self%training_dim_=1
  end subroutine
  recursive subroutine fit_matrix(self,x,y,sample_weight)
    class(transformed_target_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp), allocatable :: transformed(:,:)
    class(*), allocatable :: prototype
    type(linear_regression) :: ordinary
    type(target_regressor_bundle) :: bundle
    integer :: j
    type(composition_matrix)::input
    call check_xy(x,size(y,1));call check_x(y)
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y,1),'TransformedTargetRegressor weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'TransformedTargetRegressor weights must be finite')
    end if
    call prepare_transformer(self,y)
    transformed=target_map(self%transformer_,y,.false.)
    call check_x(transformed)
    call require(size(transformed,1)==size(x,1),'TransformedTargetRegressor transformed sample count mismatch')
    if(allocated(self%regressor)) then
      allocate(prototype,source=self%regressor)
    else
      allocate(prototype,source=ordinary)
    end if
    call require(target_base_supported(prototype),'unsupported TransformedTargetRegressor regressor')
    call reset_target_clone(prototype)
    if(allocated(self%regressor_)) deallocate(self%regressor_)
    select type(model=>prototype)
    type is(transformed_target_regressor)
      allocate(self%regressor_,source=prototype)
      select type(fitted=>self%regressor_)
      type is(transformed_target_regressor)
        if(size(transformed,2)==1)then
          call fitted%fit(x,transformed(:,1),sample_weight)
        else
          call fitted%fit(x,transformed,sample_weight)
        end if
      end select
      self%training_dim_=2;self%n_outputs_=size(y,2);self%n_transformed_outputs_=size(transformed,2)
      self%n_features_in_=size(x,2);return
    class is(dense_transformer)
      input%dense=x
      allocate(self%regressor_,source=prototype)
      select type(fitted=>self%regressor_)
      class is(dense_transformer)
        call fitted%bridge_fit_regression(input,transformed,size(transformed,2)==1,sample_weight)
      end select
      self%training_dim_=2;self%n_outputs_=size(y,2);self%n_transformed_outputs_=size(transformed,2)
      self%n_features_in_=size(x,2);return
    end select
    if(size(transformed,2)==1) then
      call require(.not.matrix_regressor_requires_matrix(prototype), &
        'TransformedTargetRegressor squeezes a singleton target; multi-task base requires matrix targets')
      allocate(self%regressor_,source=prototype)
      call fit_base(self%regressor_,x,transformed(:,1),sample_weight)
    else if(matrix_regressor_supported(prototype))then
      allocate(self%regressor_,source=prototype)
      call fit_matrix_regressor(self%regressor_,x,transformed,sample_weight)
    else
      call require(independent_targets(prototype),'TransformedTargetRegressor base has no joint multi-target fit')
      allocate(bundle%estimators_(size(transformed,2)))
      do j=1,size(transformed,2)
        allocate(bundle%estimators_(j)%model_,source=prototype)
        call fit_base(bundle%estimators_(j)%model_,x,transformed(:,j),sample_weight)
      end do
      allocate(self%regressor_,source=bundle)
    end if
    self%training_dim_=2;self%n_outputs_=size(y,2);self%n_transformed_outputs_=size(transformed,2)
    self%n_features_in_=size(x,2)
  end subroutine
  recursive function target_transformed_predict(self,x) result(values)
    class(transformed_target_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: values(:,:)
    type(composition_matrix)::input
    integer :: j
    call require(allocated(self%regressor_).and.allocated(self%transformer_),'TransformedTargetRegressor is not fitted')
    call check_x(x)
    call require(size(x,2)==self%n_features_in_,'TransformedTargetRegressor query feature width mismatch')
    allocate(values(size(x,1),self%n_transformed_outputs_))
    select type(model=>self%regressor_)
    type is(transformed_target_regressor)
      values=model%predict_matrix(x)
    class is(dense_transformer)
      input%dense=x;values=model%bridge_regression(input)
    type is(radius_neighbors_regressor)
      values=predict_matrix_regressor(model,x)
    type is(mlp_regressor)
      values=model%predict_multioutput(x)
    type is(target_regressor_bundle)
      do j=1,size(values,2)
        values(:,j)=regression(model%estimators_(j)%model_,x)
      end do
    class default
      if(matrix_regressor_supported(model))then
        values=predict_matrix_regressor(model,x)
      else
        values(:,1)=regression(self%regressor_,x)
      end if
    end select
  end function
  recursive function target_predict_matrix(self,x) result(values)
    class(transformed_target_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: values(:,:),transformed(:,:)
    transformed=self%transformed_predict(x);values=target_map(self%transformer_,transformed,.true.)
  end function
  recursive function target_predict(self,x) result(values)
    class(transformed_target_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: values(:),matrix(:,:)
    matrix=self%predict_matrix(x)
    call require(size(matrix,2)==1,'TransformedTargetRegressor vector prediction requires one output')
    values=matrix(:,1)
  end function
  real(dp) function score_vector(self,x,y,sample_weight) result(value)
    class(transformed_target_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    value=regression_score(y,self%predict(x),sample_weight,'TransformedTargetRegressor')
  end function
  real(dp) function score_matrix(self,x,y,sample_weight) result(value)
    class(transformed_target_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp), allocatable :: predicted(:,:)
    real(dp) :: scores(size(y,2))
    integer :: j
    predicted=self%predict_matrix(x)
    call require(all(shape(predicted)==shape(y)),'TransformedTargetRegressor score output shape mismatch')
    call require(size(y,2)>0,'TransformedTargetRegressor score needs an output')
    do j=1,size(y,2)
      scores(j)=regression_score(y(:,j),predicted(:,j),sample_weight,'TransformedTargetRegressor')
    end do
    value=ieee_mean(scores)
  end function
  subroutine check_csr_features(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'TransformedTargetRegressor CSR X must be nonempty')
    call require(all(ieee_is_finite(x%data)),'TransformedTargetRegressor CSR X contains NaN or infinity')
  end subroutine
  recursive subroutine fit_csr_vector(self,x,y,sample_weight)
    class(transformed_target_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call fit_csr_matrix(self,x,reshape(y,[size(y),1]),sample_weight)
    self%training_dim_=1
  end subroutine
  recursive subroutine fit_csr_matrix(self,x,y,sample_weight)
    class(transformed_target_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::transformed(:,:)
    class(*),allocatable::prototype
    type(linear_regression)::ordinary
    type(target_regressor_bundle)::bundle
    integer::j
    type(composition_matrix)::input
    call check_csr_features(x);call check_x(y)
    call require(x%n_rows==size(y,1),'X and y sample counts differ')
    if(present(sample_weight))then
      call require(size(sample_weight)==size(y,1),'TransformedTargetRegressor weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'TransformedTargetRegressor weights must be finite')
    end if
    call prepare_transformer(self,y)
    transformed=target_map(self%transformer_,y,.false.)
    call check_x(transformed)
    call require(size(transformed,1)==x%n_rows,'TransformedTargetRegressor transformed sample count mismatch')
    if(allocated(self%regressor))then
      allocate(prototype,source=self%regressor)
    else
      allocate(prototype,source=ordinary)
    end if
    call require(target_base_supported(prototype),'unsupported TransformedTargetRegressor regressor')
    call reset_target_clone(prototype)
    if(allocated(self%regressor_))deallocate(self%regressor_)
    select type(model=>prototype)
    type is(transformed_target_regressor)
      allocate(self%regressor_,source=prototype)
      select type(fitted=>self%regressor_)
      type is(transformed_target_regressor)
        if(size(transformed,2)==1)then
          call fitted%fit(x,transformed(:,1),sample_weight)
        else
          call fitted%fit(x,transformed,sample_weight)
        end if
      end select
      self%training_dim_=2;self%n_outputs_=size(y,2);self%n_transformed_outputs_=size(transformed,2)
      self%n_features_in_=x%n_cols;return
    class is(dense_transformer)
      input%sparse=x
      allocate(self%regressor_,source=prototype)
      select type(fitted=>self%regressor_)
      class is(dense_transformer)
        call fitted%bridge_fit_regression(input,transformed,size(transformed,2)==1,sample_weight)
      end select
      self%training_dim_=2;self%n_outputs_=size(y,2);self%n_transformed_outputs_=size(transformed,2)
      self%n_features_in_=x%n_cols;return
    end select
    if(size(transformed,2)==1)then
      call require(.not.matrix_regressor_requires_matrix(prototype), &
        'TransformedTargetRegressor squeezes a singleton target; multi-task base requires matrix targets')
      allocate(self%regressor_,source=prototype)
      call sparse_train_regressor(self%regressor_,x,transformed(:,1),sample_weight)
    else if(matrix_regressor_supported(prototype))then
      allocate(self%regressor_,source=prototype)
      call fit_matrix_regressor(self%regressor_,x,transformed,sample_weight)
    else
      call require(independent_targets(prototype),'TransformedTargetRegressor base has no joint multi-target fit')
      allocate(bundle%estimators_(size(transformed,2)))
      do j=1,size(transformed,2)
        allocate(bundle%estimators_(j)%model_,source=prototype)
        call sparse_train_regressor(bundle%estimators_(j)%model_,x,transformed(:,j),sample_weight)
      end do
      allocate(self%regressor_,source=bundle)
    end if
    self%training_dim_=2;self%n_outputs_=size(y,2);self%n_transformed_outputs_=size(transformed,2)
    self%n_features_in_=x%n_cols
  end subroutine
  recursive function target_transformed_predict_csr(self,x)result(values)
    class(transformed_target_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(composition_matrix)::input
    integer::j
    call require(allocated(self%regressor_).and.allocated(self%transformer_),'TransformedTargetRegressor is not fitted')
    call check_csr_features(x)
    call require(x%n_cols==self%n_features_in_,'TransformedTargetRegressor query feature width mismatch')
    allocate(values(x%n_rows,self%n_transformed_outputs_))
    select type(model=>self%regressor_)
    type is(transformed_target_regressor)
      values=model%predict_matrix(x)
    class is(dense_transformer)
      input%sparse=x;values=model%bridge_regression(input)
    type is(target_regressor_bundle)
      do j=1,size(values,2)
        values(:,j)=sparse_regression(model%estimators_(j)%model_,x)
      end do
    class default
      if(matrix_regressor_supported(model))then
        values=predict_matrix_regressor(model,x)
      else
        values(:,1)=sparse_regression(model,x)
      end if
    end select
  end function
  recursive function target_predict_matrix_csr(self,x)result(values)
    class(transformed_target_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:),transformed(:,:)
    transformed=self%transformed_predict(x);values=target_map(self%transformer_,transformed,.true.)
  end function
  recursive function target_predict_csr(self,x)result(values)
    class(transformed_target_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:),matrix(:,:)
    matrix=self%predict_matrix(x)
    call require(size(matrix,2)==1,'TransformedTargetRegressor vector prediction requires one output')
    values=matrix(:,1)
  end function
  real(dp)function score_csr_vector(self,x,y,sample_weight)result(value)
    class(transformed_target_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=regression_score(y,self%predict(x),sample_weight,'TransformedTargetRegressor')
  end function
  real(dp)function score_csr_matrix(self,x,y,sample_weight)result(value)
    class(transformed_target_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::predicted(:,:)
    real(dp)::scores(size(y,2))
    integer::j
    predicted=self%predict_matrix(x)
    call require(all(shape(predicted)==shape(y)),'TransformedTargetRegressor score output shape mismatch')
    call require(size(y,2)>0,'TransformedTargetRegressor score needs an output')
    do j=1,size(y,2)
      scores(j)=regression_score(y(:,j),predicted(:,j),sample_weight,'TransformedTargetRegressor')
    end do
    value=ieee_mean(scores)
  end function
end module
