! SelectFromModel contracts: sklearn 1.6.1 feature_selection/_from_model.py
! and _base.py (BSD-3-Clause). Native adapters are original MIT contributions.
module sklearn_model_selection_features
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_quantile,only:quantile_regressor
  use sklearn_svm,only:linear_svc,linear_svr,svc,nu_svc,svr,nu_svr,reset_svc_fit
  use sklearn_nu_classification,only:reset_nu_svc_fit
  use sklearn_svm_clone,only:reset_svm_regression_clone
  use sklearn_recursive_bases,only:recursive_allows_nan
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor,hist_gradient_boosting_classifier,reset_hist_boosting_fit
  use sklearn_bagging,only:bagging_regressor,bagging_classifier,reset_bagging_fit
  use sklearn_matrix_regression,only:fit_matrix_regressor
  use sklearn_matrix_classification,only:fit_matrix_classifier
  use sklearn_adaboost,only:adaboost_classifier
  use sklearn_adaboost_regression,only:adaboost_regressor
  use sklearn_classic_gradient_boosting,only:reset_boosting_fit
  use sklearn_sgd_clone, only: reset_sgd_fit
  use sklearn_discriminant_analysis,only:linear_discriminant_analysis,lda_classifier_coefficients
  use sklearn_common, only: dp,require,check_x,check_xy,argsort
  use sklearn_feature_extraction, only: feature_string
  use sklearn_linear_model, only: linear_regression,ridge,elastic_net,lasso,elastic_net_cv,lasso_cv, &
    logistic_regression,sgd_regressor,sgd_classifier,huber_regressor,ransac_regressor,tweedie_regressor,multi_task_elastic_net,multi_task_lasso, &
    multi_task_elastic_net_cv,multi_task_lasso_cv,perceptron,passive_aggressive_classifier,passive_aggressive_regressor,ridge_classifier
  use sklearn_tree, only: decision_tree_regressor,decision_tree_classifier
  use sklearn_ensemble, only: random_forest_regressor,random_forest_classifier, &
    gradient_boosting_regressor,gradient_boosting_classifier,reset_forest_fit
  use sklearn_base_dispatch, only: train_regressor,train_classifier,base_supported,base_fitted
  use sklearn_weighted_linear, only: weighted_linear
  use sklearn_ieee_math, only: ieee_mean,ieee_product
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan
  use sklearn_naive_bayes,only:gaussian_nb,multinomial_nb,bernoulli_nb,complement_nb,categorical_nb
  use sklearn_neural_network,only:mlp_classifier,mlp_regressor
  use sklearn_mlp_adapters,only:reset_mlp_fit
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc,csc_from_csr,csr_active_prefix,validate_compressed_storage
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public :: select_from_model,selector_importance_scores
  abstract interface
    subroutine model_importance_function(model,values,matrix)
      import dp
      class(*), intent(in) :: model
      real(dp), allocatable, intent(out) :: values(:,:)
      logical, intent(out) :: matrix
    end subroutine
    integer function feature_cap_function(x) result(n)
      import dp
      real(dp), intent(in) :: x(:,:)
    end function
    integer function csr_feature_cap_function(x)result(n)
      import csr_matrix
      type(csr_matrix),intent(in)::x
    end function
    integer function csc_feature_cap_function(x)result(n)
      import csc_matrix
      type(csc_matrix),intent(in)::x
    end function
  end interface
  type :: select_from_model
    class(*), allocatable :: estimator,estimator_
    logical :: prefit=.false.
    character(80) :: threshold='auto'
    real(dp) :: numeric_threshold=0,norm_order=1
    character(512) :: importance_getter='auto'
    integer :: max_features=-1,max_features_=-1,n_features_in_=0
    procedure(model_importance_function), pointer, nopass :: importance_func=>null()
    procedure(feature_cap_function), pointer, nopass :: max_features_func=>null()
    procedure(csr_feature_cap_function),pointer,nopass::max_features_csr_func=>null()
    procedure(csc_feature_cap_function),pointer,nopass::max_features_csc_func=>null()
    type(feature_string), allocatable :: feature_names_in_(:)
  contains
    procedure :: fit_prefit,fit_regression,fit_classification,fit_multioutput,fit_integer_matrix
    procedure::fit_prefit_csr,fit_prefit_csc,fit_regression_csr,fit_regression_csc,fit_classification_csr,fit_classification_csc
    procedure::fit_multioutput_csr,fit_multioutput_csc,fit_integer_matrix_csr,fit_integer_matrix_csc
    generic::fit=>fit_multioutput_csr,fit_multioutput_csc,fit_integer_matrix_csr,fit_integer_matrix_csc
    generic :: fit=>fit_prefit,fit_regression,fit_classification,fit_multioutput,fit_integer_matrix,fit_prefit_csr,fit_prefit_csc, &
      fit_regression_csr,fit_regression_csc,fit_classification_csr,fit_classification_csc
    procedure :: partial_fit_regression,partial_fit_classification,partial_fit_multioutput,partial_fit_integer_matrix
    procedure::partial_fit_regression_csr,partial_fit_regression_csc,partial_fit_classification_csr,partial_fit_classification_csc
    procedure::partial_fit_multioutput_csr,partial_fit_multioutput_csc,partial_fit_integer_matrix_csr,partial_fit_integer_matrix_csc
    generic::partial_fit=>partial_fit_regression_csr,partial_fit_regression_csc,partial_fit_classification_csr, &
      partial_fit_classification_csc,partial_fit_multioutput_csr,partial_fit_multioutput_csc, &
      partial_fit_integer_matrix_csr,partial_fit_integer_matrix_csc
    generic :: partial_fit=>partial_fit_regression,partial_fit_classification,partial_fit_multioutput,partial_fit_integer_matrix
    procedure :: fit_transform_regression,fit_transform_classification,fit_transform_prefit,fit_transform_multioutput
    procedure :: fit_transform_integer_matrix
    procedure::fit_transform_multioutput_csr,fit_transform_multioutput_csc,fit_transform_integer_matrix_csr,fit_transform_integer_matrix_csc
    generic::fit_transform=>fit_transform_multioutput_csr,fit_transform_multioutput_csc, &
      fit_transform_integer_matrix_csr,fit_transform_integer_matrix_csc
    generic :: fit_transform=>fit_transform_regression,fit_transform_classification, &
      fit_transform_prefit,fit_transform_multioutput,fit_transform_integer_matrix
    procedure::fit_transform_prefit_csr,fit_transform_prefit_csc
    procedure::fit_transform_regression_csr,fit_transform_regression_csc,fit_transform_classification_csr,fit_transform_classification_csc
    generic::fit_transform=>fit_transform_prefit_csr,fit_transform_prefit_csc,fit_transform_regression_csr, &
      fit_transform_regression_csc,fit_transform_classification_csr,fit_transform_classification_csc
    procedure,private::transform_dense=>transform,transform_csr,transform_csc
    generic::transform=>transform_dense,transform_csr,transform_csc
    procedure,private::inverse_dense=>inverse_transform,inverse_csr,inverse_csc
    generic::inverse_transform=>inverse_dense,inverse_csr,inverse_csc
    procedure :: get_support,get_support_indices,get_feature_names_out
    procedure :: threshold_value,feature_importances
  end type
contains
  subroutine feature_shape(x,n)
    real(dp),intent(in)::x(:,:)
    integer,optional,intent(in)::n
    call require(size(x,1)>0.and.size(x,2)>0,'SelectFromModel input must be nonempty')
    if(present(n))call require(size(x,1)==n,'SelectFromModel target count mismatch')
  end subroutine
  logical function allows_nan(self)result(ok)
    class(select_from_model),intent(in)::self
    ok=.false.
    if(allocated(self%estimator))then
      ok=recursive_allows_nan(self%estimator)
    else if(allocated(self%estimator_))then
      ok=recursive_allows_nan(self%estimator_)
    endif
  end function
  integer function learned_features(model,fallback)result(n)
    class(*),intent(in)::model
    integer,intent(in)::fallback
    n=fallback
    select type(model)
    class is(dense_transformer);n=model%bridge_features()
    type is(quantile_regressor);n=model%n_features_in_
    class is(logistic_regression)
      if(allocated(model%coef_))n=size(model%coef_,2)
    class is(linear_discriminant_analysis);n=model%n_features_in_
    class is(ridge_classifier);n=model%n_features_in_
    class is(multi_task_elastic_net)
      if(allocated(model%coef_))n=size(model%coef_,2)
    type is(linear_svc);n=model%n_features_in_
    type is(linear_svr);n=model%n_features_in_
    type is(svc);n=model%n_features_in_
    type is(nu_svc);n=model%n_features_in_
    type is(svr);n=model%n_features_in_
    type is(nu_svr);n=model%n_features_in_
    class is(linear_regression)
      if(allocated(model%coef_))n=size(model%coef_)
      if(model%matrix_target_.and.allocated(model%coef_matrix_))n=size(model%coef_matrix_,2)
    class is(elastic_net)
      if(allocated(model%coef_))n=size(model%coef_)
      if(model%matrix_target_.and.allocated(model%coef_matrix_))n=size(model%coef_matrix_,2)
    class is(decision_tree_regressor);n=model%n_features_in_
    class is(decision_tree_classifier);n=model%n_features_in_
    class is(random_forest_regressor);n=model%n_features_in_
    class is(random_forest_classifier);n=model%n_features_in_
    type is(hist_gradient_boosting_regressor);n=model%n_features_in_
    type is(hist_gradient_boosting_classifier);n=model%n_features_in_
    type is(bagging_regressor);n=model%n_features_in_
    type is(bagging_classifier);n=model%n_features_in_
    end select
  end function
  recursive subroutine composed_importances(self,model,scores)
    class(select_from_model),intent(in)::self
    class(*),intent(in)::model
    real(dp),allocatable,intent(out)::scores(:)
    if(self%importance_getter=='callback')return
    select type(model)
    class is(dense_transformer)
      scores=model%bridge_importances(trim(self%importance_getter),self%norm_order)
      call require(size(scores)>0.and.all(ieee_is_finite(scores)),'SelectFromModel composed importances must be finite and nonempty')
      if(self%n_features_in_>0)call require(size(scores)==self%n_features_in_,'SelectFromModel importance feature count mismatch')
    end select
  end subroutine
  recursive logical function fit_composed(model,x,y,vector,weights)result(done)
    class(*),intent(inout)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::vector
    real(dp),optional,intent(in)::weights(:)
    integer,allocatable::labels(:,:)
    done=.false.
    select type(model)
    class is(dense_transformer)
      done=.true.
      select case(model%bridge_kind())
      case(1)
        labels=selector_labels(y)
        if(vector)then
          call model%bridge_fit_classification(x,labels(:,1),weights)
        else
          call model%bridge_fit_classification_matrix(x,labels,weights)
        endif
      case(2);call model%bridge_fit_regression(x,y,vector,weights)
      case default;call require(.false.,'SelectFromModel composed base requires a supervised estimator')
      end select
    end select
  end function
  subroutine controls(self)
    class(select_from_model), intent(in) :: self
    call require(count([associated(self%max_features_func),associated(self%max_features_csr_func), &
      associated(self%max_features_csc_func)])<=1,'SelectFromModel multiple max_features callbacks')
    call require(.not.ieee_is_nan(self%norm_order),'SelectFromModel norm_order is NaN')
    if(ieee_is_finite(self%norm_order)) then
      call require(self%norm_order/=0,'SelectFromModel norm_order must be nonzero')
      call require(modulo(self%norm_order,1._dp)==0,'SelectFromModel norm_order must be integral or infinite')
    end if
    call require(self%max_features>=-1,'SelectFromModel max_features must be nonnegative or -1')
    call require(any(self%importance_getter==[character(24)::'auto','coef_','feature_importances_','callback']).or.index(self%importance_getter,'named_steps.')==1.or.index(self%importance_getter,'regressor_.')==1.or.index(self%importance_getter,'estimator.')==1, &
      'SelectFromModel invalid importance_getter')
    if(self%importance_getter=='callback') then
      call require(associated(self%importance_func),'SelectFromModel importance callback is unassociated')
    else
      call require(.not.associated(self%importance_func),'SelectFromModel set importance_getter=callback for callback')
    end if
  end subroutine
  subroutine check_prefitted(model)
    class(*), intent(in) :: model
    logical :: fitted
    fitted=base_fitted(model)
    select type(model)
    class is(dense_transformer);fitted=model%is_fitted()
    type is(bagging_regressor);fitted=allocated(model%estimators_)
    type is(bagging_classifier);fitted=allocated(model%estimators_)
    type is(ransac_regressor);fitted=allocated(model%inlier_mask_)
    class is(linear_regression)
      fitted=allocated(model%coef_)
      if(model%matrix_target_)fitted=allocated(model%coef_matrix_)
    class is(multi_task_elastic_net)
      fitted=allocated(model%coef_)
    type is(sgd_regressor)
      fitted=allocated(model%coef_)
    class is(decision_tree_regressor)
      fitted=allocated(model%nodes_)
    class is(random_forest_regressor)
      fitted=allocated(model%estimators_)
    class is(random_forest_classifier)
      fitted=allocated(model%estimators_)
    type is(gradient_boosting_regressor)
      fitted=allocated(model%estimators_)
    type is(adaboost_regressor)
      fitted=allocated(model%estimators_)
    type is(gradient_boosting_classifier)
      fitted=allocated(model%estimators_)
    end select
    call require(fitted,'SelectFromModel prefit estimator is not fitted or unsupported')
  end subroutine
  recursive subroutine raw_importances(self,model,values,matrix)
    class(select_from_model), intent(in) :: self
    class(*), intent(in) :: model
    real(dp), allocatable, intent(out) :: values(:,:)
    logical, intent(out) :: matrix
    real(dp), allocatable :: vector(:)
    logical :: coefficients
    matrix=.false.;coefficients=.true.
    if(self%importance_getter=='callback') then
      call require(associated(self%importance_func),'SelectFromModel importance callback is unassociated')
      call self%importance_func(model,values,matrix)
    else
      call require(any(self%importance_getter==[character(24)::'auto','coef_','feature_importances_']), &
        'SelectFromModel leaf estimator has no requested importance attribute')
      select type(model)
      type is(quantile_regressor)
        if(allocated(model%coef_))vector=model%coef_
      type is(linear_svc)
        if(allocated(model%coef_))values=model%coef_
        matrix=.true.
      type is(linear_svr)
        if(allocated(model%coef_))vector=model%coef_
      type is(svc)
        if(model%kernel=='linear')then
          if(allocated(model%coef_))values=model%coef_
          matrix=.true.
          call require(.not.allocated(model%coef_csr_), &
            'SelectFromModel sklearn 1.6.1 sparse kernel coefficients require an array callback')
        endif
      type is(nu_svc)
        if(model%kernel=='linear')then
          if(allocated(model%coef_))values=model%coef_
          matrix=.true.
          call require(.not.allocated(model%coef_csr_), &
            'SelectFromModel sklearn 1.6.1 sparse kernel coefficients require an array callback')
        endif
      type is(svr)
        if(model%kernel=='linear')then
          if(allocated(model%coef_))vector=model%coef_
          call require(.not.allocated(model%coef_csr_), &
            'SelectFromModel sklearn 1.6.1 sparse kernel coefficients require an array callback')
        endif
      type is(nu_svr)
        if(model%kernel=='linear')then
          if(allocated(model%coef_))vector=model%coef_
          call require(.not.allocated(model%coef_csr_), &
            'SelectFromModel sklearn 1.6.1 sparse kernel coefficients require an array callback')
        endif
      class is(linear_regression)
        if(model%matrix_target_)then
          if(allocated(model%coef_matrix_))values=model%coef_matrix_
          matrix=.true.
        else
          if(allocated(model%coef_))vector=model%coef_
        end if
      class is(linear_discriminant_analysis)
        if(allocated(model%coef_))values=lda_classifier_coefficients(model)
        matrix=.true.
      class is(logistic_regression)
        if(allocated(model%coef_)) values=model%coef_
        matrix=.true.
      type is(sgd_regressor)
        if(allocated(model%coef_)) vector=model%coef_
      type is(sgd_classifier)
        if(allocated(model%coef_)) values=model%coef_
        matrix=.true.
      class is(multi_task_elastic_net)
        if(allocated(model%coef_)) values=model%coef_
        matrix=.true.
      type is(perceptron)
        if(allocated(model%coef_)) values=model%coef_
        matrix=.true.
      type is(passive_aggressive_classifier)
        if(allocated(model%coef_)) values=model%coef_
        matrix=.true.
      class is(ridge_classifier)
        if(allocated(model%coef_)) values=model%coef_
        matrix=.true.
      class is(decision_tree_regressor)
        if(allocated(model%feature_importances_)) vector=model%feature_importances_
        coefficients=.false.
      class is(decision_tree_classifier)
        if(allocated(model%feature_importances_)) vector=model%feature_importances_
        coefficients=.false.
      class is(random_forest_regressor)
        if(allocated(model%feature_importances_)) vector=model%feature_importances_
        coefficients=.false.
      class is(random_forest_classifier)
        if(allocated(model%feature_importances_)) vector=model%feature_importances_
        coefficients=.false.
      type is(gradient_boosting_regressor)
        if(allocated(model%feature_importances_)) vector=model%feature_importances_
        coefficients=.false.
      type is(adaboost_regressor)
        if(allocated(model%feature_importances_)) vector=model%feature_importances_
        coefficients=.false.
      type is(gradient_boosting_classifier)
        if(allocated(model%feature_importances_)) vector=model%feature_importances_
        coefficients=.false.
      type is(adaboost_classifier)
        if(allocated(model%feature_importances_)) vector=model%feature_importances_
        coefficients=.false.
      class default
        call require(.false.,'SelectFromModel unsupported importance estimator; use a callback')
      end select
      if(self%importance_getter=='coef_') &
        call require(coefficients,'SelectFromModel estimator has no coef_')
      if(self%importance_getter=='feature_importances_') &
        call require(.not.coefficients,'SelectFromModel estimator has no feature_importances_')
      if(allocated(vector)) values=reshape(vector,[1,size(vector)])
    end if
    call require(allocated(values),'SelectFromModel importance estimator is not fitted')
    call require(size(values,1)>0.and.size(values,2)>0,'SelectFromModel importances must be nonempty')
    call require(all(ieee_is_finite(values)),'SelectFromModel importances must be finite')
    if(.not.matrix) call require(size(values,1)==1,'SelectFromModel vector importances must have one row')
  end subroutine
  recursive function feature_importances(self) result(scores)
    class(select_from_model),intent(in)::self
    real(dp),allocatable::scores(:)
    call controls(self)
    if(allocated(self%estimator_))then
      scores=selector_importance_scores(self,self%estimator_)
    else
      call require(self%prefit,'SelectFromModel is not fitted')
      call require(allocated(self%estimator),'SelectFromModel estimator is unallocated')
      call check_prefitted(self%estimator)
      scores=selector_importance_scores(self,self%estimator)
    endif
  end function
  recursive function selector_importance_scores(self,model)result(scores)
    class(select_from_model), intent(in) :: self
    real(dp), allocatable :: scores(:),values(:,:)
    logical :: matrix
    real(dp) :: order,scale,total
    integer :: j
    class(*),intent(in)::model
    call controls(self)
    call composed_importances(self,model,scores)
    if(allocated(scores))return
    call raw_importances(self,model,values,matrix)
    if(self%n_features_in_>0) call require(size(values,2)==self%n_features_in_, &
      'SelectFromModel importance feature count mismatch')
    allocate(scores(size(values,2)));values=abs(values);order=self%norm_order
    if(.not.matrix) then
      scores=values(1,:);return
    end if
    do j=1,size(scores)
      if(.not.ieee_is_finite(order)) then
        if(order>0) then
          scores(j)=maxval(values(:,j))
        else
          scores(j)=minval(values(:,j))
        end if
      else if(order<0.and.any(values(:,j)==0)) then
        scores(j)=0
      else
        if(order>0) then
          scale=maxval(values(:,j))
        else
          scale=minval(values(:,j))
        end if
        scores(j)=0
        if(scale>0) then
          ! Scaling avoids intermediate overflow in positive/negative p-norms.
          if(order>0) then
            total=sum((values(:,j)/scale)**order)
          else
            total=sum((scale/values(:,j))**(-order))
          end if
          scores(j)=ieee_product(scale,total**(1/order))
        end if
      end if
    end do
    call require(all(ieee_is_finite(scores)),'SelectFromModel norm overflow')
  end function
  logical function l1_default(model) result(l1)
    class(*), intent(in) :: model
    l1=.false.
    select type(model)
    class is(dense_transformer)
      l1=model%bridge_supports('importance_l1_penalty')
    type is(linear_svc)
      l1=model%penalty=='l1'
    type is(lasso)
      l1=.true.
    type is(lasso_cv)
      l1=.true.
    class is(elastic_net_cv)
      l1=abs(model%l1_ratio_-1)<=1.001e-5_dp
    class is(elastic_net)
      l1=abs(model%l1_ratio-1)<=1.001e-5_dp
    type is(multi_task_lasso)
      l1=.true.
    type is(multi_task_lasso_cv)
      l1=.true.
    class is(multi_task_elastic_net_cv)
      l1=abs(model%l1_ratio_-1)<=1.001e-5_dp
    class is(multi_task_elastic_net)
      l1=abs(model%l1_ratio-1)<=1.001e-5_dp
    type is(perceptron)
      l1=model%penalty=='l1'
    type is(sgd_regressor)
      l1=model%penalty=='l1'
    type is(sgd_classifier)
      l1=model%penalty=='l1'
    end select
  end function
  real(dp) function calculate_threshold(self,scores) result(value)
    class(select_from_model), intent(in) :: self
    real(dp), intent(in) :: scores(:)
    character(:), allocatable :: reference,text,factor_text
    real(dp) :: factor
    integer :: star,status,p
    integer, allocatable :: indices(:)
    text=trim(self%threshold)
    if(text=='value') then
      call require(.not.ieee_is_nan(self%numeric_threshold),'SelectFromModel numeric threshold is NaN')
      value=self%numeric_threshold;return
    end if
    if(text=='auto') then
      if(allocated(self%estimator_)) then
        if(l1_default(self%estimator_)) then
          value=1.e-5_dp;return
        end if
      else if(allocated(self%estimator)) then
        if(l1_default(self%estimator)) then
          value=1.e-5_dp;return
        end if
      end if
      text='mean'
    end if
    factor=1;reference=text;star=index(text,'*')
    if(star>0) then
      call require(star>1.and.star<len(text),'SelectFromModel malformed scaled threshold')
      factor_text=trim(adjustl(text(:star-1)))
      call require(scan(factor_text,' '//achar(9)//',/dD')==0,'SelectFromModel invalid threshold scale')
      read(factor_text,*,iostat=status) factor
      call require(status==0,'SelectFromModel invalid threshold scale')
      call require(ieee_is_finite(factor),'SelectFromModel threshold scale must be finite')
      reference=trim(adjustl(text(star+1:)))
    end if
    select case(reference)
    case('mean')
      value=ieee_mean(scores)
    case('median')
      indices=argsort(scores);p=size(scores)
      value=scores(indices((p+1)/2))
      if(mod(p,2)==0) value=ieee_mean([value,scores(indices(p/2+1))])
    case default
      call require(.false.,'SelectFromModel threshold must be auto, value, mean, median or a scaled mean/median')
    end select
    value=ieee_product(factor,value)
  end function
  real(dp) function threshold_value(self) result(value)
    class(select_from_model), intent(in) :: self
    real(dp), allocatable :: scores(:)
    scores=self%feature_importances();value=calculate_threshold(self,scores)
  end function
  function get_support(self) result(mask)
    class(select_from_model), intent(in) :: self
    logical, allocatable :: mask(:)
    real(dp), allocatable :: scores(:)
    integer, allocatable :: indices(:)
    integer :: cap
    scores=self%feature_importances();allocate(mask(size(scores)));mask=.true.
    cap=self%max_features
    if(allocated(self%estimator_)) then
      cap=self%max_features_
    else
      call require(.not.has_cap_callback(self),'SelectFromModel callable max_features requires fit')
    end if
    if(self%max_features/=-1.or.has_cap_callback(self)) then
      call require(cap>=0,'SelectFromModel max_features must be nonnegative')
      cap=min(cap,size(scores))
      indices=argsort(-scores);mask=.false.;mask(indices(:cap))=.true.
    end if
    where(scores<calculate_threshold(self,scores)) mask=.false.
  end function
  function get_support_indices(self) result(indices)
    class(select_from_model), intent(in) :: self
    integer, allocatable :: indices(:)
    logical, allocatable :: mask(:)
    integer :: i
    mask=self%get_support();indices=pack([(i,i=1,size(mask))],mask)
  end function
  subroutine prepare(self,x,estimator,feature_names,incremental)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    class(*), optional, intent(in) :: estimator
    type(feature_string), optional, intent(in) :: feature_names(:)
    logical, optional, intent(in) :: incremental
    logical :: first
    integer :: i
    type(feature_string), allocatable :: names(:)
    call controls(self)
    call require(.not.associated(self%max_features_csr_func).and..not.associated(self%max_features_csc_func), &
      'SelectFromModel dense input requires a dense max_features callback')
    first=.true.
    if(present(incremental)) then
      if(incremental) first=.not.allocated(self%estimator_)
    end if
    if(.not.first) then
      if(self%prefit)return
      call feature_shape(x)
      call require(.not.present(estimator),'SelectFromModel cannot replace estimator during partial_fit')
      call require(size(x,2)==self%n_features_in_,'SelectFromModel partial_fit feature count mismatch')
      if(present(feature_names)) names=self%get_feature_names_out(feature_names)
      return
    end if
    if(.not.self%prefit)call feature_shape(x)
    if(present(estimator)) then
      if(allocated(self%estimator)) deallocate(self%estimator)
      allocate(self%estimator,source=estimator)
    end if
    call require(allocated(self%estimator),'SelectFromModel estimator is unallocated')
    if(allocated(self%estimator_)) deallocate(self%estimator_)
    allocate(self%estimator_,source=self%estimator)
    if(self%prefit) then
      call check_prefitted(self%estimator_)
    else
      call reset_incremental(self%estimator_)
    end if
    self%n_features_in_=size(x,2);self%max_features_=self%max_features
    if(self%prefit)then
      self%n_features_in_=learned_features(self%estimator_,self%n_features_in_)
      select type(model=>self%estimator_)
      type is(mlp_classifier);self%n_features_in_=model%n_features_in_
      type is(mlp_regressor);self%n_features_in_=model%n_features_in_
      type is(sgd_classifier);self%n_features_in_=model%n_features_in_
      type is(sgd_regressor);self%n_features_in_=model%n_features_in_
      type is(categorical_nb);self%n_features_in_=model%n_features_in_
      type is(gaussian_nb);self%n_features_in_=model%n_features_in_
      class is(multinomial_nb);self%n_features_in_=model%n_features_in_
      type is(perceptron);self%n_features_in_=model%n_features_in_
      type is(passive_aggressive_classifier);self%n_features_in_=model%n_features_in_
      type is(passive_aggressive_regressor);self%n_features_in_=model%n_features_in_
      end select
    end if
    if(associated(self%max_features_func)) self%max_features_=self%max_features_func(x)
    call require(self%max_features_>=-1.and.self%max_features_<=size(x,2), &
      'SelectFromModel max_features exceeds feature count')
    if(associated(self%max_features_func)) call require(self%max_features_>=0, &
      'SelectFromModel max_features callback must return a nonnegative count')
    if(allocated(self%feature_names_in_)) deallocate(self%feature_names_in_)
    if(present(incremental))then
      if(incremental.and.self%prefit)return
    end if
    if(present(feature_names)) then
      call require(size(feature_names)==size(x,2),'SelectFromModel feature name count mismatch')
      do i=1,size(feature_names)
        call require(allocated(feature_names(i)%text),'SelectFromModel feature name is unallocated')
      end do
      self%feature_names_in_=feature_names
    end if
  end subroutine
  subroutine prepare_sparse_prefit(self,ncols,cap,estimator,feature_names,training)
    class(select_from_model), intent(inout) :: self
    integer,intent(in)::ncols,cap
    class(*), optional, intent(in) :: estimator
    type(feature_string), optional, intent(in) :: feature_names(:)
    logical,optional,intent(in)::training
    logical::can_train
    integer::i
    call controls(self)
    can_train=.false.;if(present(training))can_train=training
    call require(self%prefit.or.can_train,'SelectFromModel requires targets unless prefit=true')
    if(present(estimator)) then
      if(allocated(self%estimator)) deallocate(self%estimator)
      allocate(self%estimator,source=estimator)
    end if
    call require(allocated(self%estimator),'SelectFromModel estimator is unallocated')
    if(allocated(self%estimator_)) deallocate(self%estimator_)
    allocate(self%estimator_,source=self%estimator)
    if(self%prefit)then
      call check_prefitted(self%estimator_)
    else
      call reset_incremental(self%estimator_)
      select type(model=>self%estimator_)
      class is(linear_regression)
        if(allocated(model%coef_))deallocate(model%coef_)
        model%intercept_=0
      class is(logistic_regression)
        if(allocated(model%coef_))deallocate(model%coef_)
        if(allocated(model%intercept_))deallocate(model%intercept_)
        if(allocated(model%classes_))deallocate(model%classes_)
      end select
    end if
    self%n_features_in_=ncols;self%max_features_=self%max_features
    if(self%prefit)then
      self%n_features_in_=learned_features(self%estimator_,self%n_features_in_)
      select type(model=>self%estimator_)
      type is(mlp_classifier);self%n_features_in_=model%n_features_in_
      type is(mlp_regressor);self%n_features_in_=model%n_features_in_
      type is(sgd_classifier);self%n_features_in_=model%n_features_in_
      type is(sgd_regressor);self%n_features_in_=model%n_features_in_
      type is(categorical_nb);self%n_features_in_=model%n_features_in_
      type is(gaussian_nb);self%n_features_in_=model%n_features_in_
      class is(multinomial_nb);self%n_features_in_=model%n_features_in_
      type is(perceptron);self%n_features_in_=model%n_features_in_
      type is(passive_aggressive_classifier);self%n_features_in_=model%n_features_in_
      type is(passive_aggressive_regressor);self%n_features_in_=model%n_features_in_
      end select
    end if
    if(has_cap_callback(self))self%max_features_=cap
    call require(self%max_features_>=-1.and.self%max_features_<=ncols, &
      'SelectFromModel max_features exceeds feature count')
    if(has_cap_callback(self))call require(self%max_features_>=0, &
      'SelectFromModel max_features callback must return a nonnegative count')
    if(allocated(self%feature_names_in_))deallocate(self%feature_names_in_)
    if(present(feature_names)) then
      call require(size(feature_names)==ncols,'SelectFromModel feature name count mismatch')
      do i=1,size(feature_names)
        call require(allocated(feature_names(i)%text),'SelectFromModel feature name is unallocated')
      end do
      self%feature_names_in_=feature_names
    end if
  end subroutine
  logical function has_cap_callback(self)result(value)
    class(select_from_model),intent(in)::self
    value=associated(self%max_features_func).or.associated(self%max_features_csr_func).or.associated(self%max_features_csc_func)
  end function
  recursive subroutine fit_prefit_csr(self,x,estimator,feature_names)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    type(ieee_status_type)::status
    integer::cap
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(.not.associated(self%max_features_func).and..not.associated(self%max_features_csc_func), &
      'SelectFromModel CSR input requires a CSR max_features callback')
    cap=self%max_features
    if(associated(self%max_features_csr_func))cap=self%max_features_csr_func(x)
    call prepare_sparse_prefit(self,x%n_cols,cap,estimator,feature_names)
    call ieee_set_status(status)
  end subroutine
  function fit_transform_prefit_csr(self,x,estimator,feature_names)result(z)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,estimator,feature_names);z=self%transform(x)
  end function
  recursive subroutine fit_prefit_csc(self,x,estimator,feature_names)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    type(ieee_status_type)::status
    integer::cap
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(.not.associated(self%max_features_func).and..not.associated(self%max_features_csr_func), &
      'SelectFromModel CSC input requires a CSC max_features callback')
    cap=self%max_features
    if(associated(self%max_features_csc_func))cap=self%max_features_csc_func(x)
    call prepare_sparse_prefit(self,x%n_cols,cap,estimator,feature_names)
    call ieee_set_status(status)
  end subroutine
  function fit_transform_prefit_csc(self,x,estimator,feature_names)result(z)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,estimator,feature_names);z=self%transform(x)
  end function
  subroutine prepare_training_csr(self,x,estimator,feature_names)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    integer::cap
    call require(.not.associated(self%max_features_func).and..not.associated(self%max_features_csc_func), &
      'SelectFromModel CSR input requires a CSR max_features callback')
    cap=self%max_features
    if(associated(self%max_features_csr_func))cap=self%max_features_csr_func(x)
    call prepare_sparse_prefit(self,x%n_cols,cap,estimator,feature_names,training=.true.)
  end subroutine
  recursive subroutine fit_regression_csr(self,x,y,estimator,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_training_csr(self,x,estimator,feature_names)
    if(.not.self%prefit)then
      call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
      call require(x%n_rows>0.and.x%n_cols>0,'SelectFromModel training design must be nonempty')
      call require(size(y)==x%n_rows,'SelectFromModel target count mismatch')
      call require(all(ieee_is_finite(y)),'SelectFromModel target must be finite')
      work=csr_active_prefix(x)
      if(is_classifier(self%estimator_))then
        call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
          'SelectFromModel classifier label exceeds integer range')
        call require(all(modulo(y,1._dp)==0),'SelectFromModel classifier targets must be integral')
        call fit_classifier_sparse(self%estimator_,work,int(y),sample_weight)
      else
        call fit_regressor_sparse(self%estimator_,work,y,sample_weight)
      end if
    end if
    call ieee_set_status(status)
  end subroutine
  function fit_transform_regression_csr(self,x,y,estimator,sample_weight,feature_names)result(z)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,feature_names);z=self%transform(x)
  end function
  recursive subroutine fit_classification_csr(self,x,y,estimator,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_training_csr(self,x,estimator,feature_names)
    if(.not.self%prefit)then
      call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
      call require(x%n_rows>0.and.x%n_cols>0,'SelectFromModel training design must be nonempty')
      call require(size(y)==x%n_rows,'SelectFromModel target count mismatch')

      work=csr_active_prefix(x)
      if(is_classifier(self%estimator_))then

        call fit_classifier_sparse(self%estimator_,work,y,sample_weight)
      else
        call fit_regressor_sparse(self%estimator_,work,real(y,dp),sample_weight)
      end if
    end if
    call ieee_set_status(status)
  end subroutine
  function fit_transform_classification_csr(self,x,y,estimator,sample_weight,feature_names)result(z)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,feature_names);z=self%transform(x)
  end function
  subroutine prepare_training_csc(self,x,estimator,feature_names)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    integer::cap
    call require(.not.associated(self%max_features_func).and..not.associated(self%max_features_csr_func), &
      'SelectFromModel CSC input requires a CSC max_features callback')
    cap=self%max_features
    if(associated(self%max_features_csc_func))cap=self%max_features_csc_func(x)
    call prepare_sparse_prefit(self,x%n_cols,cap,estimator,feature_names,training=.true.)
  end subroutine
  recursive subroutine fit_regression_csc(self,x,y,estimator,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_training_csc(self,x,estimator,feature_names)
    if(.not.self%prefit)then
      call x%validate()
      call require(x%n_rows>0.and.x%n_cols>0,'SelectFromModel training design must be nonempty')
      call require(size(y)==x%n_rows,'SelectFromModel target count mismatch')
      call require(all(ieee_is_finite(y)),'SelectFromModel target must be finite')
      work=csr_from_csc(x)
      if(is_classifier(self%estimator_))then
        call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
          'SelectFromModel classifier label exceeds integer range')
        call require(all(modulo(y,1._dp)==0),'SelectFromModel classifier targets must be integral')
        call fit_classifier_sparse(self%estimator_,work,int(y),sample_weight)
      else
        call fit_regressor_sparse(self%estimator_,work,y,sample_weight)
      end if
    end if
    call ieee_set_status(status)
  end subroutine
  function fit_transform_regression_csc(self,x,y,estimator,sample_weight,feature_names)result(z)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,feature_names);z=self%transform(x)
  end function
  recursive subroutine fit_classification_csc(self,x,y,estimator,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_training_csc(self,x,estimator,feature_names)
    if(.not.self%prefit)then
      call x%validate()
      call require(x%n_rows>0.and.x%n_cols>0,'SelectFromModel training design must be nonempty')
      call require(size(y)==x%n_rows,'SelectFromModel target count mismatch')

      work=csr_from_csc(x)
      if(is_classifier(self%estimator_))then

        call fit_classifier_sparse(self%estimator_,work,y,sample_weight)
      else
        call fit_regressor_sparse(self%estimator_,work,real(y,dp),sample_weight)
      end if
    end if
    call ieee_set_status(status)
  end subroutine
  function fit_transform_classification_csc(self,x,y,estimator,sample_weight,feature_names)result(z)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,y,estimator,sample_weight,feature_names);z=self%transform(x)
  end function
  recursive subroutine fit_regressor_sparse(model,x,y,weights)
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::weights(:)
    type(composition_matrix)::input
    select type(model)
    class is(dense_transformer)
    input%sparse=x
    if(fit_composed(model,input,reshape(y,[size(y),1]),.true.,weights))return
    end select
    select type(model)
    type is(quantile_regressor);call model%fit(x,y,weights)
    type is(linear_svr);call model%fit(x,y,weights)
    type is(svr);call model%fit(x,y,weights)
    type is(nu_svr);call model%fit(x,y,weights)
    class is(decision_tree_regressor);call model%fit(x,y,weights)
    class is(random_forest_regressor);call model%fit(x,y,weights)
    type is(bagging_regressor);call model%fit(x,y,sample_weight=weights)
    type is(linear_regression);call model%fit(x,y,weights)
    type is(ridge);call model%fit(x,y,weights)
    class is(elastic_net_cv);call model%fit(x,y,weights)
    type is(elastic_net);call model%fit(x,y,weights)
    type is(lasso);call model%fit(x,y,weights)
    type is(huber_regressor);call model%fit(x,y,weights)
    type is(ransac_regressor);call model%fit(x,y,weights)
    class is(tweedie_regressor);call model%fit(x,y,weights)
    type is(sgd_regressor);call model%fit(x,y,weights)
    type is(passive_aggressive_regressor)
      call require(.not.present(weights),'PassiveAggressiveRegressor fit has no sample_weight in sklearn 1.6.1')
      call model%fit(x,y)
    type is(mlp_regressor)
      call require(.not.present(weights),'MLP fit has no sample_weight in sklearn 1.6.1')
      call model%fit(x,y)
    class default
      call require(.false.,'SelectFromModel unsupported sparse regressor base')
    end select
  end subroutine
  recursive subroutine fit_classifier_sparse(model,x,y,weights)
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::weights(:)
    type(composition_matrix)::input
    select type(model)
    class is(dense_transformer)
    input%sparse=x
    if(fit_composed(model,input,reshape(real(y,dp),[size(y),1]),.true.,weights))return
    end select
    select type(model)
    type is(linear_svc);call model%fit(x,y,weights)
    type is(svc);call model%fit(x,y,weights)
    type is(nu_svc);call model%fit(x,y,weights)
    class is(decision_tree_classifier);call model%fit(x,y,weights)
    class is(random_forest_classifier);call model%fit(x,y,weights)
    type is(bagging_classifier);call model%fit(x,y,sample_weight=weights)
    class is(logistic_regression);call model%fit(x,y,weights)
    type is(sgd_classifier);call model%fit(x,y,weights)
    type is(perceptron);call model%fit(x,y,weights)
    class is(multinomial_nb);call model%fit(x,y,weights)
    type is(passive_aggressive_classifier)
      call require(.not.present(weights),'PassiveAggressiveClassifier fit has no sample_weight in sklearn 1.6.1')
      call model%fit(x,y)
    type is(mlp_classifier)
      call require(.not.present(weights),'MLP fit has no sample_weight in sklearn 1.6.1')
      call model%fit(x,y)
    class default
      call require(.false.,'SelectFromModel unsupported sparse classifier base')
    end select
  end subroutine
  recursive subroutine fit_multioutput_csr(self,x,y,estimator,feature_names,sample_weight)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_training_csr(self,x,estimator,feature_names)
    if(.not.self%prefit)then
      call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
      call require(x%n_rows>0.and.x%n_cols>0,'SelectFromModel training design must be nonempty')
      call require(size(y,1)==x%n_rows.and.size(y,2)>0,'SelectFromModel target shape mismatch')
      call require(all(ieee_is_finite(y)),'SelectFromModel target must be finite')
      work=csr_active_prefix(x)
      call fit_matrix_sparse(self%estimator_,work,y,sample_weight)
    end if
    call ieee_set_status(status)
  end subroutine
  recursive subroutine fit_integer_matrix_csr(self,x,y,estimator,feature_names,sample_weight)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit_multioutput_csr(x,real(y,dp),estimator,feature_names,sample_weight)
  end subroutine
  function fit_transform_multioutput_csr(self,x,y,estimator,feature_names,sample_weight)result(z)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csr_matrix)::z
    call self%fit_multioutput_csr(x,y,estimator,feature_names,sample_weight);z=self%transform(x)
  end function
  function fit_transform_integer_matrix_csr(self,x,y,estimator,feature_names,sample_weight)result(z)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csr_matrix)::z
    call self%fit_integer_matrix_csr(x,y,estimator,feature_names,sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_multioutput_csc(self,x,y,estimator,feature_names,sample_weight)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_training_csc(self,x,estimator,feature_names)
    if(.not.self%prefit)then
      call x%validate()
      call require(x%n_rows>0.and.x%n_cols>0,'SelectFromModel training design must be nonempty')
      call require(size(y,1)==x%n_rows.and.size(y,2)>0,'SelectFromModel target shape mismatch')
      call require(all(ieee_is_finite(y)),'SelectFromModel target must be finite')
      work=csr_from_csc(x)
      call fit_matrix_sparse(self%estimator_,work,y,sample_weight)
    end if
    call ieee_set_status(status)
  end subroutine
  recursive subroutine fit_integer_matrix_csc(self,x,y,estimator,feature_names,sample_weight)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit_multioutput_csc(x,real(y,dp),estimator,feature_names,sample_weight)
  end subroutine
  function fit_transform_multioutput_csc(self,x,y,estimator,feature_names,sample_weight)result(z)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csr_matrix)::z
    call self%fit_multioutput_csc(x,y,estimator,feature_names,sample_weight);z=self%transform(x)
  end function
  function fit_transform_integer_matrix_csc(self,x,y,estimator,feature_names,sample_weight)result(z)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csr_matrix)::z
    call self%fit_integer_matrix_csc(x,y,estimator,feature_names,sample_weight);z=self%transform(x)
  end function
  recursive subroutine fit_matrix_sparse(model,x,y,weights)
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::weights(:)
    type(composition_matrix)::input
    select type(model)
    class is(dense_transformer)
    input%sparse=x
    if(fit_composed(model,input,y,.false.,weights))return
    end select
    select type(model)
      class is(decision_tree_regressor);call fit_matrix_regressor(model,x,y,weights)
      class is(random_forest_regressor);call fit_matrix_regressor(model,x,y,weights)
      type is(bagging_regressor);call fit_matrix_regressor(model,x,y,weights)
      class is(decision_tree_classifier);call fit_matrix_classifier(model,x,y,weights)
      class is(random_forest_classifier);call fit_matrix_classifier(model,x,y,weights)
      type is(bagging_classifier);call fit_matrix_classifier(model,x,y,weights)
    type is(linear_regression);call model%fit(x,y,weights)
    type is(ridge);call model%fit(x,y,weights)
    class is(elastic_net_cv);call model%fit(x,y,weights)
    type is(elastic_net);call model%fit(x,y,weights)
    type is(lasso);call model%fit(x,y,weights)
    type is(ransac_regressor);call model%fit(x,y,weights)
    type is(mlp_regressor)
      call require(.not.present(weights),'MLP fit has no sample_weight in sklearn 1.6.1')
      call model%fit(x,y)
    type is(mlp_classifier)
      call require(.not.present(weights),'MLP fit has no sample_weight in sklearn 1.6.1')
      call model%fit(x,selector_labels(y))
    class default
      call require(size(y,2)==1,'SelectFromModel unsupported joint sparse base')
      if(is_classifier(model))then
        block
          integer,allocatable::labels(:,:)
          labels=selector_labels(y);call fit_classifier_sparse(model,x,labels(:,1),weights)
        end block
      else
        call fit_regressor_sparse(model,x,y(:,1),weights)
      end if
    end select
  end subroutine
  recursive subroutine fit_prefit(self,x,estimator,feature_names)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    class(*), optional, intent(in) :: estimator
    type(feature_string), optional, intent(in) :: feature_names(:)
    call require(self%prefit,'SelectFromModel requires targets unless prefit=true')
    call prepare(self,x,estimator,feature_names)
  end subroutine
  logical function is_classifier(model) result(classifier)
    class(*), intent(in) :: model
    classifier=base_supported(model,.true.)
    select type(model)
    class is(dense_transformer);classifier=model%bridge_kind()==1
    type is(bagging_classifier);classifier=.true.
    class is(random_forest_classifier)
      classifier=.true.
    type is(gradient_boosting_classifier)
      classifier=.true.
    end select
  end function
  recursive subroutine fit_regressor_model(model,x,y,sample_weight)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp) :: weights(size(y))
    type(composition_matrix)::input
    select type(model)
    class is(dense_transformer)
    input%dense=x
    if(fit_composed(model,input,reshape(y,[size(y),1]),.true.,sample_weight))return
    end select
    select type(model)
    type is(bagging_regressor);call model%fit(x,y,sample_weight=sample_weight)
    type is(linear_regression)
      call weighted_fit(0._dp)
    type is(ridge)
      call weighted_fit(model%alpha)
    class is(elastic_net_cv)
      if(present(sample_weight))then;call model%fit(x,y,sample_weight)
      else;call model%fit(x,y);end if
    type is(elastic_net)
      if(present(sample_weight))then;call model%fit(x,y,sample_weight)
      else;call model%fit(x,y);end if
    type is(lasso)
      if(present(sample_weight))then;call model%fit(x,y,sample_weight)
      else;call model%fit(x,y);end if
    class is(random_forest_regressor)
      call model%fit(x,y,sample_weight)
    type is(gradient_boosting_regressor)
      call model%fit(x,y,sample_weight)
    type is(adaboost_regressor)
      call model%fit(x,y,sample_weight)
    class default
      call train_regressor(model,x,y,sample_weight)
    end select
  contains
    subroutine weighted_fit(alpha)
      real(dp), intent(in) :: alpha
      weights=1
      if(present(sample_weight)) then
        call require(size(sample_weight)==size(y),'SelectFromModel weight count mismatch')
        weights=sample_weight
      end if
      call require(all(ieee_is_finite(weights)),'SelectFromModel weights must be finite')
      select type(model)
      class is(linear_regression)
        call weighted_linear(model,x,y,weights,alpha)
      end select
    end subroutine
  end subroutine
  recursive subroutine fit_classifier_model(model,x,y,sample_weight)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(composition_matrix)::input
    select type(model)
    class is(dense_transformer)
    input%dense=x
    if(fit_composed(model,input,reshape(real(y,dp),[size(y),1]),.true.,sample_weight))return
    end select
    select type(model)
    type is(bagging_classifier);call model%fit(x,y,sample_weight=sample_weight)
    class is(random_forest_classifier)
      call model%fit(x,y,sample_weight)
    type is(gradient_boosting_classifier)
      call model%fit(x,y,sample_weight)
    class default
      call train_classifier(model,x,y,sample_weight)
    end select
  end subroutine
  subroutine reset_incremental(model)
    class(*), intent(inout) :: model
    type(categorical_nb)::categorical
    type(gaussian_nb)::bayes
    type(multinomial_nb)::multinomial
    type(bernoulli_nb)::bernoulli
    type(complement_nb)::complement
    call reset_sgd_fit(model)
    call reset_mlp_fit(model)
    call reset_boosting_fit(model)
    call reset_forest_fit(model)
    call reset_hist_boosting_fit(model);call reset_bagging_fit(model)
    call reset_svm_regression_clone(model)
    select type(model)
    class is(dense_transformer);call model%bridge_reset()
    type is(svc);call reset_svc_fit(model)
    type is(nu_svc);call reset_nu_svc_fit(model)
    end select
    select type(model)
    class is(elastic_net)
      if(allocated(model%coef_))deallocate(model%coef_)
      if(allocated(model%coef_matrix_))deallocate(model%coef_matrix_)
      model%intercept_=0;model%matrix_target_=.false.
    type is(categorical_nb)
      categorical%alpha=model%alpha;categorical%force_alpha=model%force_alpha
      categorical%fit_prior=model%fit_prior;categorical%min_categories=model%min_categories
      if(allocated(model%class_prior))categorical%class_prior=model%class_prior
      if(allocated(model%min_categories_per_feature))categorical%min_categories_per_feature=model%min_categories_per_feature
      model=categorical
    type is(gaussian_nb)
      bayes%var_smoothing=model%var_smoothing
      if(allocated(model%priors))bayes%priors=model%priors
      model=bayes
    type is(multinomial_nb)
      call copy_nb_parameters(model,multinomial);model=multinomial
    type is(bernoulli_nb)
      call copy_nb_parameters(model,bernoulli)
      bernoulli%binarize=model%binarize;bernoulli%binarize_threshold=model%binarize_threshold
      model=bernoulli
    type is(complement_nb)
      call copy_nb_parameters(model,complement);complement%norm=model%norm
      model=complement
    end select
  end subroutine
  subroutine copy_nb_parameters(source,destination)
    class(multinomial_nb),intent(in)::source
    class(multinomial_nb),intent(inout)::destination
    destination%alpha=source%alpha;destination%fit_prior=source%fit_prior
    destination%force_alpha=source%force_alpha
    if(allocated(source%alpha_per_feature))destination%alpha_per_feature=source%alpha_per_feature
    if(allocated(source%class_prior))destination%class_prior=source%class_prior
  end subroutine
  recursive subroutine fit_regression(self,x,y,estimator,sample_weight,feature_names)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    class(*), optional, intent(in) :: estimator
    real(dp), optional, intent(in) :: sample_weight(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    call prepare(self,x,estimator,feature_names)
    if(.not.self%prefit) then
      call feature_shape(x,size(y));call require(all(ieee_is_finite(y)),'SelectFromModel target must be finite')
      if(is_classifier(self%estimator_)) then
        call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
          'SelectFromModel classifier label exceeds integer range')
        call require(all(modulo(y,1._dp)==0),'SelectFromModel classifier targets must be integral')
        call fit_classifier_model(self%estimator_,x,int(y),sample_weight)
      else
        call fit_regressor_model(self%estimator_,x,y,sample_weight)
      end if
    end if
  end subroutine
  recursive subroutine fit_classification(self,x,y,estimator,sample_weight,feature_names)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    class(*), optional, intent(in) :: estimator
    real(dp), optional, intent(in) :: sample_weight(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    call prepare(self,x,estimator,feature_names)
    if(.not.self%prefit) then
      call feature_shape(x,size(y))
      if(is_classifier(self%estimator_)) then
        call fit_classifier_model(self%estimator_,x,y,sample_weight)
      else
        call fit_regressor_model(self%estimator_,x,real(y,dp),sample_weight)
      end if
    end if
  end subroutine
  function selector_labels(y) result(labels)
    real(dp),intent(in)::y(:,:)
    integer,allocatable::labels(:,:)
    call check_x(y)
    call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
      'SelectFromModel classifier label exceeds integer range')
    call require(all(modulo(y,1._dp)==0),'SelectFromModel classifier targets must be integral')
    labels=int(y)
  end function
  recursive subroutine fit_multioutput(self,x,y,estimator,feature_names,sample_weight)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:,:)
    class(*), optional, intent(in) :: estimator
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    integer,allocatable::labels(:,:)
    type(composition_matrix)::input
    call prepare(self,x,estimator,feature_names)
    if(.not.self%prefit) then
      select type(base=>self%estimator_)
      class is(dense_transformer)
      input%dense=x
      if(fit_composed(self%estimator_,input,y,.false.,sample_weight))return
      end select
      select type(model=>self%estimator_)
      class is(decision_tree_regressor);call fit_matrix_regressor(model,x,y,sample_weight)
      class is(random_forest_regressor);call fit_matrix_regressor(model,x,y,sample_weight)
      type is(bagging_regressor);call fit_matrix_regressor(model,x,y,sample_weight)
      class is(decision_tree_classifier);call fit_matrix_classifier(model,x,y,sample_weight)
      class is(random_forest_classifier);call fit_matrix_classifier(model,x,y,sample_weight)
      type is(bagging_classifier);call fit_matrix_classifier(model,x,y,sample_weight)
      type is(linear_regression)
        call model%fit(x,y,sample_weight)
      type is(ridge)
        call model%fit(x,y,sample_weight)
      class is(elastic_net_cv)
        call model%fit(x,y,sample_weight)
      type is(elastic_net)
        call model%fit(x,y,sample_weight)
      type is(lasso)
        call model%fit(x,y,sample_weight)
      type is(ransac_regressor)
        call model%fit(x,y,sample_weight)
      type is(mlp_regressor)
        call require(.not.present(sample_weight),'MLP fit has no sample_weight in sklearn 1.6.1')
        call model%fit(x,y)
      type is(mlp_classifier)
        call require(.not.present(sample_weight),'MLP fit has no sample_weight in sklearn 1.6.1')
        call model%fit(x,selector_labels(y))
      class is(multi_task_elastic_net)
        call require(.not.present(sample_weight),'multi-task fit has no sample_weight in sklearn 1.6.1')
        ! A copied warm-start state must not alter sklearn clone semantics.
        if(allocated(model%coef_)) deallocate(model%coef_)
        call model%fit(x,y)
      class default
        call require(size(y,2)==1,'SelectFromModel joint matrix targets require a native multi-task or MLP estimator')
        if(is_classifier(model))then
          labels=selector_labels(y);call fit_classifier_model(model,x,labels(:,1),sample_weight)
        else
          call fit_regressor_model(model,x,y(:,1),sample_weight)
        end if
      end select
    end if
  end subroutine
  recursive subroutine fit_integer_matrix(self,x,y,estimator,feature_names,sample_weight)
    class(select_from_model),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit_multioutput(x,real(y,dp),estimator,feature_names,sample_weight)
  end subroutine
  subroutine check_partial_estimator(self)
    class(select_from_model),intent(in)::self
    if(allocated(self%estimator_))then
      call available(self%estimator_)
    else
      call require(allocated(self%estimator),'SelectFromModel estimator is unallocated')
      call available(self%estimator)
    end if
  contains
    subroutine available(model)
      class(*),intent(in)::model
      select type(model)
      type is(sgd_regressor)
      type is(sgd_classifier)
      type is(mlp_classifier)
        call require(model%solver/='lbfgs','L-BFGS MLPClassifier has no partial_fit')
      type is(mlp_regressor)
        ! Source 1.6.1 exposes the bound solver-check method without calling
        ! it, so the regressor also exposes L-BFGS partial_fit.
      type is(categorical_nb)
      type is(gaussian_nb)
      class is(multinomial_nb)
      type is(perceptron)
      type is(passive_aggressive_classifier)
      type is(passive_aggressive_regressor)
      class default
        call require(.false.,'SelectFromModel base has no native partial_fit')
      end select
    end subroutine
  end subroutine
  subroutine partial_classifier(model,x,y,classes,sample_weight)
    class(*),intent(inout)::model
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    select type(model)
    type is(categorical_nb)
      call model%partial_fit(x,y,classes,sample_weight)
    type is(gaussian_nb)
      call model%partial_fit(x,y,classes,sample_weight)
    class is(multinomial_nb)
      call model%partial_fit(x,y,classes,sample_weight)
    type is(sgd_classifier)
      call model%partial_fit(x,y,classes,sample_weight)
    type is(perceptron)
      call model%partial_fit(x,y,classes,sample_weight)
    type is(passive_aggressive_classifier)
      call require(.not.present(sample_weight),'PassiveAggressiveClassifier partial_fit has no sample_weight')
      call model%partial_fit(x,y,classes)
    type is(mlp_classifier)
      call require(.not.present(sample_weight),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
      call model%partial_fit(x,y,classes)
    class default
      call require(.false.,'SelectFromModel partial_fit target/model mismatch')
    end select
  end subroutine
  subroutine partial_regressor(model,x,y,classes,sample_weight)
    class(*),intent(inout)::model
    real(dp),intent(in)::x(:,:),y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(.not.present(classes),'regressor partial_fit has no classes parameter')
    select type(model)
    type is(sgd_regressor)
      call model%partial_fit(x,y,sample_weight)
    type is(passive_aggressive_regressor)
      call require(.not.present(sample_weight),'PassiveAggressiveRegressor partial_fit has no sample_weight')
      call model%partial_fit(x,y)
    type is(mlp_regressor)
      call require(.not.present(sample_weight),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
      call model%partial_fit(x,y)
    class default
      call require(.false.,'SelectFromModel partial_fit target/model mismatch')
    end select
  end subroutine
  subroutine partial_fit_regression(self,x,y,sample_weight,feature_names,classes)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    integer,optional,intent(in)::classes(:)
    integer,allocatable::target(:,:)
    call check_partial_estimator(self)
    call prepare(self,x,feature_names=feature_names,incremental=.true.)
    if(.not.self%prefit) then
      if(is_classifier(self%estimator_))then
        target=selector_labels(reshape(y,[size(y),1]))
        call partial_classifier(self%estimator_,x,target(:,1),classes,sample_weight)
      else
        call partial_regressor(self%estimator_,x,y,classes,sample_weight)
      end if
    end if
  end subroutine
  subroutine partial_fit_classification(self,x,y,classes,sample_weight,feature_names)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    integer, optional, intent(in) :: classes(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    call check_partial_estimator(self)
    call prepare(self,x,feature_names=feature_names,incremental=.true.)
    if(.not.self%prefit) then
      if(is_classifier(self%estimator_))then
        call partial_classifier(self%estimator_,x,y,classes,sample_weight)
      else
        call partial_regressor(self%estimator_,x,real(y,dp),classes,sample_weight)
      end if
    end if
  end subroutine
  subroutine partial_fit_multioutput(self,x,y,classes,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer,allocatable::labels(:,:)
    call check_partial_estimator(self)
    call prepare(self,x,feature_names=feature_names,incremental=.true.)
    if(.not.self%prefit)then
      select type(model=>self%estimator_)
      type is(mlp_regressor)
        call require(.not.present(sample_weight),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
        call require(.not.present(classes),'MLPRegressor partial_fit has no classes parameter')
        call model%partial_fit(x,y)
      type is(mlp_classifier)
        call require(.not.present(sample_weight),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
        call model%partial_fit(x,selector_labels(y),classes)
      class default
        call require(size(y,2)==1,'SelectFromModel incremental base requires a vector or column target')
        if(is_classifier(model))then
          labels=selector_labels(y)
          call partial_classifier(model,x,labels(:,1),classes,sample_weight)
        else
          call partial_regressor(model,x,y(:,1),classes,sample_weight)
        end if
      end select
    end if
  end subroutine
  subroutine partial_fit_integer_matrix(self,x,y,classes,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    call self%partial_fit_multioutput(x,real(y,dp),classes,sample_weight,feature_names)
  end subroutine
  subroutine prepare_incremental_csr(self,x,feature_names)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(feature_string),allocatable::names(:)
    call check_partial_estimator(self)
    if(.not.allocated(self%estimator_))then
      if(self%prefit)then
        call prepare_training_csr(self,x)
      else
        call prepare_training_csr(self,x,feature_names=feature_names)
      end if
    else if(.not.self%prefit)then
      call require(x%n_cols==self%n_features_in_,'SelectFromModel partial_fit feature count mismatch')
      if(present(feature_names))names=self%get_feature_names_out(feature_names)
    end if
  end subroutine
  function partial_design_csr(x,rows)result(work)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::rows
    type(csr_matrix)::work
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    call require(x%n_rows>0.and.x%n_cols>0,'SelectFromModel partial_fit design must be nonempty')
    call require(x%n_rows==rows,'SelectFromModel partial_fit target count mismatch')
    work=csr_active_prefix(x)
  end function
  subroutine partial_fit_regression_csr(self,x,y,sample_weight,feature_names,classes)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_incremental_csr(self,x,feature_names)
    if(.not.self%prefit)then
      work=partial_design_csr(x,size(y))
      if(is_classifier(self%estimator_))then
        block
          integer,allocatable::labels(:,:)
          labels=selector_labels(reshape(y,[size(y),1]));call partial_classifier_sparse(self%estimator_,work,labels(:,1),classes,sample_weight)
        end block
      else
        call partial_regressor_sparse(self%estimator_,work,y,classes,sample_weight)
      end if
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine partial_fit_classification_csr(self,x,y,classes,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_incremental_csr(self,x,feature_names)
    if(.not.self%prefit)then
      work=partial_design_csr(x,size(y))
      if(is_classifier(self%estimator_))then
        call partial_classifier_sparse(self%estimator_,work,y,classes,sample_weight)
      else
        call partial_regressor_sparse(self%estimator_,work,real(y,dp),classes,sample_weight)
      end if
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine partial_fit_multioutput_csr(self,x,y,classes,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_incremental_csr(self,x,feature_names)
    if(.not.self%prefit)then
      work=partial_design_csr(x,size(y,1));call check_x(y)
      select type(model=>self%estimator_)
      type is(mlp_regressor)
        call require(.not.present(classes),'MLPRegressor partial_fit has no classes parameter')
        call require(.not.present(sample_weight),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
        call model%partial_fit(work,y)
      type is(mlp_classifier)
        call require(.not.present(sample_weight),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
        call model%partial_fit(work,selector_labels(y),classes)
      class default
        call require(size(y,2)==1,'SelectFromModel incremental base requires a vector or column target')
        if(is_classifier(model))then
          block
            integer,allocatable::labels(:,:)
            labels=selector_labels(y);call partial_classifier_sparse(model,work,labels(:,1),classes,sample_weight)
          end block
        else
          call partial_regressor_sparse(model,work,y(:,1),classes,sample_weight)
        end if
      end select
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine partial_fit_integer_matrix_csr(self,x,y,classes,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    call self%partial_fit_multioutput_csr(x,real(y,dp),classes,sample_weight,feature_names)
  end subroutine
  subroutine prepare_incremental_csc(self,x,feature_names)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(feature_string),allocatable::names(:)
    call check_partial_estimator(self)
    if(.not.allocated(self%estimator_))then
      if(self%prefit)then
        call prepare_training_csc(self,x)
      else
        call prepare_training_csc(self,x,feature_names=feature_names)
      end if
    else if(.not.self%prefit)then
      call require(x%n_cols==self%n_features_in_,'SelectFromModel partial_fit feature count mismatch')
      if(present(feature_names))names=self%get_feature_names_out(feature_names)
    end if
  end subroutine
  function partial_design_csc(x,rows)result(work)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::rows
    type(csr_matrix)::work
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'SelectFromModel partial_fit design must be nonempty')
    call require(x%n_rows==rows,'SelectFromModel partial_fit target count mismatch')
    work=csr_from_csc(x)
  end function
  subroutine partial_fit_regression_csc(self,x,y,sample_weight,feature_names,classes)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_incremental_csc(self,x,feature_names)
    if(.not.self%prefit)then
      work=partial_design_csc(x,size(y))
      if(is_classifier(self%estimator_))then
        block
          integer,allocatable::labels(:,:)
          labels=selector_labels(reshape(y,[size(y),1]));call partial_classifier_sparse(self%estimator_,work,labels(:,1),classes,sample_weight)
        end block
      else
        call partial_regressor_sparse(self%estimator_,work,y,classes,sample_weight)
      end if
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine partial_fit_classification_csc(self,x,y,classes,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_incremental_csc(self,x,feature_names)
    if(.not.self%prefit)then
      work=partial_design_csc(x,size(y))
      if(is_classifier(self%estimator_))then
        call partial_classifier_sparse(self%estimator_,work,y,classes,sample_weight)
      else
        call partial_regressor_sparse(self%estimator_,work,real(y,dp),classes,sample_weight)
      end if
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine partial_fit_multioutput_csc(self,x,y,classes,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call prepare_incremental_csc(self,x,feature_names)
    if(.not.self%prefit)then
      work=partial_design_csc(x,size(y,1));call check_x(y)
      select type(model=>self%estimator_)
      type is(mlp_regressor)
        call require(.not.present(classes),'MLPRegressor partial_fit has no classes parameter')
        call require(.not.present(sample_weight),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
        call model%partial_fit(work,y)
      type is(mlp_classifier)
        call require(.not.present(sample_weight),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
        call model%partial_fit(work,selector_labels(y),classes)
      class default
        call require(size(y,2)==1,'SelectFromModel incremental base requires a vector or column target')
        if(is_classifier(model))then
          block
            integer,allocatable::labels(:,:)
            labels=selector_labels(y);call partial_classifier_sparse(model,work,labels(:,1),classes,sample_weight)
          end block
        else
          call partial_regressor_sparse(model,work,y(:,1),classes,sample_weight)
        end if
      end select
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine partial_fit_integer_matrix_csc(self,x,y,classes,sample_weight,feature_names)
    class(select_from_model),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    call self%partial_fit_multioutput_csc(x,real(y,dp),classes,sample_weight,feature_names)
  end subroutine
  subroutine partial_classifier_sparse(model,x,y,classes,weights)
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::weights(:)
    select type(model)
    class is(multinomial_nb);call model%partial_fit(x,y,classes,weights)
    type is(sgd_classifier);call model%partial_fit(x,y,classes,weights)
    type is(perceptron);call model%partial_fit(x,y,classes,weights)
    type is(passive_aggressive_classifier)
      call require(.not.present(weights),'PassiveAggressiveClassifier partial_fit has no sample_weight')
      call model%partial_fit(x,y,classes)
    type is(mlp_classifier)
      call require(.not.present(weights),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
      call model%partial_fit(x,y,classes)
    class default
      call require(.false.,'SelectFromModel unsupported sparse incremental classifier')
    end select
  end subroutine
  subroutine partial_regressor_sparse(model,x,y,classes,weights)
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    integer,optional,intent(in)::classes(:)
    real(dp),optional,intent(in)::weights(:)
    call require(.not.present(classes),'regressor partial_fit has no classes parameter')
    select type(model)
    type is(sgd_regressor);call model%partial_fit(x,y,weights)
    type is(passive_aggressive_regressor)
      call require(.not.present(weights),'PassiveAggressiveRegressor partial_fit has no sample_weight')
      call model%partial_fit(x,y)
    type is(mlp_regressor)
      call require(.not.present(weights),'MLP partial_fit has no sample_weight in sklearn 1.6.1')
      call model%partial_fit(x,y)
    class default
      call require(.false.,'SelectFromModel unsupported sparse incremental regressor')
    end select
  end subroutine
  function transform_csr(self,x)result(z)
    class(select_from_model),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z,work
    logical,allocatable::mask(:)
    integer,allocatable::mapping(:)
    type(ieee_status_type)::status
    integer::i,k,n,j
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    if(.not.allows_nan(self))call require(all(ieee_is_finite(x%data)),'SelectFromModel transform contains nonfinite values')
    mask=self%get_support();work=csr_active_prefix(x)
    call require(work%n_rows>0.and.work%n_cols>0,'SelectFromModel selector X must be nonempty')
    call require(work%n_cols==size(mask),'SelectFromModel selector feature count mismatch')
    allocate(mapping(size(mask)));mapping=0;j=0
    do i=1,size(mask);if(mask(i))then;j=j+1;mapping(i)=j;end if;end do
    n=count(mask(work%indices));z%n_rows=work%n_rows;z%n_cols=count(mask)
    allocate(z%indptr(z%n_rows+1),z%indices(n),z%data(n));n=1;z%indptr(1)=1
    do i=1,z%n_rows
      do k=work%indptr(i),work%indptr(i+1)-1
        if(.not.mask(work%indices(k)))cycle
        z%indices(n)=mapping(work%indices(k));z%data(n)=work%data(k);n=n+1
      end do
      z%indptr(i+1)=n
    end do
    call ieee_set_status(status)
  end function
  function transform_csc(self,x)result(z)
    class(select_from_model),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::z,rows
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    rows=csr_from_csc(x);z=transform_csr(self,rows)
    call ieee_set_status(status)
  end function
  function inverse_csc(self,x)result(z)
    class(select_from_model),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csc_matrix)::z
    logical,allocatable::mask(:)
    type(ieee_status_type)::status
    integer::j,k,n
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    mask=self%get_support();call x%validate()
    call require(count(mask)>0.and.x%n_cols==count(mask),'inverse feature count mismatch')
    z%n_rows=x%n_rows;z%n_cols=size(mask)
    allocate(z%indptr(z%n_cols+1));z%indices=x%indices(:x%nnz());z%data=x%data(:x%nnz());k=1;n=1
    do j=1,size(mask)
      z%indptr(j)=n
      if(mask(j))then
        n=n+x%indptr(k+1)-x%indptr(k);k=k+1
      end if
    end do
    z%indptr(z%n_cols+1)=n
    call ieee_set_status(status)
  end function
  function inverse_csr(self,x)result(z)
    class(select_from_model),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csc_matrix)::z,columns
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    work=csr_active_prefix(x);columns=csc_from_csr(work);z=inverse_csc(self,columns)
    call ieee_set_status(status)
  end function
  function transform(self,x) result(z)
    class(select_from_model), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    integer, allocatable :: indices(:)
    logical, allocatable :: mask(:)
    integer :: i
    call feature_shape(x)
    if(.not.allows_nan(self))call check_x(x)
    mask=self%get_support()
    call require(size(x,2)==size(mask),'SelectFromModel transform feature count mismatch')
    indices=pack([(i,i=1,size(mask))],mask);z=x(:,indices)
  end function
  function inverse_transform(self,x) result(z)
    class(select_from_model), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    integer, allocatable :: indices(:)
    logical, allocatable :: mask(:)
    integer :: i
    call check_x(x)
    mask=self%get_support();indices=pack([(i,i=1,size(mask))],mask)
    call require(size(x,2)==size(indices),'SelectFromModel inverse feature count mismatch')
    allocate(z(size(x,1),size(mask)));z=0;z(:,indices)=x
  end function
  function get_feature_names_out(self,input_features) result(names)
    class(select_from_model), intent(in) :: self
    type(feature_string), optional, intent(in) :: input_features(:)
    type(feature_string), allocatable :: names(:),input(:)
    logical, allocatable :: mask(:)
    character(32) :: number
    integer :: i
    call require(allocated(self%estimator_),'SelectFromModel feature names require fit')
    mask=self%get_support();allocate(input(size(mask)))
    if(present(input_features)) then
      call require(size(input_features)==size(mask),'SelectFromModel feature name count mismatch')
      do i=1,size(mask)
        call require(allocated(input_features(i)%text),'SelectFromModel feature name is unallocated')
        if(allocated(self%feature_names_in_)) then
          call require(len(input_features(i)%text)==len(self%feature_names_in_(i)%text), &
            'SelectFromModel input feature names differ')
          call require(input_features(i)%text==self%feature_names_in_(i)%text, &
            'SelectFromModel input feature names differ')
        end if
      end do
      input=input_features
    else if(allocated(self%feature_names_in_)) then
      input=self%feature_names_in_
    else
      do i=1,size(mask)
        write(number,'(i0)') i-1;input(i)%text='x'//trim(number)
      end do
    end if
    names=pack(input,mask)
  end function
  function fit_transform_prefit(self,x,estimator,feature_names) result(z)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    class(*), optional, intent(in) :: estimator
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp), allocatable :: z(:,:)
    call self%fit_prefit(x,estimator,feature_names);z=self%transform(x)
  end function
  function fit_transform_regression(self,x,y,estimator,sample_weight,feature_names) result(z)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    class(*), optional, intent(in) :: estimator
    real(dp), optional, intent(in) :: sample_weight(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp), allocatable :: z(:,:)
    call self%fit_regression(x,y,estimator,sample_weight,feature_names);z=self%transform(x)
  end function
  function fit_transform_classification(self,x,y,estimator,sample_weight,feature_names) result(z)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    class(*), optional, intent(in) :: estimator
    real(dp), optional, intent(in) :: sample_weight(:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp), allocatable :: z(:,:)
    call self%fit_classification(x,y,estimator,sample_weight,feature_names);z=self%transform(x)
  end function
  function fit_transform_multioutput(self,x,y,estimator,feature_names,sample_weight) result(z)
    class(select_from_model), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:,:)
    class(*), optional, intent(in) :: estimator
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp), allocatable :: z(:,:)
    call self%fit_multioutput(x,y,estimator,feature_names,sample_weight);z=self%transform(x)
  end function
  function fit_transform_integer_matrix(self,x,y,estimator,feature_names,sample_weight) result(z)
    class(select_from_model),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::z(:,:)
    call self%fit_integer_matrix(x,y,estimator,feature_names,sample_weight);z=self%transform(x)
  end function
end module
