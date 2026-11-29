! Typed matrix-estimator adapters for sklearn model-selection contracts (BSD reference).
! Native storage, explicit base-estimator argument and registry are MIT integration.
module sklearn_matrix_models
 use sklearn_common,only:dp,require
 use sklearn_search_adapters,only:reset_search_clone
 use sklearn_multioutput,only:multi_output_classifier,multi_output_regressor,classifier_chain,regressor_chain, &
  multioutput_probability,label_set
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_linear_model,only:linear_regression,ridge
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_multitask,only:multi_task_elastic_net,multi_task_lasso
 use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor,tree_probability
 use sklearn_ensemble,only:random_forest_classifier,random_forest_regressor
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_negative_inf
 implicit none
 private
 public::matrix_model_classifier,matrix_model_pairwise,matrix_model_fit,matrix_model_predict,matrix_model_score
 public::matrix_integer_labels,matrix_model_response,matrix_prediction,label_set,multioutput_probability
 public::matrix_model_check_scoring
 type::matrix_prediction
  real(dp),allocatable::values(:,:)
  type(multioutput_probability),allocatable::outputs(:)
  type(label_set),allocatable::classes(:)
  integer,allocatable::array_classes(:)
  logical::vector_response=.false.
 end type
contains
 subroutine matrix_model_check_scoring(model)
  class(*),intent(in)::model
  ! sklearn 1.6.1 check_scoring(None) fails while constructing metadata requests
  ! for these exact classes. Explicit named scoring and CV subclasses work.
  select type(model)
  type is(multi_task_elastic_net)
   call require(.false.,'Source MultiTaskElasticNet automatic CV scoring has invalid check_input metadata')
  type is(multi_task_lasso)
   call require(.false.,'Source MultiTaskLasso automatic CV scoring has invalid check_input metadata')
  end select
 end subroutine
 function matrix_integer_labels(y) result(labels)
  real(dp),intent(in)::y(:,:)
  integer,allocatable::labels(:,:)
  call require(all(ieee_is_finite(y)),'matrix labels must be finite')
  call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
   'matrix labels exceed default integer range')
  call require(all(y==anint(y)),'classification matrix labels must be integral')
  labels=int(y)
 end function
 logical function matrix_model_classifier(model) result(value)
  class(*),intent(in)::model
  value=.false.
  select type(model)
  type is(multi_output_classifier);value=.true.
  type is(classifier_chain);value=.true.
  type is(one_vs_rest_classifier);value=.true.
  class is(decision_tree_classifier);value=.true.
  class is(random_forest_classifier);value=.true.
  end select
 end function
 logical function matrix_model_pairwise(model) result(value)
  class(*),intent(in)::model
  value=.false.
  select type(model)
  type is(kernel_ridge);value=model%kernel=='precomputed'
  end select
 end function
 subroutine matrix_model_fit(model,x,y,weights,base_estimator)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),optional,intent(in)::weights(:)
  class(*),optional,intent(in)::base_estimator
  class(*),allocatable::base
  integer,allocatable::labels(:,:)
  call reset_search_clone(model)
  if(present(base_estimator)) then
   allocate(base,source=base_estimator);call reset_search_clone(base)
  end if
  if(matrix_model_classifier(model)) labels=matrix_integer_labels(y)
  select type(model)
  type is(multi_output_classifier)
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,labels,base,weights)
  type is(classifier_chain)
   call require(.not.present(weights),'classifier-chain CV fit weights require metadata routing, which is unbound')
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,labels,base,weights)
  type is(one_vs_rest_classifier)
   call require(.not.present(weights),'OVR CV fit weights require metadata routing, which is unbound')
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,labels,base,weights)
  type is(multi_output_regressor)
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,y,base,weights)
  type is(regressor_chain)
   call require(allocated(base),'matrix CV wrapper requires matrix_base_estimator')
   call model%fit(x,y,base,weights)
  type is(linear_regression);call model%fit(x,y,weights)
  type is(ridge);call model%fit(x,y,weights)
  type is(kernel_ridge);call model%fit(x,y,weights)
  type is(gaussian_process_regressor)
   call require(.not.present(weights),'GPR fit does not accept sample_weight')
   call model%fit(x,y)
  class is(multi_task_elastic_net)
   call require(.not.present(weights),'multi-task fit does not accept sample_weight')
   if(allocated(model%coef_)) deallocate(model%coef_)
   if(allocated(model%intercept_)) deallocate(model%intercept_)
   call model%fit(x,y)
  class is(decision_tree_classifier);call model%fit(x,labels,weights)
  class is(decision_tree_regressor);call model%fit(x,y,weights)
  class is(random_forest_classifier);call model%fit(x,labels,weights)
  class is(random_forest_regressor);call model%fit(x,y,weights)
  class default;call require(.false.,'estimator has no native matrix fit adapter')
  end select
 end subroutine
 function matrix_model_predict(model,x) result(values)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::values(:,:)
  select type(model)
  type is(multi_output_regressor);values=model%predict(x)
  type is(regressor_chain);values=model%predict(x)
  type is(multi_output_classifier);values=real(model%predict(x),dp)
  type is(classifier_chain);values=real(model%predict(x),dp)
  type is(one_vs_rest_classifier)
   if(model%multilabel_) then
    values=real(model%predict_indicator(x),dp)
   else
    values=reshape(real(model%predict(x),dp),[size(x,1),1])
   end if
  type is(linear_regression);values=model%predict_matrix(x)
  type is(ridge);values=model%predict_matrix(x)
  type is(kernel_ridge);values=model%predict_multi(x)
  type is(gaussian_process_regressor);values=model%predict_multi(x)
  class is(multi_task_elastic_net);values=model%predict(x)
  class is(decision_tree_classifier);values=real(model%predict_multi(x),dp)
  class is(decision_tree_regressor);values=model%predict_multi(x)
  class is(random_forest_classifier);values=real(model%predict_multi(x),dp)
  class is(random_forest_regressor);values=model%predict_multi(x)
  class default;call require(.false.,'estimator has no native matrix predict adapter')
  end select
 end function
 real(dp) function matrix_model_score(model,x,y) result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  integer,allocatable::labels(:,:)
  value=0
  if(matrix_model_classifier(model)) labels=matrix_integer_labels(y)
  select type(model)
  type is(multi_output_regressor);value=model%score(x,y)
  type is(regressor_chain);value=model%score(x,y)
  type is(multi_output_classifier);value=model%score(x,labels)
  type is(classifier_chain);value=model%score(x,labels)
  type is(one_vs_rest_classifier);value=model%score(x,labels)
  type is(linear_regression);value=model%score(x,y)
  type is(ridge);value=model%score(x,y)
  type is(kernel_ridge);value=model%score(x,y)
  type is(gaussian_process_regressor);value=model%score(x,y)
  class is(multi_task_elastic_net);value=model%score(x,y)
  class is(decision_tree_classifier);value=model%score(x,labels)
  class is(decision_tree_regressor);value=model%score(x,y)
  class is(random_forest_classifier);value=model%score(x,labels)
  class is(random_forest_regressor);value=model%score(x,y)
  class default;call require(.false.,'estimator has no native matrix score adapter')
  end select
 end function
 subroutine quiet_log(values)
  real(dp),intent(inout)::values(:,:)
  integer::i,j
  do j=1,size(values,2)
   do i=1,size(values,1)
    if(ieee_is_nan(values(i,j))) then
     values(i,j)=ieee_value(0._dp,ieee_quiet_nan)
    else if(values(i,j)<0) then
     values(i,j)=ieee_value(0._dp,ieee_quiet_nan)
    else if(values(i,j)==0) then
     values(i,j)=ieee_value(0._dp,ieee_negative_inf)
    else
     values(i,j)=log(values(i,j))
    end if
   end do
  end do
 end subroutine
 function matrix_model_response(model,x,method) result(result)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  character(*),intent(in)::method
  type(matrix_prediction)::result
  type(tree_probability),allocatable::prob(:)
  integer::j
  if(method=='predict') then
   result%values=matrix_model_predict(model,x)
   select type(model)
   type is(ridge);result%vector_response=size(result%values,2)==1
   type is(gaussian_process_regressor);result%vector_response=size(result%values,2)==1
   type is(one_vs_rest_classifier);result%vector_response=.not.model%multilabel_
   class is(decision_tree_classifier);result%vector_response=model%n_outputs_==1
   class is(decision_tree_regressor);result%vector_response=model%n_outputs_==1
   class is(random_forest_classifier);result%vector_response=model%n_outputs_==1
   class is(random_forest_regressor);result%vector_response=model%n_outputs_==1
   end select
   return
  end if
  call require(matrix_model_classifier(model),'confidence response requires a classifier')
  select type(model)
  type is(multi_output_classifier)
   call require(method=='predict_proba','multioutput classifier exposes only predict_proba')
   result%outputs=model%predict_proba(x)
  type is(classifier_chain)
   select case(method)
   case('predict_proba');result%values=model%predict_proba(x)
   case('predict_log_proba');result%values=model%predict_proba(x);call quiet_log(result%values)
   case('decision_function');result%values=model%decision_function(x)
   case default;call require(.false.,'classifier chain lacks requested method')
   end select
   result%array_classes=[(j-1,j=1,size(model%classes_))]
  type is(one_vs_rest_classifier)
   select case(method)
   case('predict_proba');result%values=model%predict_proba(x)
   case('decision_function');result%values=model%decision_function(x)
    result%vector_response=size(model%estimators_)==1
   case default;call require(.false.,'OVR classifier lacks requested method')
   end select
   result%array_classes=model%classes_
  class is(decision_tree_classifier)
   call require(method=='predict_proba'.or.method=='predict_log_proba','tree lacks requested response method')
   if(model%n_outputs_==1) then
    result%values=model%predict_proba(x);result%array_classes=model%classes_
    if(method=='predict_log_proba') call quiet_log(result%values)
   else
    prob=model%predict_proba_multi(x);allocate(result%outputs(size(prob)))
    do j=1,size(prob)
     result%outputs(j)%values=prob(j)%values;result%outputs(j)%classes=model%classes_multi_(j)%values
     if(method=='predict_log_proba') call quiet_log(result%outputs(j)%values)
    end do
   end if
  class is(random_forest_classifier)
   call require(method=='predict_proba'.or.method=='predict_log_proba','forest lacks requested response method')
   if(model%n_outputs_==1) then
    result%values=model%predict_proba(x);result%array_classes=model%classes_
    if(method=='predict_log_proba') call quiet_log(result%values)
   else
    prob=model%predict_proba_multi(x);allocate(result%outputs(size(prob)))
    do j=1,size(prob)
     result%outputs(j)%values=prob(j)%values;result%outputs(j)%classes=model%classes_multi_(j)%values
     if(method=='predict_log_proba') call quiet_log(result%outputs(j)%values)
    end do
   end if
  end select
 end function
end module
