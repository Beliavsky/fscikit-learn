! sklearn 1.6.1 IsolationForest, SGDOneClassSVM, OneClassSVM, EllipticEnvelope, LocalOutlierFactor and composition contracts (BSD).
! Typed outlier capabilities, owned storage and clone adapters are MIT.
module sklearn_outlier_bridge
 use sklearn_common,only:dp,require
 use sklearn_isolation_forest,only:isolation_forest
 use sklearn_sgd_one_class,only:sgd_one_class_svm
 use sklearn_kernel_svm,only:one_class_svm
 use sklearn_robust_covariance,only:elliptic_envelope
 use sklearn_outlier,only:local_outlier_factor
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_transformer_protocol,only:dense_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::outlier_leaf,outlier_supported,fit_outlier_storage,outlier_response
 public::outlier_fitted,outlier_features
 public::reset_outlier,set_outlier_parameter,outlier_score_supported,outlier_method_supported,outlier_response_mutable
contains
 logical function outlier_leaf(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(isolation_forest);ok=.true.
  type is(sgd_one_class_svm);ok=.true.
  type is(one_class_svm);ok=.true.
  type is(elliptic_envelope);ok=.true.
  type is(local_outlier_factor);ok=.true.
  end select
 end function
 logical function outlier_fitted(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(isolation_forest);ok=allocated(model%estimators_)
  type is(sgd_one_class_svm);ok=allocated(model%coef_)
  type is(one_class_svm);ok=allocated(model%support_)
  type is(elliptic_envelope);ok=allocated(model%location_)
  type is(local_outlier_factor);ok=allocated(model%negative_outlier_factor_)
  end select
 end function
 integer function outlier_features(model)result(n)
  class(*),intent(in)::model
  n=0
  select type(model)
  type is(isolation_forest);n=model%n_features_in_
  type is(sgd_one_class_svm);n=model%n_features_in_
  type is(one_class_svm);n=model%n_features_in_
  type is(elliptic_envelope);n=model%n_features_in_
  type is(local_outlier_factor);n=model%n_features_in_
  end select
 end function
 recursive logical function outlier_supported(model)result(ok)
  class(*),intent(in)::model
  ok=outlier_leaf(model)
  select type(model)
  class is(dense_transformer);ok=model%bridge_supports('outlier')
  end select
 end function
 recursive logical function outlier_method_supported(model,method)result(ok)
  class(*),intent(in)::model
  character(*),intent(in)::method
  ok=outlier_leaf(model).and.any(method==[character(20)::'predict','decision_function','score_samples','fit_predict'])
  select type(model)
  type is(local_outlier_factor)
   select case(method)
   case('predict','decision_function','score_samples');ok=model%novelty
   case('fit_predict');ok=.not.model%novelty
   case default;ok=.false.
   end select
  class is(dense_transformer);ok=model%bridge_supports(method)
  end select
 end function
 recursive logical function outlier_score_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(elliptic_envelope);ok=.true.
  class is(dense_transformer);ok=model%bridge_supports('outlier_score')
  end select
 end function
 subroutine fit_outlier_storage(model,x,sample_weight,labels)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  real(dp),optional,intent(in)::sample_weight(:)
  integer,allocatable,optional,intent(out)::labels(:)
  select type(model)
  type is(isolation_forest)
   if(allocated(x%dense))then
    if(present(labels))then
     labels=model%fit_predict(x%dense,sample_weight)
    else
     call model%fit(x%dense,sample_weight)
    end if
   else
    call require(allocated(x%sparse),'outlier bridge input is unallocated')
    if(present(labels))then
     labels=model%fit_predict(x%sparse,sample_weight)
    else
     call model%fit(x%sparse,sample_weight)
    end if
   end if
  type is(sgd_one_class_svm)
   if(allocated(x%dense))then
    if(present(labels))then
     labels=model%fit_predict(x%dense,sample_weight)
    else
     call model%fit(x%dense,sample_weight)
    end if
   else
    call require(allocated(x%sparse),'outlier bridge input is unallocated')
    if(present(labels))then
     labels=model%fit_predict(x%sparse,sample_weight)
    else
     call model%fit(x%sparse,sample_weight)
    end if
   end if
  type is(one_class_svm)
   if(allocated(x%dense))then
    if(present(labels))then
     labels=model%fit_predict(x%dense,sample_weight)
    else
     call model%fit(x%dense,sample_weight)
    end if
   else
    call require(allocated(x%sparse),'outlier bridge input is unallocated')
    if(present(labels))then
     labels=model%fit_predict(x%sparse,sample_weight)
    else
     call model%fit(x%sparse,sample_weight)
    end if
   end if
  type is(elliptic_envelope)
   call require(allocated(x%dense),'EllipticEnvelope requires dense input')
   call require(.not.present(sample_weight),'EllipticEnvelope fit has no sample_weight parameter')
   if(present(labels))then
    labels=model%fit_predict(x%dense)
   else
    call model%fit(x%dense)
   end if
  type is(local_outlier_factor)
   call require(.not.present(sample_weight),'LocalOutlierFactor fit has no sample_weight parameter')
   if(allocated(x%dense))then
    if(present(labels))then
     labels=model%fit_predict(x%dense)
    else
     call model%fit(x%dense)
    end if
   else
    call require(allocated(x%sparse),'outlier bridge input is unallocated')
    if(present(labels))then
     labels=model%fit_predict(x%sparse)
    else
     call model%fit(x%sparse)
    end if
   end if
  class default;call require(.false.,'unsupported outlier estimator')
  end select
 end subroutine
 function outlier_response(model,x,method)result(values)
  class(*),intent(in)::model
  type(composition_matrix),intent(in)::x
  character(*),intent(in)::method
  real(dp),allocatable::values(:)
  select type(model)
  type is(isolation_forest)
   if(allocated(x%dense))then
    select case(method)
    case('predict');values=real(model%predict(x%dense),dp)
    case('decision_function');values=model%decision_function(x%dense)
    case('score_samples');values=model%score_samples(x%dense)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   else
    call require(allocated(x%sparse),'outlier bridge input is unallocated')
    select case(method)
    case('predict');values=real(model%predict(x%sparse),dp)
    case('decision_function');values=model%decision_function(x%sparse)
    case('score_samples');values=model%score_samples(x%sparse)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   end if
  type is(sgd_one_class_svm)
   if(allocated(x%dense))then
    select case(method)
    case('predict');values=real(model%predict(x%dense),dp)
    case('decision_function');values=model%decision_function(x%dense)
    case('score_samples');values=model%score_samples(x%dense)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   else
    call require(allocated(x%sparse),'outlier bridge input is unallocated')
    select case(method)
    case('predict');values=real(model%predict(x%sparse),dp)
    case('decision_function');values=model%decision_function(x%sparse)
    case('score_samples');values=model%score_samples(x%sparse)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   end if
  type is(one_class_svm)
   if(allocated(x%dense))then
    select case(method)
    case('predict');values=real(model%predict(x%dense),dp)
    case('decision_function');values=model%decision_function(x%dense)
    case('score_samples');values=model%score_samples(x%dense)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   else
    call require(allocated(x%sparse),'outlier bridge input is unallocated')
    select case(method)
    case('predict');values=real(model%predict(x%sparse),dp)
    case('decision_function');values=model%decision_function(x%sparse)
    case('score_samples');values=model%score_samples(x%sparse)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   end if
  type is(elliptic_envelope)
   call require(allocated(x%dense),'EllipticEnvelope requires dense query input')
   select case(method)
   case('predict');values=real(model%predict(x%dense),dp)
   case('decision_function');values=model%decision_function(x%dense)
   case('score_samples');values=model%score_samples(x%dense)
   case default;call require(.false.,'outlier estimator has no requested response')
   end select
  type is(local_outlier_factor)
   call require(outlier_method_supported(model,method),'LocalOutlierFactor response unavailable for novelty mode')
   if(allocated(x%dense))then
    select case(method)
    case('predict');values=real(model%predict(x%dense),dp)
    case('decision_function');values=model%decision_function(x%dense)
    case('score_samples');values=model%score_samples(x%dense)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   else
    call require(allocated(x%sparse),'outlier bridge input is unallocated')
    select case(method)
    case('predict');values=real(model%predict(x%sparse),dp)
    case('decision_function');values=model%decision_function(x%sparse)
    case('score_samples');values=model%score_samples(x%sparse)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   end if
  class default;call require(.false.,'unsupported outlier estimator')
  end select
 end function
 function outlier_response_mutable(model,x,method)result(values)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  character(*),intent(in)::method
  real(dp),allocatable::values(:)
  select type(model)
  type is(local_outlier_factor)
   call require(outlier_method_supported(model,method),'LocalOutlierFactor response unavailable for novelty mode')
   if(allocated(x%dense))then
    select case(method)
    case('predict');values=real(model%predict_mutable(x%dense),dp)
    case('decision_function');values=model%decision_function_mutable(x%dense)
    case('score_samples');values=model%score_samples_mutable(x%dense)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   else
    call require(allocated(x%sparse),'outlier bridge input is unallocated')
    select case(method)
    case('predict');values=real(model%predict_mutable(x%sparse),dp)
    case('decision_function');values=model%decision_function_mutable(x%sparse)
    case('score_samples');values=model%score_samples_mutable(x%sparse)
    case default;call require(.false.,'outlier estimator has no requested response')
    end select
   end if
  class default;values=outlier_response(model,x,method)
  end select
 end function
 subroutine reset_outlier(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  type(sgd_one_class_svm)::fresh
  type(one_class_svm)::kernel_fresh
  type(elliptic_envelope)::envelope_fresh
  type(local_outlier_factor)::lof_fresh
  handled=.true.
  select type(model)
  type is(isolation_forest)
   if(allocated(model%estimators_))deallocate(model%estimators_)
   if(allocated(model%estimators_features_))deallocate(model%estimators_features_)
   if(allocated(model%estimators_samples_))deallocate(model%estimators_samples_)
   model%n_estimators_=0;model%n_features_in_=0;model%max_samples_=0;model%max_features_=0;model%offset_=-.5_dp
  type is(sgd_one_class_svm)
   ! Reconstruct rather than clearing public coefficients only: averaging buffers
   ! and publication state are private fitted data that clone must discard.
   fresh%nu=model%nu;fresh%eta0=model%eta0;fresh%power_t=model%power_t;fresh%tol=model%tol
   fresh%max_iter=model%max_iter;fresh%n_iter_no_change=model%n_iter_no_change
   fresh%average=model%average;fresh%random_state=model%random_state
   fresh%learning_rate=model%learning_rate;fresh%fit_intercept=model%fit_intercept
   fresh%shuffle=model%shuffle;fresh%warm_start=model%warm_start
   model=fresh
  type is(one_class_svm)
   kernel_fresh%kernel=model%kernel;kernel_fresh%gamma_rule=model%gamma_rule
   kernel_fresh%gamma=model%gamma;kernel_fresh%coef0=model%coef0
   kernel_fresh%tol=model%tol;kernel_fresh%degree=model%degree;kernel_fresh%max_iter=model%max_iter
   kernel_fresh%nu=model%nu;kernel_fresh%shrinking=model%shrinking
   kernel_fresh%kernel_function=>model%kernel_function
   kernel_fresh%sparse_kernel_function=>model%sparse_kernel_function
   model=kernel_fresh
  type is(elliptic_envelope)
   envelope_fresh%store_precision=model%store_precision;envelope_fresh%assume_centered=model%assume_centered
   envelope_fresh%support_fraction=model%support_fraction;envelope_fresh%random_state=model%random_state
   envelope_fresh%contamination=model%contamination
   model=envelope_fresh
  type is(local_outlier_factor)
   lof_fresh%n_neighbors=model%n_neighbors;lof_fresh%leaf_size=model%leaf_size
   lof_fresh%contamination=model%contamination;lof_fresh%p=model%p
   lof_fresh%metric=model%metric;lof_fresh%algorithm=model%algorithm;lof_fresh%novelty=model%novelty
   lof_fresh%metric_params=model%metric_params
   if(allocated(model%metric_object))lof_fresh%metric_object=model%metric_object%parameter_copy()
   model=lof_fresh
  class default;handled=.false.
  end select
 end subroutine
 subroutine set_outlier_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(isolation_forest)
   select case(name)
   case('n_estimators');model%n_estimators=value%as_integer()
   case('bootstrap');model%bootstrap=value%as_logical()
   case('warm_start');model%warm_start=value%as_logical()
   case('random_state');model%random_state=value%as_integer()
   case('max_samples')
    model%max_samples=0;model%max_samples_fraction=0
    select case(value%kind)
    case(1);model%max_samples_fraction=value%as_real()
    case(4);call require(value%as_text()=='auto','IsolationForest max_samples text must be auto')
    case default;model%max_samples=value%as_integer()
    end select
   case('max_features')
    model%max_features=0;model%max_features_fraction=0
    if(value%kind==1)then
     model%max_features_fraction=value%as_real()
    else
     model%max_features=value%as_integer()
    end if
   case('contamination')
    if(value%kind==4)then
     call require(value%as_text()=='auto','IsolationForest contamination text must be auto');model%contamination=-1
    else
     model%contamination=value%as_real()
    end if
   case default;handled=.false.
   end select
  type is(sgd_one_class_svm)
   select case(name)
   case('nu');model%nu=value%as_real()
   case('eta0');model%eta0=value%as_real()
   case('power_t');model%power_t=value%as_real()
   case('tol')
    if(value%kind==5)then
     model%tol=-1
    else
     model%tol=value%as_real()
    end if
   case('max_iter');model%max_iter=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('learning_rate');model%learning_rate=value%as_text()
   case('fit_intercept');model%fit_intercept=value%as_logical()
   case('shuffle');model%shuffle=value%as_logical()
   case('warm_start');model%warm_start=value%as_logical()
   case('average')
    if(value%kind==3)then
     model%average=merge(1,0,value%as_logical())
    else
     model%average=value%as_integer()
    end if
   case default;handled=.false.
   end select
  type is(one_class_svm)
   select case(name)
   case('nu');model%nu=value%as_real()
   case('tol');model%tol=value%as_real()
   case('max_iter');model%max_iter=value%as_integer()
   case('kernel');model%kernel=value%as_text()
   case('degree');model%degree=value%as_integer()
   case('coef0');model%coef0=value%as_real()
   case('shrinking');model%shrinking=value%as_logical()
   case('gamma')
    if(value%kind==4)then
     model%gamma_rule=value%as_text();model%gamma=-1
    else
     model%gamma=value%as_real()
    end if
   case default;handled=.false.
   end select
  type is(elliptic_envelope)
   select case(name)
   case('store_precision');model%store_precision=value%as_logical()
   case('assume_centered');model%assume_centered=value%as_logical()
   case('support_fraction')
    if(value%kind==5)then
     model%support_fraction=0
    else
     model%support_fraction=value%as_real()
    end if
   case('random_state');model%random_state=value%as_integer()
   case('contamination');model%contamination=value%as_real()
   case default;handled=.false.
   end select
  type is(local_outlier_factor)
   select case(name)
   case('n_neighbors');model%n_neighbors=value%as_integer()
   case('leaf_size');model%leaf_size=value%as_integer()
   case('p');model%p=value%as_real()
   case('algorithm');model%algorithm=value%as_text()
   case('novelty');model%novelty=value%as_logical()
   case('metric')
    if(value%kind==9)then
     model%metric_object=value%as_distance_metric()
    else
     model%metric=value%as_text()
     if(allocated(model%metric_object))deallocate(model%metric_object)
    end if
   case('metric_params')
    if(value%kind==5)then
     model%metric_params=neighbor_metric_parameters()
    else
     model%metric_params=value%as_neighbor_metric_parameters()
    end if
   case('contamination')
    if(value%kind==4)then
     call require(value%as_text()=='auto','LocalOutlierFactor contamination text must be auto');model%contamination=-1
    else
     model%contamination=value%as_real()
    end if
   case default;handled=.false.
   end select
  class default;handled=.false.
  end select
 end subroutine
end module
