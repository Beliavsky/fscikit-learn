! sklearn 1.6.1 IterativeImputer estimator fit/predict/clone contracts.
! Original MIT native dispatch; underlying estimator BSD notices are retained.
module sklearn_imputer_estimators
 use sklearn_common,only:dp,require
 use sklearn_base_dispatch,only:base_supported,train_regressor,regression
 use sklearn_forest_core,only:random_forest_regressor,reset_forest_fit
 use sklearn_bagging,only:bagging_regressor,reset_bagging_fit
 use sklearn_neighbors,only:radius_neighbors_regressor
 use sklearn_sgd_clone,only:reset_sgd_fit
 use sklearn_svm_clone,only:reset_svm_regression_clone
 use sklearn_mlp_adapters,only:reset_mlp_fit
 use sklearn_classic_gradient_boosting,only:reset_boosting_fit
 use sklearn_linear_model,only:bayesian_ridge,ard_regression
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_dummy,only:dummy_regressor
 implicit none
 private
 public::imputer_estimator_supported,clone_imputer_estimator,fit_imputer_estimator
 public::predict_imputer_estimator,imputer_estimator_std
contains
 logical function imputer_estimator_supported(model)result(ok)
  class(*),intent(in)::model
  ok=base_supported(model,.false.)
  select type(model)
  class is(random_forest_regressor);ok=.true.
  type is(bagging_regressor);ok=.true.
  type is(radius_neighbors_regressor);ok=.true.
  end select
 end function
 subroutine clone_imputer_estimator(prototype,model)
  class(*),intent(in)::prototype
  class(*),allocatable,intent(out)::model
  call require(imputer_estimator_supported(prototype),'IterativeImputer unsupported base estimator')
  allocate(model,source=prototype)
  call reset_bagging_fit(model)
  call reset_sgd_fit(model);call reset_svm_regression_clone(model)
  call reset_mlp_fit(model);call reset_boosting_fit(model);call reset_forest_fit(model)
 end subroutine
 subroutine fit_imputer_estimator(model,x,y)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:),y(:)
  if(base_supported(model,.false.))then
   call train_regressor(model,x,y)
  else
   select type(model)
   class is(random_forest_regressor);call model%fit(x,y)
   type is(bagging_regressor);call model%fit(x,y)
   type is(radius_neighbors_regressor);call model%fit(x,y)
   class default;call require(.false.,'IterativeImputer unsupported base estimator')
   end select
  end if
 end subroutine
 function predict_imputer_estimator(model,x)result(values)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::values(:)
  if(base_supported(model,.false.))then
   values=regression(model,x)
  else
   select type(model)
   class is(random_forest_regressor);values=model%predict(x)
   type is(bagging_regressor);values=model%predict(x)
   type is(radius_neighbors_regressor);values=model%predict(x)
   class default;call require(.false.,'IterativeImputer unsupported base estimator')
   end select
  end if
 end function
 function imputer_estimator_std(model,x)result(values)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::values(:)
  select type(model)
  type is(bayesian_ridge);values=model%predict_std(x)
  type is(ard_regression);values=model%predict_std(x)
  type is(gaussian_process_regressor);values=model%predict_std(x)
  type is(dummy_regressor)
   allocate(values(size(x,1)));values=0
  class default
   call require(.false.,'IterativeImputer posterior estimator has no return_std support')
  end select
 end function
end module
