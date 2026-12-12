! sklearn 1.6.1 IterativeImputer estimator fit/predict/clone contracts.
! Original MIT native dispatch; underlying estimator BSD notices are retained.
module sklearn_imputer_estimators
 use sklearn_common,only:dp,require
 use sklearn_base_dispatch,only:base_supported,train_regressor,regression
 use sklearn_forest_core,only:random_forest_regressor,reset_forest_fit
 use sklearn_bagging,only:bagging_regressor,reset_bagging_fit
 use sklearn_neighbors,only:radius_neighbors_regressor,kneighbors_regressor
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_sgd_clone,only:reset_sgd_fit
 use sklearn_svm_clone,only:reset_svm_regression_clone
 use sklearn_mlp_adapters,only:reset_mlp_fit
 use sklearn_classic_gradient_boosting,only:reset_boosting_fit
 use sklearn_linear_model,only:linear_regression,ridge,bayesian_ridge,ard_regression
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
  select type(model)
  type is(ridge)
   block
    type(ridge)::fresh
    fresh%fit_intercept=model%fit_intercept;fresh%positive=model%positive
    fresh%alpha=model%alpha;fresh%tol=model%tol;fresh%max_iter=model%max_iter
    fresh%random_state=model%random_state;fresh%solver=model%solver
    if(allocated(model%alpha_per_target))fresh%alpha_per_target=model%alpha_per_target
    model=fresh
   end block
  type is(kneighbors_regressor)
   block
    type(kneighbors_regressor)::fresh
    fresh%n_neighbors=model%n_neighbors;fresh%weights=model%weights;fresh%metric=model%metric;fresh%p=model%p
    model=fresh
   end block
  type is(radius_neighbors_regressor)
   block
    type(radius_neighbors_regressor)::fresh
    fresh%radius=model%radius;fresh%weights=model%weights;fresh%metric=model%metric;fresh%p=model%p
    model=fresh
   end block
  type is(dummy_regressor)
   block
    type(dummy_regressor)::fresh
    fresh%strategy=model%strategy;fresh%constant=model%constant;fresh%quantile=model%quantile
    if(allocated(model%constant_values))fresh%constant_values=model%constant_values
    model=fresh
   end block
  type is(kernel_ridge)
   block
    type(kernel_ridge)::fresh
    fresh%alpha=model%alpha;fresh%gamma=model%gamma;fresh%coef0=model%coef0;fresh%degree=model%degree
    fresh%kernel=model%kernel;fresh%kernel_object=model%kernel_object;fresh%kernel_function=>model%kernel_function
    if(allocated(model%alpha_values))fresh%alpha_values=model%alpha_values
    model=fresh
   end block
  class is(decision_tree_regressor)
   if(allocated(model%nodes_))deallocate(model%nodes_)
   if(allocated(model%feature_importances_))deallocate(model%feature_importances_)
   model%node_count_=0;model%n_features_in_=0;model%n_outputs_=1;model%max_features_=0
  class is(linear_regression)
   if(allocated(model%coef_))deallocate(model%coef_)
   if(allocated(model%coef_matrix_))deallocate(model%coef_matrix_)
   if(allocated(model%intercepts_))deallocate(model%intercepts_)
   if(allocated(model%singular_))deallocate(model%singular_)
   if(allocated(model%lsqr_iterations_))deallocate(model%lsqr_iterations_)
   if(allocated(model%lsqr_stop_code_))deallocate(model%lsqr_stop_code_)
   model%intercept_=0;model%rank_=0;model%n_features_in_=0;model%n_targets_=0
   model%matrix_target_=.false.;model%least_squares_solver_=''
  end select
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
