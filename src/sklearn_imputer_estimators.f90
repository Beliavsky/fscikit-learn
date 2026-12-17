! sklearn 1.6.1 IterativeImputer estimator fit/predict/clone contracts.
! Original MIT native dispatch; underlying estimator BSD notices are retained.
module sklearn_imputer_estimators
 use sklearn_theil_search,only:reset_theil_fit
 use sklearn_knn_search,only:reset_knn_fit
 use sklearn_radius_search,only:reset_radius_fit
 use sklearn_linear_model,only:reset_ransac_fit
 use sklearn_common,only:dp,require
 use sklearn_transformer_protocol,only:dense_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_response_storage,only:matrix_prediction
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
 public::predict_imputer_estimator,imputer_estimator_std,regressor_predict_distribution
contains
 recursive logical function imputer_estimator_supported(model)result(ok)
  class(*),intent(in)::model
  ok=base_supported(model,.false.)
  select type(model)
  class is(dense_transformer);ok=model%bridge_kind()==2.and.model%bridge_supports('fit_regression')
  class is(random_forest_regressor);ok=.true.
  type is(bagging_regressor);ok=.true.
  type is(radius_neighbors_regressor);ok=.true.
  end select
 end function
 recursive subroutine clone_imputer_estimator(prototype,model)
  class(*),intent(in)::prototype
  class(*),allocatable,intent(out)::model
  logical::handled
  call require(imputer_estimator_supported(prototype),'IterativeImputer unsupported base estimator')
  allocate(model,source=prototype)
  call reset_theil_fit(model,handled);if(handled)return
  call reset_ransac_fit(model)
  call reset_bagging_fit(model)
  call reset_sgd_fit(model);call reset_svm_regression_clone(model)
  call reset_mlp_fit(model);call reset_boosting_fit(model);call reset_forest_fit(model)
  select type(model)
  class is(dense_transformer);call model%bridge_reset()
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
    logical::handled
    call reset_knn_fit(model,handled)
   end block
  type is(radius_neighbors_regressor)
   block
    logical::handled
    call reset_radius_fit(model,handled)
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
 recursive subroutine fit_imputer_estimator(model,x,y)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:),y(:)
  type(composition_matrix)::design
  select type(model)
  class is(dense_transformer)
   design%dense=x;call model%bridge_fit_regression(design,reshape(y,[size(y),1]),.true.);return
  end select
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
 recursive function predict_imputer_estimator(model,x)result(values)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::values(:)
  type(composition_matrix)::design
  type(matrix_prediction)::response
  select type(model)
  class is(dense_transformer)
   design%dense=x;response=model%bridge_response_mutable(design,'predict')
   call require(allocated(response%values),'IterativeImputer estimator returned no predictions')
   call require(size(response%values,1)==size(x,1).and.size(response%values,2)==1,'IterativeImputer estimator requires vector predictions')
   values=response%values(:,1);return
  end select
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
 recursive subroutine regressor_predict_distribution(model,x,mean,std)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  real(dp),allocatable,intent(out)::mean(:),std(:)
  select type(model)
  class is(dense_transformer)
   call model%bridge_predict_distribution(x,mean,std);return
  type is(dummy_regressor)
   if(allocated(x%dense))then
    mean=model%predict(x%dense);std=model%predict_std(x%dense)
   else
    call require(allocated(x%sparse),'DummyRegressor posterior input has no storage')
    mean=model%predict(x%sparse);std=model%predict_std(x%sparse)
   endif
   return
  end select
  call require(allocated(x%dense),'posterior estimator requires dense input')
  mean=predict_imputer_estimator(model,x%dense)
  std=imputer_estimator_std(model,x%dense)
 end subroutine
 function imputer_estimator_std(model,x)result(values)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::values(:)
  select type(model)
  type is(bayesian_ridge);values=model%predict_std(x)
  type is(ard_regression);values=model%predict_std(x)
  type is(gaussian_process_regressor);values=model%predict_std(x)
  type is(dummy_regressor);values=model%predict_std(x)
  class default
   call require(.false.,'IterativeImputer posterior estimator has no return_std support')
  end select
 end function
end module
