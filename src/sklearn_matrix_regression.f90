! Low-level matrix regression bridges avoid Pipeline/search module cycles.
! sklearn 1.6.1 multioutput fit/predict contracts; native typed plumbing is MIT.
module sklearn_matrix_regression
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:linear_regression,ridge
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_multitask,only:multi_task_elastic_net
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_ensemble,only:random_forest_regressor
 use sklearn_neighbors,only:kneighbors_regressor,radius_neighbors_regressor
 use sklearn_dummy,only:dummy_regressor
 use sklearn_neural_network,only:mlp_regressor
 use sklearn_metrics,only:r2_score
 implicit none
 private
 public::matrix_regressor_supported,matrix_regressor_requires_matrix
 public::fit_matrix_regressor,predict_matrix_regressor,score_matrix_regressor
contains
 logical function matrix_regressor_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.true.
  select type(model)
  type is(linear_regression)
  type is(ridge)
  type is(kernel_ridge)
  type is(gaussian_process_regressor)
  class is(multi_task_elastic_net)
  class is(decision_tree_regressor)
  class is(random_forest_regressor)
  type is(kneighbors_regressor)
  type is(radius_neighbors_regressor)
  type is(dummy_regressor)
  type is(mlp_regressor)
  class default;ok=.false.
  end select
 end function
 logical function matrix_regressor_requires_matrix(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  class is(multi_task_elastic_net);ok=.true.
  end select
 end function
 subroutine fit_matrix_regressor(model,x,y,sample_weight)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  select type(model)
  type is(linear_regression);call model%fit(x,y,sample_weight)
  type is(ridge);call model%fit(x,y,sample_weight)
  type is(kernel_ridge);call model%fit(x,y,sample_weight)
  type is(gaussian_process_regressor)
   call require(.not.present(sample_weight),'GPR fit does not accept sample_weight');call model%fit(x,y)
  class is(multi_task_elastic_net)
   call require(.not.present(sample_weight),'multi-task fit does not accept sample_weight');call model%fit(x,y)
  class is(decision_tree_regressor);call model%fit(x,y,sample_weight)
  class is(random_forest_regressor);call model%fit(x,y,sample_weight)
  type is(kneighbors_regressor)
   call require(.not.present(sample_weight),'KNeighborsRegressor fit does not accept sample_weight');call model%fit(x,y)
  type is(radius_neighbors_regressor)
   call require(.not.present(sample_weight),'RadiusNeighborsRegressor fit does not accept sample_weight');call model%fit(x,y)
  type is(dummy_regressor)
   if(model%strategy=='constant'.and.size(y,2)>1) &
    call require(allocated(model%constant_values),'multioutput dummy constant requires an output array')
   call model%fit(x,y,sample_weight)
  type is(mlp_regressor)
   call require(.not.present(sample_weight),'MLP fit does not accept sample_weight in sklearn 1.6.1');call model%fit(x,y)
  class default;call require(.false.,'regressor has no native matrix fit bridge')
  end select
 end subroutine
 function predict_matrix_regressor(model,x)result(y)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::y(:,:),vector(:)
  select type(model)
  type is(linear_regression)
   if(model%matrix_target_)then
    y=model%predict_matrix(x)
   else
    vector=model%predict(x);y=reshape(vector,[size(vector),1])
   end if
  type is(ridge)
   if(model%matrix_target_)then
    y=model%predict_matrix(x)
   else
    vector=model%predict(x);y=reshape(vector,[size(vector),1])
   end if
  type is(kernel_ridge);y=model%predict_multi(x)
  type is(gaussian_process_regressor);y=model%predict_multi(x)
  class is(multi_task_elastic_net);y=model%predict(x)
  class is(decision_tree_regressor);y=model%predict_multi(x)
  class is(random_forest_regressor);y=model%predict_multi(x)
  type is(kneighbors_regressor);y=model%predict_matrix(x)
  type is(radius_neighbors_regressor);y=model%predict_matrix(x)
  type is(dummy_regressor);y=model%predict_multi(x)
  type is(mlp_regressor);y=model%predict_multioutput(x)
  class default;call require(.false.,'regressor has no native matrix predict bridge')
  end select
 end function
 real(dp)function score_matrix_regressor(model,x,y,sample_weight)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=r2_score(y,predict_matrix_regressor(model,x),sample_weight=sample_weight)
 end function
end module
