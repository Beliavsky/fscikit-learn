! Low-level matrix regression bridges avoid Pipeline/search module cycles.
! sklearn 1.6.1 multioutput fit/predict contracts; native typed plumbing is MIT.
module sklearn_matrix_regression
 use sklearn_theil_search,only:reset_theil_fit
 use sklearn_linear_model,only:reset_ransac_fit
 use sklearn_transformer_protocol,only:dense_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_gp_clone,only:reset_gp_fit
 use sklearn_common,only:dp,require
 use sklearn_bagging,only:bagging_regressor,reset_bagging_fit
 use sklearn_sparse,only:csr_matrix
 use sklearn_linear_model,only:linear_regression,ridge,elastic_net,theil_sen_regressor
 use sklearn_sgd_clone,only:reset_sgd_fit
 use sklearn_svm,only:svr,nu_svr,linear_svr
 use sklearn_svm_clone,only:reset_svm_regression_clone
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_multitask,only:multi_task_elastic_net,multi_task_lasso,multi_task_elastic_net_cv,multi_task_lasso_cv
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_ensemble,only:random_forest_regressor
 use sklearn_neighbors,only:kneighbors_regressor,radius_neighbors_regressor
 use sklearn_dummy,only:dummy_regressor
 use sklearn_neural_network,only:mlp_regressor
 use sklearn_metrics,only:r2_score
 use sklearn_ieee_math,only:ieee_difference,ieee_product
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::matrix_regressor_supported,matrix_regressor_requires_matrix
 public::fit_matrix_regressor,predict_matrix_regressor,score_matrix_regressor,reset_matrix_regressor_clone
 interface fit_matrix_regressor
  module procedure fit_matrix_regressor_dense,fit_matrix_regressor_csr
 end interface
 interface predict_matrix_regressor
  module procedure predict_matrix_regressor_dense,predict_matrix_regressor_csr
 end interface
 interface score_matrix_regressor
  module procedure score_matrix_regressor_dense,score_matrix_regressor_csr
 end interface
contains
 recursive subroutine copy_constructor(source,target)
  class(multi_task_elastic_net),intent(in)::source
  class(multi_task_elastic_net),intent(inout)::target
  target%alpha=source%alpha;target%l1_ratio=source%l1_ratio;target%tol=source%tol
  target%max_iter=source%max_iter;target%random_state=source%random_state;target%selection=source%selection
  target%fit_intercept=source%fit_intercept;target%warm_start=source%warm_start
 end subroutine
 recursive subroutine copy_cv_constructor(source,target)
  class(multi_task_elastic_net_cv),intent(in)::source
  class(multi_task_elastic_net_cv),intent(inout)::target
  call copy_constructor(source,target)
  target%cv=source%cv;target%n_alphas=source%n_alphas;target%eps=source%eps
  if(allocated(source%alphas))target%alphas=source%alphas
  if(allocated(source%l1_ratios))target%l1_ratios=source%l1_ratios
  if(allocated(source%test_fold))target%test_fold=source%test_fold
 end subroutine
 recursive subroutine reset_matrix_regressor_clone(model)
  class(*),intent(inout)::model
  type(multi_task_elastic_net)::enet
  type(multi_task_lasso)::lasso
  type(multi_task_elastic_net_cv)::enet_cv
  type(multi_task_lasso_cv)::lasso_cv
  logical::handled
  call reset_theil_fit(model,handled);if(handled)return
  call reset_ransac_fit(model)
  call reset_gp_fit(model)
  call reset_bagging_fit(model)
  call reset_svm_regression_clone(model)
  select type(model)
  class is(dense_transformer);call model%bridge_reset()
  class is(elastic_net)
   call reset_sgd_fit(model)
  type is(multi_task_elastic_net)
   call copy_constructor(model,enet);model=enet
  type is(multi_task_lasso)
   call copy_constructor(model,lasso);model=lasso
  type is(multi_task_elastic_net_cv)
   call copy_cv_constructor(model,enet_cv);model=enet_cv
  type is(multi_task_lasso_cv)
   call copy_cv_constructor(model,lasso_cv);model=lasso_cv
  end select
 end subroutine
 recursive logical function matrix_regressor_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.true.
  select type(model)
  class is(dense_transformer);ok=model%bridge_kind()==2
  type is(bagging_regressor)
  type is(svr)
  type is(nu_svr)
  type is(linear_svr)
  type is(linear_regression)
  type is(theil_sen_regressor)
  type is(ridge)
  class is(elastic_net)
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
 recursive logical function matrix_regressor_requires_matrix(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  class is(multi_task_elastic_net);ok=.true.
  end select
 end function
 recursive subroutine fit_matrix_regressor_dense(model,x,y,sample_weight)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  type(composition_matrix)::input
  call require(size(y,2)>0,'matrix regression needs a response')
  select type(model)
  class is(dense_transformer)
   input%dense=x;call model%bridge_fit_regression(input,y,.false.,sample_weight)
  type is(bagging_regressor)
   call model%fit(x,y,sample_weight=sample_weight)
  type is(svr);call require(size(y,2)==1,'SVR matrix fit requires one response');call model%fit(x,y(:,1),sample_weight)
  type is(nu_svr);call require(size(y,2)==1,'SVR matrix fit requires one response');call model%fit(x,y(:,1),sample_weight)
  type is(linear_svr);call require(size(y,2)==1,'SVR matrix fit requires one response');call model%fit(x,y(:,1),sample_weight)
  type is(linear_regression);call model%fit(x,y,sample_weight)
  type is(theil_sen_regressor);call model%fit(x,y,sample_weight)
  type is(ridge);call model%fit(x,y,sample_weight)
  class is(elastic_net);call model%fit(x,y,sample_weight)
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
 recursive function predict_matrix_regressor_dense(model,x)result(y)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::y(:,:),vector(:)
  type(composition_matrix)::input
  type(matrix_prediction)::response
  select type(model)
  class is(dense_transformer)
   input%dense=x;response=model%bridge_response_readonly(input,'predict');y=response%values
  type is(bagging_regressor);y=model%predict_matrix(x)
  type is(theil_sen_regressor);vector=model%predict(x);y=reshape(vector,[size(vector),1])
  type is(svr);vector=model%predict(x);y=reshape(vector,[size(vector),1])
  type is(nu_svr);vector=model%predict(x);y=reshape(vector,[size(vector),1])
  type is(linear_svr);vector=model%predict(x);y=reshape(vector,[size(vector),1])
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
  class is(elastic_net);y=model%predict_matrix(x)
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
 recursive real(dp)function score_matrix_regressor_dense(model,x,y,sample_weight)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  type(composition_matrix)::input
  select type(model)
  class is(dense_transformer)
   input%dense=x;value=model%bridge_score_readonly(input,y,sample_weight,.false.);return
  end select
  value=r2_score(y,predict_matrix_regressor(model,x),sample_weight=sample_weight)
 end function
 recursive subroutine fit_matrix_regressor_csr(model,x,y,sample_weight)
  class(*),intent(inout)::model
  type(csr_matrix),intent(in)::x
  real(dp),intent(in)::y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  type(composition_matrix)::input
  call require(size(y,2)>0,'matrix regression needs a response')
  select type(model)
  class is(dense_transformer)
   input%sparse=x;call model%bridge_fit_regression(input,y,.false.,sample_weight)
  type is(bagging_regressor)
   call model%fit(x,y,sample_weight=sample_weight)
  class is(decision_tree_regressor);call model%fit(x,y,sample_weight)
  class is(random_forest_regressor);call model%fit(x,y,sample_weight)
  type is(svr);call require(size(y,2)==1,'SVR matrix fit requires one response');call model%fit(x,y(:,1),sample_weight)
  type is(nu_svr);call require(size(y,2)==1,'SVR matrix fit requires one response');call model%fit(x,y(:,1),sample_weight)
  type is(linear_svr);call require(size(y,2)==1,'SVR matrix fit requires one response');call model%fit(x,y(:,1),sample_weight)
  type is(linear_regression);call model%fit(x,y,sample_weight)
  type is(ridge);call model%fit(x,y,sample_weight)
  class is(elastic_net);call model%fit(x,y,sample_weight)
  type is(kernel_ridge);call model%fit(x,y,sample_weight)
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
  class default;call require(.false.,'regressor has no native CSR matrix fit bridge')
  end select
 end subroutine
 recursive function predict_matrix_regressor_csr(model,x)result(y)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),allocatable::y(:,:),vector(:)
  integer::i,j,k
  type(composition_matrix)::input
  type(matrix_prediction)::response
  select type(model)
  class is(dense_transformer)
   input%sparse=x;response=model%bridge_response_readonly(input,'predict');y=response%values
  type is(bagging_regressor);y=model%predict_matrix(x)
  class is(decision_tree_regressor);y=model%predict_multi(x)
  class is(random_forest_regressor);y=model%predict_multi(x)
  type is(theil_sen_regressor);vector=model%predict(x);y=reshape(vector,[size(vector),1])
  type is(svr);vector=model%predict(x);y=reshape(vector,[size(vector),1])
  type is(nu_svr);vector=model%predict(x);y=reshape(vector,[size(vector),1])
  type is(linear_svr);vector=model%predict(x);y=reshape(vector,[size(vector),1])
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
  class is(multi_task_elastic_net)
   call x%validate()
   call require(x%n_rows>0.and.x%n_cols>0,'multi-task CSR query must be nonempty')
   call require(allocated(model%coef_).and.allocated(model%intercept_),'multi-task CSR prediction before fit')
   call require(x%n_cols==size(model%coef_,2),'multi-task CSR query feature width mismatch')
   call require(all(ieee_is_finite(x%data)),'multi-task CSR query contains NaN or infinity')
   allocate(y(x%n_rows,size(model%coef_,1)));y=0
   do j=1,size(y,2)
    do i=1,x%n_rows
     do k=x%indptr(i),x%indptr(i+1)-1
      y(i,j)=ieee_difference(y(i,j),-ieee_product(x%data(k),model%coef_(j,x%indices(k))))
     end do
     y(i,j)=ieee_difference(y(i,j),-model%intercept_(j))
    end do
   end do
  class is(elastic_net);y=model%predict_matrix(x)
  type is(kneighbors_regressor)
   block
    type(kneighbors_regressor)::copy
    copy=model;y=copy%predict_matrix(x)
   end block
  type is(radius_neighbors_regressor)
   block
    type(radius_neighbors_regressor)::copy
    copy=model;y=copy%predict_matrix(x)
   end block
  type is(dummy_regressor);y=model%predict_multi(x)
  type is(mlp_regressor);y=model%predict_multioutput(x)
  class default;call require(.false.,'regressor has no native CSR matrix predict bridge')
  end select
 end function
 recursive real(dp)function score_matrix_regressor_csr(model,x,y,sample_weight)result(value)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),intent(in)::y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  type(composition_matrix)::input
  select type(model)
  class is(dense_transformer)
   input%sparse=x;value=model%bridge_score_readonly(input,y,sample_weight,.false.);return
  end select
  value=r2_score(y,predict_matrix_regressor(model,x),sample_weight=sample_weight)
 end function
end module
