! Joint-target Bagging leaf adapters: sklearn 1.6.1 ensemble/_bagging.py.
! Existing sklearn BSD notices apply; native typed dispatch is original MIT.
module sklearn_bagging_joint
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 use sklearn_linear_model,only:linear_regression,ridge,elastic_net
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_neighbors,only:kneighbors_regressor
 use sklearn_dummy,only:dummy_regressor
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_neural_network,only:mlp_regressor
 use sklearn_base_dispatch,only:regression
 use sklearn_sparse_leaf_dispatch,only:sparse_regression
 implicit none
 private
 public::bagging_joint_supported,bagging_joint_fit,bagging_joint_predict
 interface bagging_joint_fit
  module procedure joint_fit_dense,joint_fit_csr
 end interface
 interface bagging_joint_predict
  module procedure joint_predict_dense,joint_predict_csr
 end interface
contains
 logical function bagging_joint_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.true.
  select type(model)
  type is(linear_regression)
  type is(ridge)
  class is(elastic_net)
  class is(decision_tree_regressor)
  type is(kneighbors_regressor)
  type is(dummy_regressor)
  type is(kernel_ridge)
  type is(mlp_regressor)
  class default;ok=.false.
  end select
 end function
 subroutine joint_fit_dense(model,x,y,w)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),optional,intent(in)::w(:)
  select type(model)
  type is(linear_regression);call model%fit(x,y,w)
  type is(ridge);call model%fit(x,y,w)
  class is(elastic_net);call model%fit(x,y,w)
  class is(decision_tree_regressor);call model%fit(x,y,w)
  type is(kernel_ridge);call model%fit(x,y,w)
  type is(dummy_regressor);call model%fit(x,y,w)
  type is(kneighbors_regressor)
   call require(.not.present(w),'KNN joint Bagging has no weighted fit');call model%fit(x,y)
  type is(mlp_regressor)
   call require(.not.present(w),'MLP joint Bagging has no weighted fit');call model%fit(x,y)
  class default;call require(.false.,'Bagging base has no joint multi-target fit')
  end select
 end subroutine
 subroutine joint_fit_csr(model,x,y,w)
  class(*),intent(inout)::model
  type(csr_matrix),intent(in)::x
  real(dp),intent(in)::y(:,:)
  real(dp),optional,intent(in)::w(:)
  select type(model)
  type is(linear_regression);call model%fit(x,y,w)
  type is(ridge);call model%fit(x,y,w)
  class is(elastic_net);call model%fit(x,y,w)
  class is(decision_tree_regressor);call model%fit(x,y,w)
  type is(kernel_ridge);call model%fit(x,y,w)
  type is(dummy_regressor);call model%fit(x,y,w)
  type is(kneighbors_regressor)
   call require(.not.present(w),'KNN joint Bagging has no weighted fit');call model%fit(x,y)
  type is(mlp_regressor)
   call require(.not.present(w),'MLP joint Bagging has no weighted fit');call model%fit(x,y)
  class default;call require(.false.,'Bagging base has no native CSR joint multi-target fit')
  end select
 end subroutine
 function joint_predict_dense(model,x)result(y)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::y(:,:),v(:)
  select type(model)
  type is(linear_regression)
   if(model%matrix_target_)then
    y=model%predict_matrix(x)
   else
    v=model%predict(x);y=reshape(v,[size(v),1])
   end if
  type is(ridge)
   if(model%matrix_target_)then
    y=model%predict_matrix(x)
   else
    v=model%predict(x);y=reshape(v,[size(v),1])
   end if
  class is(elastic_net);y=model%predict_matrix(x)
  class is(decision_tree_regressor);y=model%predict_multi(x)
  type is(kernel_ridge);y=model%predict_multi(x)
  type is(dummy_regressor);y=model%predict_multi(x)
  type is(kneighbors_regressor);y=model%predict_matrix(x)
  type is(mlp_regressor);y=model%predict_multioutput(x)
  class default;v=regression(model,x);y=reshape(v,[size(v),1])
  end select
 end function
 function joint_predict_csr(model,x)result(y)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),allocatable::y(:,:),v(:)
  select type(model)
  type is(linear_regression)
   if(model%matrix_target_)then
    y=model%predict_matrix(x)
   else
    v=model%predict(x);y=reshape(v,[size(v),1])
   end if
  type is(ridge)
   if(model%matrix_target_)then
    y=model%predict_matrix(x)
   else
    v=model%predict(x);y=reshape(v,[size(v),1])
   end if
  class is(elastic_net);y=model%predict_matrix(x)
  class is(decision_tree_regressor);y=model%predict_multi(x)
  type is(kernel_ridge);y=model%predict_multi(x)
  type is(dummy_regressor);y=model%predict_multi(x)
  type is(kneighbors_regressor)
   block
    type(kneighbors_regressor)::copy
    copy=model;y=copy%predict_matrix(x)
   end block
  type is(mlp_regressor);y=model%predict_multioutput(x)
  class default;v=sparse_regression(model,x);y=reshape(v,[size(v),1])
  end select
 end function
end module
