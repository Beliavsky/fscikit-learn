! Forest/composite CSR dispatch; common leaves live below ensemble facades.
module sklearn_sparse_base_dispatch
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 use sklearn_bagging,only:bagging_classifier,bagging_regressor
 use sklearn_ensemble,only:random_forest_classifier,random_forest_regressor
 use sklearn_sparse_leaf_dispatch,only:leaf_train_classifier=>sparse_train_classifier, &
   leaf_train_regressor=>sparse_train_regressor,leaf_labels=>sparse_labels, &
   leaf_regression=>sparse_regression,leaf_probabilities=>sparse_probabilities,leaf_decisions=>sparse_decisions
 implicit none
 private
 public::sparse_train_classifier,sparse_train_regressor,sparse_labels,sparse_regression,sparse_probabilities,sparse_decisions
contains
 subroutine sparse_train_classifier(model,x,y,weights)
  class(*),intent(inout)::model
  type(csr_matrix),intent(in)::x
  integer,intent(in)::y(:)
  real(dp),optional,intent(in)::weights(:)
  select type(model)
  type is(bagging_classifier);call model%fit(x,y,sample_weight=weights)
  class is(random_forest_classifier);call model%fit(x,y,weights)
  class default;call leaf_train_classifier(model,x,y,weights)
  end select
 end subroutine
 subroutine sparse_train_regressor(model,x,y,weights)
  class(*),intent(inout)::model
  type(csr_matrix),intent(in)::x
  real(dp),intent(in)::y(:)
  real(dp),optional,intent(in)::weights(:)
  select type(model)
  type is(bagging_regressor);call model%fit(x,y,sample_weight=weights)
  class is(random_forest_regressor);call model%fit(x,y,weights)
  class default;call leaf_train_regressor(model,x,y,weights)
  end select
 end subroutine
 function sparse_labels(model,x)result(values)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  integer,allocatable::values(:)
  select type(model)
  type is(bagging_classifier);values=model%predict(x)
  class is(random_forest_classifier);values=model%predict(x)
  class default;values=leaf_labels(model,x)
  end select
 end function
 function sparse_regression(model,x)result(values)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),allocatable::values(:)
  select type(model)
  type is(bagging_regressor);values=model%predict(x)
  class is(random_forest_regressor);values=model%predict(x)
  class default;values=leaf_regression(model,x)
  end select
 end function
 function sparse_probabilities(model,x)result(values)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),allocatable::values(:,:)
  select type(model)
  type is(bagging_classifier);values=model%predict_proba(x)
  class is(random_forest_classifier);values=model%predict_proba(x)
  class default;values=leaf_probabilities(model,x)
  end select
 end function
 function sparse_decisions(model,x)result(values)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),allocatable::values(:,:)
  select type(model)
  type is(bagging_classifier);values=model%decision_function(x)
  class default;values=leaf_decisions(model,x)
  end select
 end function
end module
