! CSR leaf dispatch for typed composition; sklearn contracts retain BSD notices.
! Storage routing and adapters are original MIT integration.
module sklearn_sparse_leaf_dispatch
 use sklearn_classic_gradient_boosting,only:gradient_boosting_regressor,gradient_boosting_classifier
 use sklearn_adaboost,only:adaboost_classifier
 use sklearn_adaboost_regression,only:adaboost_regressor
 use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor
 use sklearn_common,only:dp,require
 use sklearn_discriminant_analysis,only:linear_discriminant_analysis,lda_classifier_coefficients
 use sklearn_sparse,only:csr_matrix
 use sklearn_linear_model,only:linear_regression,ridge,elastic_net,logistic_regression,perceptron, &
   passive_aggressive_classifier,passive_aggressive_regressor,huber_regressor,ransac_regressor,tweedie_regressor
 use sklearn_sgd,only:sgd_classifier,sgd_regressor
 use sklearn_quantile,only:quantile_regressor
 use sklearn_naive_bayes,only:multinomial_nb
 use sklearn_neighbors,only:kneighbors_classifier,radius_neighbors_classifier,kneighbors_regressor,radius_neighbors_regressor
 use sklearn_svm,only:svc,nu_svc,linear_svc,svr,nu_svr,linear_svr
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_neural_network,only:mlp_classifier,mlp_regressor
 implicit none
 private
 public::sparse_leaf_supported
 public::sparse_train_classifier,sparse_train_regressor,sparse_labels,sparse_regression,sparse_probabilities,sparse_decisions
contains
 logical function sparse_leaf_supported(model,classifier)result(ok)
  class(*),intent(in)::model
  logical,intent(in)::classifier
  ok=.true.
  if(classifier)then
   select type(model)
   class is(decision_tree_classifier)
   type is(gradient_boosting_classifier)
   type is(adaboost_classifier)
   class is(logistic_regression)
   type is(sgd_classifier)
   class is(multinomial_nb)
   type is(perceptron)
   type is(passive_aggressive_classifier)
   type is(kneighbors_classifier)
   type is(radius_neighbors_classifier)
   type is(linear_svc)
   type is(svc)
   type is(nu_svc)
   type is(dummy_classifier)
   type is(mlp_classifier)
   class default;ok=.false.
   end select
  else
   select type(model)
   class is(decision_tree_regressor)
   type is(gradient_boosting_regressor)
   type is(adaboost_regressor)
   type is(svr)
   type is(nu_svr)
   type is(linear_svr)
   type is(linear_regression)
   type is(ridge)
   class is(elastic_net)
   type is(sgd_regressor)
   type is(passive_aggressive_regressor)
   type is(quantile_regressor)
   type is(huber_regressor)
   type is(ransac_regressor)
   class is(tweedie_regressor)
   type is(kneighbors_regressor)
   type is(radius_neighbors_regressor)
   type is(dummy_regressor)
   type is(kernel_ridge)
   type is(mlp_regressor)
   class default;ok=.false.
   end select
  end if
 end function
 subroutine sparse_train_classifier(model,x,y,weights)
  class(*),intent(inout)::model
  type(csr_matrix),intent(in)::x
  integer,intent(in)::y(:)
  real(dp),optional,intent(in)::weights(:)
  select type(model)
  class is(decision_tree_classifier);call model%fit(x,y,weights)
  type is(gradient_boosting_classifier);call model%fit(x,y,weights)
  type is(adaboost_classifier);call model%fit(x,y,weights)
  class is(logistic_regression)
   call model%fit(x,y,weights)
  type is(sgd_classifier)
   call model%fit(x,y,weights)
  class is(multinomial_nb)
   call model%fit(x,y,weights)
  type is(perceptron)
   call model%fit(x,y,weights)
  type is(passive_aggressive_classifier)
   call require(.not.present(weights),'passive_aggressive_classifier CSR fit does not accept sample_weight')
   call model%fit(x,y)
  type is(kneighbors_classifier)
   call require(.not.present(weights),'kneighbors_classifier CSR fit does not accept sample_weight')
   call model%fit(x,y)
  type is(radius_neighbors_classifier)
   call require(.not.present(weights),'radius_neighbors_classifier CSR fit does not accept sample_weight')
   call model%fit(x,y)
  type is(linear_svc)
   call model%fit(x,y,weights)
  type is(svc)
   call model%fit(x,y,weights)
  type is(nu_svc)
   call model%fit(x,y,weights)
  type is(dummy_classifier)
   call model%fit(x,y,weights)
  type is(mlp_classifier)
   call require(.not.present(weights),'mlp_classifier CSR fit does not accept sample_weight')
   call model%fit(x,y)
  class default;call require(.false.,'Pipeline final classifier has no native CSR fit bridge')
  end select
 end subroutine
 subroutine sparse_train_regressor(model,x,y,weights)
  class(*),intent(inout)::model
  type(csr_matrix),intent(in)::x
  real(dp),intent(in)::y(:)
  real(dp),optional,intent(in)::weights(:)
  select type(model)
  class is(decision_tree_regressor);call model%fit(x,y,weights)
  type is(gradient_boosting_regressor);call model%fit(x,y,weights)
  type is(adaboost_regressor);call model%fit(x,y,weights)
  type is(svr);call model%fit(x,y,weights)
  type is(nu_svr);call model%fit(x,y,weights)
  type is(linear_svr);call model%fit(x,y,weights)
  class is(linear_regression)
   call model%fit(x,y,weights)
  class is(elastic_net)
   call model%fit(x,y,weights)
  type is(sgd_regressor)
   call model%fit(x,y,weights)
  type is(passive_aggressive_regressor)
   call require(.not.present(weights),'passive_aggressive_regressor CSR fit does not accept sample_weight')
   call model%fit(x,y)
  type is(quantile_regressor)
   call model%fit(x,y,weights)
  type is(huber_regressor)
   call model%fit(x,y,weights)
  type is(ransac_regressor)
   call model%fit(x,y,weights)
  class is(tweedie_regressor)
   call model%fit(x,y,weights)
  type is(kneighbors_regressor)
   call require(.not.present(weights),'kneighbors_regressor CSR fit does not accept sample_weight')
   call model%fit(x,y)
  type is(radius_neighbors_regressor)
   call require(.not.present(weights),'radius_neighbors_regressor CSR fit does not accept sample_weight')
   call model%fit(x,y)
  type is(dummy_regressor)
   call model%fit(x,y,weights)
  type is(kernel_ridge)
   call model%fit(x,y,weights)
  type is(mlp_regressor)
   call require(.not.present(weights),'mlp_regressor CSR fit does not accept sample_weight')
   call model%fit(x,y)
  class default;call require(.false.,'Pipeline final regressor has no native CSR fit bridge')
  end select
 end subroutine
 function sparse_labels(model,x)result(values)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  integer,allocatable::values(:)
  select type(model)
  class is(linear_discriminant_analysis)
   block
    real(dp),allocatable::scores(:,:)
    integer::i
    scores=lda_csr_decisions(model,x);allocate(values(x%n_rows))
    if(size(model%classes_)==2)then
     values=merge(model%classes_(2),model%classes_(1),scores(:,1)>0)
    else
     do i=1,x%n_rows
      values(i)=model%classes_(maxloc(scores(i,:),dim=1))
     enddo
    endif
   end block
  class is(decision_tree_classifier);values=model%predict(x)
  type is(gradient_boosting_classifier);values=model%predict(x)
  type is(adaboost_classifier);values=model%predict(x)
  class is(logistic_regression);values=model%predict(x)
  type is(sgd_classifier);values=model%predict(x)
  class is(multinomial_nb);values=model%predict(x)
  type is(perceptron);values=model%predict(x)
  type is(passive_aggressive_classifier);values=model%predict(x)
  type is(kneighbors_classifier)
   block
    type(kneighbors_classifier)::copy
    copy=model;values=copy%predict(x)
   end block
  type is(radius_neighbors_classifier)
   block
    type(radius_neighbors_classifier)::copy
    copy=model;values=copy%predict(x)
   end block
  type is(linear_svc);values=model%predict(x)
  type is(svc);values=model%predict(x)
  type is(nu_svc);values=model%predict(x)
  type is(dummy_classifier);values=model%predict(x)
  type is(mlp_classifier);values=model%predict(x)
  class default;call require(.false.,'Pipeline final estimator has no native CSR labels bridge')
  end select
 end function
 function sparse_regression(model,x)result(values)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),allocatable::values(:)
  select type(model)
  class is(decision_tree_regressor);values=model%predict(x)
  type is(gradient_boosting_regressor);values=model%predict(x)
  type is(adaboost_regressor);values=model%predict(x)
  type is(svr);values=model%predict(x)
  type is(nu_svr);values=model%predict(x)
  type is(linear_svr);values=model%predict(x)
  class is(linear_regression);values=model%predict(x)
  class is(elastic_net);values=model%predict(x)
  type is(sgd_regressor);values=model%predict(x)
  type is(passive_aggressive_regressor);values=model%predict(x)
  type is(quantile_regressor);values=model%predict(x)
  type is(huber_regressor);values=model%predict(x)
  type is(ransac_regressor);values=model%predict(x)
  class is(tweedie_regressor);values=model%predict(x)
  type is(kneighbors_regressor)
   block
    type(kneighbors_regressor)::copy
    copy=model;values=copy%predict(x)
   end block
  type is(radius_neighbors_regressor)
   block
    type(radius_neighbors_regressor)::copy
    copy=model;values=copy%predict(x)
   end block
  type is(dummy_regressor);values=model%predict(x)
  type is(kernel_ridge);values=model%predict(x)
  type is(mlp_regressor);values=model%predict(x)
  class default;call require(.false.,'Pipeline final estimator has no native CSR regression bridge')
  end select
 end function
 function sparse_probabilities(model,x)result(values)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),allocatable::values(:,:)
  select type(model)
  class is(linear_discriminant_analysis)
   block
    real(dp),allocatable::scores(:,:)
    real(dp)::e
    integer::i
    call require(size(model%classes_)>1,'sklearn single-class LDA predict_proba has no two-dimensional decision array')
    scores=lda_csr_decisions(model,x);allocate(values(x%n_rows,size(model%classes_)))
    if(size(model%classes_)==2)then
     do i=1,x%n_rows
      if(scores(i,1)>=0)then
       values(i,2)=1/(1+exp(-scores(i,1)))
      else
       e=exp(scores(i,1));values(i,2)=e/(1+e)
      endif
      values(i,1)=1-values(i,2)
     enddo
    else
     do i=1,x%n_rows
      values(i,:)=exp(scores(i,:)-maxval(scores(i,:)))
      values(i,:)=values(i,:)/sum(values(i,:))
     enddo
    endif
   end block
  class is(decision_tree_classifier);values=model%predict_proba(x)
  type is(gradient_boosting_classifier);values=model%predict_proba(x)
  type is(adaboost_classifier);values=model%predict_proba(x)
  class is(logistic_regression);values=model%predict_proba(x)
  type is(sgd_classifier);values=model%predict_proba(x)
  class is(multinomial_nb);values=model%predict_proba(x)
  type is(kneighbors_classifier)
   block
    type(kneighbors_classifier)::copy
    copy=model;values=copy%predict_proba(x)
   end block
  type is(radius_neighbors_classifier)
   block
    type(radius_neighbors_classifier)::copy
    copy=model;values=copy%predict_proba(x)
   end block
  type is(svc);values=model%predict_proba(x)
  type is(nu_svc);values=model%predict_proba(x)
  type is(dummy_classifier);values=model%predict_proba(x)
  type is(mlp_classifier);values=model%predict_proba(x)
  class default;call require(.false.,'Pipeline final estimator has no native CSR probabilities bridge')
  end select
 end function
 function sparse_decisions(model,x)result(values)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),allocatable::values(:,:)
  select type(model)
  class is(linear_discriminant_analysis);values=lda_csr_decisions(model,x)
  type is(gradient_boosting_classifier);values=model%decision_function(x)
  type is(adaboost_classifier);values=model%decision_function(x)
  class is(logistic_regression);values=model%decision_function(x)
  type is(sgd_classifier);values=model%decision_function(x)
  type is(perceptron);values=model%decision_function(x)
  type is(passive_aggressive_classifier);values=model%decision_function(x)
  type is(linear_svc);values=model%decision_function(x)
  type is(svc);values=model%decision_function(x)
  type is(nu_svc);values=model%decision_function(x)
  class default;call require(.false.,'Pipeline final estimator has no native CSR decisions bridge')
  end select
 end function
 function lda_csr_decisions(model,x)result(values)
  class(linear_discriminant_analysis),intent(in)::model
  type(csr_matrix),intent(in)::x
  real(dp),allocatable::values(:,:),coef(:,:),bias(:)
  coef=lda_classifier_coefficients(model)
  call require(x%n_rows>0.and.x%n_cols==model%n_features_in_,'LDA CSR query shape mismatch')
  if(size(model%classes_)==2)then
   bias=model%intercept_(2:2)-model%intercept_(1:1)
  else
   bias=model%intercept_
  endif
  values=x%matmul(transpose(coef))+spread(bias,1,x%n_rows)
 end function
end module
