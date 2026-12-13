! RFE estimator adapters: sklearn 1.6.1 feature_selection/_base.py and _rfe.py.
! Original typed dispatch is MIT; upstream BSD attribution remains retained.
module sklearn_recursive_bases
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_discriminant_analysis,only:linear_discriminant_analysis,lda_classifier_coefficients
  use sklearn_common,only:dp,require
  use sklearn_base_dispatch,only:base_supported,train_regressor,train_classifier,regression,labels,probabilities,decisions
  use sklearn_sparse_leaf_dispatch,only:sparse_leaf_supported,sparse_train_regressor,sparse_train_classifier, &
    sparse_regression,sparse_labels,sparse_probabilities,sparse_decisions
  use sklearn_sparse,only:csr_matrix
  use sklearn_linear_model,only:linear_regression,logistic_regression,ransac_regressor,perceptron,passive_aggressive_classifier,tweedie_regressor,elastic_net
  use sklearn_metrics,only:r2_score,accuracy_score
  use sklearn_sgd,only:sgd_regressor,sgd_classifier
  use sklearn_ridge_classification,only:ridge_classifier
  use sklearn_quantile,only:quantile_regressor
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor,hist_gradient_boosting_classifier,reset_hist_boosting_fit
  use sklearn_bagging,only:bagging_regressor,bagging_classifier,reset_bagging_fit
  use sklearn_tree,only:decision_tree_regressor,decision_tree_classifier
  use sklearn_ensemble,only:random_forest_regressor,random_forest_classifier,reset_forest_fit
  use sklearn_classic_gradient_boosting,only:gradient_boosting_regressor,gradient_boosting_classifier,reset_boosting_fit
  use sklearn_adaboost,only:adaboost_classifier
  use sklearn_adaboost_regression,only:adaboost_regressor
  use sklearn_svm,only:linear_svc,linear_svr,svc,nu_svc,svr,nu_svr,reset_svc_fit
  use sklearn_nu_classification,only:reset_nu_svc_fit
  use sklearn_svm_clone,only:reset_svm_regression_clone
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_mlp_adapters,only:reset_mlp_fit
  use sklearn_multitask,only:multi_task_elastic_net
  use sklearn_ieee_math,only:ieee_product,ieee_difference
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  private
  public::recursive_supported,recursive_reset,recursive_train,recursive_regression,recursive_labels
  public::recursive_probabilities,recursive_decisions,recursive_importances,recursive_importance_callback,recursive_class_targets
  public::recursive_score,recursive_allows_nan
  abstract interface
    subroutine recursive_importance_callback(model,values)
      import dp
      class(*),intent(in)::model
      real(dp),allocatable,intent(out)::values(:,:)
    end subroutine
  end interface
contains
  recursive logical function recursive_allows_nan(model)result(ok)
    class(*),intent(in)::model
    ok=.false.
    select type(model)
    class is(dense_transformer);ok=model%bridge_allows_nan()
    type is(hist_gradient_boosting_regressor);ok=.true.
    type is(hist_gradient_boosting_classifier);ok=.true.
    type is(bagging_regressor)
      ok=.true.;if(allocated(model%estimator))ok=recursive_allows_nan(model%estimator)
    type is(bagging_classifier)
      ok=.true.;if(allocated(model%estimator))ok=recursive_allows_nan(model%estimator)
    class is(decision_tree_regressor)
      ok=any(model%criterion==[character(16)::'squared_error','friedman_mse','poisson'])
    class is(decision_tree_classifier)
      ok=any(model%criterion==[character(16)::'gini','entropy','log_loss'])
    class is(random_forest_regressor)
      ok=any(model%criterion==[character(16)::'squared_error','friedman_mse','poisson'])
    class is(random_forest_classifier)
      ok=any(model%criterion==[character(16)::'gini','entropy','log_loss'])
    end select
  end function
  recursive real(dp)function recursive_score(model,x,stored,yr,yi,sample_weight)result(value)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    type(composition_matrix)::input
    real(dp),allocatable::target(:,:)
    select type(model)
    class is(dense_transformer)
      if(present(stored))then
        input%sparse=stored
      else
        input%dense=x
      endif
      if(present(yi))then
        target=reshape(real(yi,dp),[size(yi),1])
      else
        target=reshape(yr,[size(yr),1])
      endif
      value=model%bridge_score_readonly(input,target,sample_weight,.true.);return
    class is(tweedie_regressor)
      if(present(stored))then
        value=model%score(stored,yr,sample_weight)
      else
        value=model%score(x,yr,sample_weight)
      endif
      return
    end select
    if(present(yi))then
      value=accuracy_score(yi,recursive_labels(model,x,stored),sample_weight=sample_weight)
    else
      value=r2_score(yr,recursive_regression(model,x,stored),sample_weight=sample_weight)
    endif
  end function
  recursive logical function recursive_supported(model,classifier,sparse)result(ok)
    class(*),intent(in)::model
    logical,intent(in)::classifier
    logical,optional,intent(in)::sparse
    ok=base_supported(model,classifier)
    if(present(sparse))then
      if(sparse)ok=sparse_leaf_supported(model,classifier)
    endif
    select type(model)
    class is(dense_transformer);ok=model%bridge_kind()==merge(1,2,classifier)
    type is(bagging_regressor);ok=.not.classifier
    type is(bagging_classifier);ok=classifier
    class is(random_forest_regressor);ok=.not.classifier
    class is(random_forest_classifier);ok=classifier
    class is(ridge_classifier);ok=classifier
    end select
  end function
  recursive function recursive_class_targets(y)result(labels)
    real(dp),intent(in)::y(:)
    integer,allocatable::labels(:)
    call require(all(ieee_is_finite(y)),'RFE class targets must be finite')
    call require(all(abs(y)<real(huge(1),dp)),'RFE class targets exceed integer range')
    call require(all(y==anint(y)),'RFE class targets must be integral')
    labels=nint(y)
  end function
  recursive subroutine recursive_reset(model)
    class(*),intent(inout)::model
    call reset_sgd_fit(model);call reset_mlp_fit(model);call reset_boosting_fit(model)
    call reset_forest_fit(model);call reset_svm_regression_clone(model)
    call reset_hist_boosting_fit(model);call reset_bagging_fit(model)
    select type(model)
    class is(dense_transformer);call model%bridge_reset()
    type is(svc);call reset_svc_fit(model)
    type is(nu_svc);call reset_nu_svc_fit(model)
    end select
  end subroutine
  recursive subroutine recursive_train(model,x,stored,yr,yi,sample_weight)
    class(*),intent(inout)::model
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    type(composition_matrix)::input
    select type(model)
    class is(dense_transformer)
      if(present(stored))then
        input%sparse=stored
      else
        input%dense=x
      endif
      if(present(yi))then
        call model%bridge_fit_classification(input,yi,sample_weight)
      else
        call model%bridge_fit_regression(input,reshape(yr,[size(yr),1]),.true.,sample_weight)
      endif
    type is(bagging_regressor)
      if(present(stored))then
        call model%fit(stored,yr,sample_weight=sample_weight)
      else
        call model%fit(x,yr,sample_weight=sample_weight)
      endif
    type is(bagging_classifier)
      if(present(stored))then
        call model%fit(stored,yi,sample_weight=sample_weight)
      else
        call model%fit(x,yi,sample_weight=sample_weight)
      endif
    class is(linear_regression)
      if(present(stored))then
        call model%fit(stored,yr,sample_weight)
      else
        call model%fit(x,yr,sample_weight)
      endif
    class is(elastic_net)
      if(present(stored))then
        call model%fit(stored,yr,sample_weight)
      else
        call model%fit(x,yr,sample_weight)
      endif
    class is(random_forest_regressor)
      if(present(stored))then
        call model%fit(stored,yr,sample_weight)
      else
        call model%fit(x,yr,sample_weight)
      endif
    class is(random_forest_classifier)
      if(present(stored))then
        call model%fit(stored,yi,sample_weight)
      else
        call model%fit(x,yi,sample_weight)
      endif
    class is(ridge_classifier)
      if(present(stored))then
        call model%fit(stored,yi,sample_weight)
      else
        call model%fit(x,yi,sample_weight)
      endif
    class default
      if(present(stored))then
        if(present(yi))then
          call sparse_train_classifier(model,stored,yi,sample_weight)
        else
          call sparse_train_regressor(model,stored,yr,sample_weight)
        endif
      else if(present(yi))then
        call train_classifier(model,x,yi,sample_weight)
      else
        call train_regressor(model,x,yr,sample_weight)
      endif
    end select
  end subroutine
  recursive function recursive_regression(model,x,stored)result(value)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::value(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    select type(model)
    class is(dense_transformer)
      if(present(stored))then
        input%sparse=stored
      else
        input%dense=x
      endif
      response=model%bridge_response_readonly(input,'predict')
      call require(size(response%values,2)==1,'RFE vector response requires one target column')
      value=response%values(:,1)
    type is(bagging_regressor)
      if(present(stored))then
        value=model%predict(stored)
      else
        value=model%predict(x)
      endif
    class is(random_forest_regressor)
      if(present(stored))then
        value=model%predict(stored)
      else
        value=model%predict(x)
      endif
    class default
      if(present(stored))then
        value=sparse_regression(model,stored)
      else
        value=regression(model,x)
      endif
    end select
  end function
  recursive function recursive_labels(model,x,stored)result(value)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::stored
    integer,allocatable::value(:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    select type(model)
    class is(dense_transformer)
      if(present(stored))then
        input%sparse=stored
      else
        input%dense=x
      endif
      response=model%bridge_response_readonly(input,'predict')
      call require(size(response%values,2)==1,'RFE vector response requires one target column')
      value=nint(response%values(:,1))
    type is(bagging_classifier)
      if(present(stored))then
        value=model%predict(stored)
      else
        value=model%predict(x)
      endif
    class is(random_forest_classifier)
      if(present(stored))then
        value=model%predict(stored)
      else
        value=model%predict(x)
      endif
    class is(ridge_classifier)
      if(present(stored))then
        value=model%predict(stored)
      else
        value=model%predict(x)
      endif
    class default
      if(present(stored))then
        value=sparse_labels(model,stored)
      else
        value=labels(model,x)
      endif
    end select
  end function
  recursive function recursive_probabilities(model,x,stored)result(value)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::value(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    select type(model)
    class is(dense_transformer)
      if(present(stored))then
        input%sparse=stored
      else
        input%dense=x
      endif
      response=model%bridge_response_readonly(input,'predict_proba')
      value=response%values
    type is(bagging_classifier)
      if(present(stored))then
        value=model%predict_proba(stored)
      else
        value=model%predict_proba(x)
      endif
    class is(random_forest_classifier)
      if(present(stored))then
        value=model%predict_proba(stored)
      else
        value=model%predict_proba(x)
      endif
    class default
      if(present(stored))then
        value=sparse_probabilities(model,stored)
      else
        value=probabilities(model,x)
      endif
    end select
  end function
  recursive function recursive_decisions(model,x,stored)result(value)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::value(:,:)
    type(composition_matrix)::input
    type(matrix_prediction)::response
    select type(model)
    class is(dense_transformer)
      if(present(stored))then
        input%sparse=stored
      else
        input%dense=x
      endif
      response=model%bridge_response_readonly(input,'decision_function')
      value=response%values
    type is(bagging_classifier)
      if(present(stored))then
        value=model%decision_function(stored)
      else
        value=model%decision_function(x)
      endif
    class is(ridge_classifier)
      if(present(stored))then
        value=model%decision_function(stored)
      else
        value=model%decision_function(x)
      endif
    class default
      if(present(stored))then
        value=sparse_decisions(model,stored)
      else
        value=decisions(model,x)
      endif
    end select
  end function
  recursive function recursive_importances(model,getter,callback)result(value)
    class(*),intent(in)::model
    character(*),intent(in)::getter
    procedure(recursive_importance_callback),pointer,intent(in)::callback
    real(dp),allocatable::value(:),raw(:,:),vector(:)
    logical::coefficients
    integer::i,j
    coefficients=.true.
    call require(any(getter==[character(24)::'auto','coef_','feature_importances_','callback']).or.index(getter,'named_steps.')==1.or.index(getter,'regressor_.')==1.or.index(getter,'estimator.')==1,'invalid RFE importance_getter')
    if(getter=='callback')then
      call require(associated(callback),'RFE importance callback is unassociated')
      call callback(model,raw)
    else
      select type(model)
      class is(dense_transformer)
        value=model%bridge_importances(getter,2._dp,square=.true.);return
      end select
      call require(any(getter==[character(24)::'auto','coef_','feature_importances_']), &
        'RFE leaf estimator has no requested importance attribute')
      select type(model)
      type is(ransac_regressor)
      class is(linear_regression)
        if(model%matrix_target_)then
          raw=model%coef_matrix_
        else
          vector=model%coef_
        endif
      class is(multi_task_elastic_net);raw=model%coef_
      class is(linear_discriminant_analysis);raw=lda_classifier_coefficients(model)
      class is(logistic_regression);raw=model%coef_
      type is(sgd_regressor);vector=model%coef_
      type is(sgd_classifier);raw=model%coef_
      type is(perceptron);raw=model%coef_
      type is(passive_aggressive_classifier);raw=model%coef_
      class is(ridge_classifier);raw=model%coef_
      type is(quantile_regressor);vector=model%coef_
      type is(linear_svr);vector=model%coef_
      type is(linear_svc);raw=model%coef_
      type is(svr)
        if(model%kernel=='linear')then
          if(allocated(model%coef_))vector=model%coef_
          if(allocated(model%coef_csr_))raw=model%coef_csr_%to_dense()
        endif
      type is(nu_svr)
        if(model%kernel=='linear')then
          if(allocated(model%coef_))vector=model%coef_
          if(allocated(model%coef_csr_))raw=model%coef_csr_%to_dense()
        endif
      type is(svc)
        if(model%kernel=='linear')then
          if(allocated(model%coef_))raw=model%coef_
          if(allocated(model%coef_csr_))raw=model%coef_csr_%to_dense()
        endif
      type is(nu_svc)
        if(model%kernel=='linear')then
          if(allocated(model%coef_))raw=model%coef_
          if(allocated(model%coef_csr_))raw=model%coef_csr_%to_dense()
        endif
      class is(decision_tree_regressor);vector=model%feature_importances_;coefficients=.false.
      class is(decision_tree_classifier);vector=model%feature_importances_;coefficients=.false.
      class is(random_forest_regressor);vector=model%feature_importances_;coefficients=.false.
      class is(random_forest_classifier);vector=model%feature_importances_;coefficients=.false.
      type is(gradient_boosting_regressor);vector=model%feature_importances_;coefficients=.false.
      type is(gradient_boosting_classifier);vector=model%feature_importances_;coefficients=.false.
      type is(adaboost_regressor);vector=model%feature_importances_;coefficients=.false.
      type is(adaboost_classifier);vector=model%feature_importances_;coefficients=.false.
      end select
      if(allocated(vector))raw=reshape(vector,[1,size(vector)])
      call require(allocated(raw),'RFE auto importance requires coef_ or feature_importances_')
      if(getter=='coef_')call require(coefficients,'RFE estimator has no coef_')
      if(getter=='feature_importances_')call require(.not.coefficients,'RFE estimator has no feature_importances_')
    endif
    call require(allocated(raw),'RFE importance callback returned no values')
    call require(size(raw,1)>0.and.size(raw,2)>0,'RFE importance must be nonempty')
    call require(all(ieee_is_finite(raw)),'nonfinite RFE coefficient importance')
    allocate(value(size(raw,2)));value=0
    do j=1,size(raw,2)
      do i=1,size(raw,1)
        value(j)=ieee_difference(value(j),-ieee_product(raw(i,j),raw(i,j)))
      enddo
    enddo
  end function
end module
