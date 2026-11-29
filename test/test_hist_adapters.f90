program test_hist_adapters
  use sklearn_common,only:dp,require
  use sklearn_hist_gradient_boosting
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_base_dispatch,only:base_supported,base_fitted,base_weighted,base_proba,base_decision
  use sklearn_pipeline,only:pipeline
  use sklearn_search
  use sklearn_validation,only:cross_validate,cross_val_predict,cross_validation_options,cross_validation_result
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_finite
  implicit none
  type(hist_gradient_boosting_regressor)::reg,copy
  type(hist_gradient_boosting_classifier)::clf
  type(pipeline)::chain
  type(grid_search_cv)::search
  type(cross_validation_options)::options
  type(cross_validation_result)::cv
  real(dp)::x(96,2),y(96),w(96)
  integer::labels(96),i
  real(dp),allocatable::pred(:,:),curve(:,:)
  x(:,1)=[(sin(real(i,dp)),i=1,96)];x(:,2)=real([(mod(i,4),i=1,96)],dp)
  y=x(:,1)+merge(1._dp,-1._dp,mod(int(x(:,2)),2)==0);labels=merge(7,-3,y>0);w=1
  x(1,1)=ieee_value(0._dp,ieee_quiet_nan);x(2,1)=ieee_value(0._dp,ieee_positive_inf)
  reg%max_iter=7;reg%min_samples_leaf=3;reg%max_leaf_nodes=5;reg%categorical_features=[.false.,.true.]
  call reg%fit(x,y,w)
  reg%warm_start=.true.;reg%max_iter=3
  copy=reg;call reset_sgd_fit(copy)
  call require(.not.base_fitted(copy).and..not.allocated(copy%predictors_),'histogram clone discards learned trees')
  call require(copy%max_iter==3.and.copy%warm_start,'histogram clone preserves scalar controls')
  call require(all(copy%categorical_features.eqv.reg%categorical_features),'histogram clone preserves categorical controls')
  call copy%fit(x,y)
  curve=copy%compute_partial_dependence_recursion(reshape([0._dp,1._dp],[2,1]),[1])
  call require(size(curve,2)==2,'histogram clone clears sticky explicit-weight history')
  call require(base_supported(reg,.false.).and.base_weighted(reg),'histogram regression adapter capabilities')
  allocate(chain%steps(1));chain%steps(1)%name='hist';allocate(chain%steps(1)%model,source=reg)
  options%cv=3;options%return_estimator=.true.;options%return_train_score=.true.
  cv=cross_validate(chain,x,y,options)
  call require(all(ieee_is_finite(cv%test_score)),'CV delegates NaN/Inf validation to histogram child')
  do i=1,3
    select type(model=>cv%estimators(i)%model)
    type is(pipeline)
      select type(child=>model%steps(1)%model)
      type is(hist_gradient_boosting_regressor)
        call require(child%n_iter_==3,'CV resets prefitted warm histogram estimator in every fold')
      end select
    end select
  end do
  call require(reg%n_iter_==7,'CV preserves caller fitted state')
  allocate(search%estimator,source=chain);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='hist__max_depth'
  search%param_grid(1)%axes(1)%values=[param(),param(2)];search%cv=3
  call search%fit(x,y)
  call require(search%best_index_>0.and.all(ieee_is_finite(search%cv_results_%mean_test_score)), &
    'histogram Pipeline search accepts None parameters and nonfinite X')
  clf%max_iter=7;clf%min_samples_leaf=3;clf%max_leaf_nodes=5;clf%categorical_features=[.false.,.true.]
  call clf%fit(x,labels,w);clf%warm_start=.true.;clf%max_iter=3
  call require(base_supported(clf,.true.).and.base_proba(clf).and.base_decision(clf),'histogram classifier capabilities')
  options%method='predict_proba';pred=cross_val_predict(clf,x,labels,options)
  call require(all(shape(pred)==[96,2]).and.all(abs(sum(pred,dim=2)-1)<1e-12_dp),'histogram out-of-fold probabilities')
  options%method='decision_function';pred=cross_val_predict(clf,x,labels,options)
  call require(all(shape(pred)==[96,1]).and.all(ieee_is_finite(pred)),'histogram out-of-fold decision response')
  print *,'histogram adapter tests passed'
end program
