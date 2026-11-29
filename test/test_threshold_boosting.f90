program test_threshold_boosting
  use sklearn_common,only:dp,require
  use sklearn_threshold,only:fixed_threshold_classifier,tuned_threshold_classifier_cv
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier
  use, intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_finite
  implicit none
  type(fixed_threshold_classifier)::fixed
  type(tuned_threshold_classifier_cv)::tuned
  type(hist_gradient_boosting_classifier)::base
  real(dp)::x(48,3),weight(48)
  real(dp),allocatable::p(:,:)
  integer::y(48),i
  do i=1,48
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp)]
    y(i)=merge(9,-5,x(i,1)>0)
  end do
  x(1,1)=ieee_value(0._dp,ieee_quiet_nan);x(2,2)=ieee_value(0._dp,ieee_positive_inf)
  weight=1;weight(1)=0
  base%max_iter=6;base%min_samples_leaf=3;base%warm_start=.true.;base%categorical_indices=[3]
  call base%fit(x,y,weight);base%max_iter=3
  call fixed%fit(x,y,base,weight);p=fixed%predict_proba(x)
  call require(all(ieee_is_finite(p)),'histogram fixed threshold missing-value prediction')
  call require(base%n_iter_==6,'fixed threshold preserves fitted caller')
  select type(child=>fixed%estimator_)
  type is(hist_gradient_boosting_classifier)
    call require(child%n_iter_==3,'fixed threshold uses fresh fitted clone')
  end select
  tuned%cv=3;tuned%store_cv_results=.true.;call tuned%fit(x,y,base,weight)
  call require(allocated(tuned%thresholds_).and.allocated(tuned%fold_scores_),'histogram tuning stores curve diagnostics')
  call require(ieee_is_finite(tuned%best_threshold_),'histogram tuned threshold is finite')
  call require(base%n_iter_==6,'tuned threshold preserves fitted caller')
  fixed%prefit=.true.;call fixed%fit(x,y,base)
  select type(child=>fixed%estimator_)
  type is(hist_gradient_boosting_classifier)
    call require(child%n_iter_==6,'prefit fixed threshold retains existing fit')
  end select
  tuned%prefit=.true.;tuned%refit=.false.;call tuned%fit(x,y,base)
  p=tuned%predict_proba(x)
  call require(maxval(abs(sum(p,dim=2)-1))<1.e-14_dp,'prefit histogram probabilities normalize')
  print *, 'Boosting threshold missing values, cloning and prefit workflows: PASS'
end program
