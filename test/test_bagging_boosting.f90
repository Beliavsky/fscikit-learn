program test_bagging_boosting
  use sklearn_common,only:dp,require
  use sklearn_bagging,only:bagging_regressor
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor
  use, intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_finite
  implicit none
  type(bagging_regressor)::model
  type(hist_gradient_boosting_regressor)::base
  real(dp)::x(32,3),y(32)
  real(dp),allocatable::p(:),old(:)
  integer::i,b
  do i=1,32
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)];y(i)=real(i,dp)
  end do
  x(1,1)=ieee_value(0._dp,ieee_quiet_nan);x(2,2)=ieee_value(0._dp,ieee_positive_inf)
  base%max_iter=6;base%min_samples_leaf=3;base%warm_start=.true.
  call base%fit(x,y);base%max_iter=3
  model%n_estimators=8;model%oob_score=.true.;call model%fit(x,y,base)
  p=model%predict(x)
  call require(all(ieee_is_finite(p)),'bagging histogram nonfinite queries')
  call require(base%n_iter_==6,'bagging preserves supplied fitted template')
  do b=1,8
    select type(child=>model%estimators_(b)%estimator)
    type is(hist_gradient_boosting_regressor)
      call require(child%n_iter_==3,'bagging freshly fits boosting member')
    end select
  end do
  model%oob_score=.false.;model%warm_start=.false.;model%n_estimators=2
  call model%fit(x,y,base);old=model%predict(x)
  model%warm_start=.true.;model%n_estimators=5;call model%fit(x,y,base)
  call require(size(model%estimators_)==5,'bagging warm start appends members')
  call require(size(model%estimators_samples_)==5,'bagging retains draws for all warm members')
  print *, 'Boosting bagging missing values, fresh clones and warm growth: PASS'
end program
