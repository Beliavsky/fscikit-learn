program test_boosting_ensembles
  use sklearn_common,only:dp,require
  use sklearn_voting,only:voting_classifier,voting_estimator
  use sklearn_stacking,only:stacking_regressor
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier,hist_gradient_boosting_regressor
  use, intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_finite
  implicit none
  type(voting_classifier)::voter
  type(stacking_regressor)::stack
  type(voting_estimator)::bases(2)
  type(hist_gradient_boosting_classifier)::hc
  type(hist_gradient_boosting_regressor)::hr,final
  real(dp)::x(24,2),y(24)
  real(dp),allocatable::p(:,:),predicted(:)
  integer::i
  do i=1,24
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp))];y(i)=real(i,dp)
  end do
  x(1,1)=ieee_value(0._dp,ieee_quiet_nan);x(2,2)=ieee_value(0._dp,ieee_positive_inf)
  hc%max_iter=2;hc%min_samples_leaf=2;hc%warm_start=.true.
  bases(1)%name='a';bases(2)%name='b'
  allocate(bases(1)%estimator,source=hc);allocate(bases(2)%estimator,source=hc)
  voter%voting='soft';call voter%fit(x,[(7,i=1,24)],bases)
  p=voter%predict_proba(x)
  call require(all(shape(p)==[24,2]),'single-class histogram voting keeps two response columns')
  call require(maxval(abs(p(:,1)-1))<1.e-14_dp.and.maxval(abs(p(:,2)))<1.e-14_dp,'single-class voting probabilities')
  call require(all(voter%predict(x)==7),'single-class voting labels')
  call require(all(shape(voter%transform(x))==[24,4]),'single-class flattened voting transform')
  deallocate(bases(1)%estimator,bases(2)%estimator)
  hr%max_iter=2;hr%min_samples_leaf=2;final=hr
  allocate(bases(1)%estimator,source=hr);allocate(bases(2)%estimator,source=hr)
  stack%cv=3;stack%passthrough=.true.;call stack%fit(x,y,bases,final)
  predicted=stack%predict(x)
  call require(all(ieee_is_finite(predicted)),'histogram stacking accepts nonfinite passthrough')
  p=stack%transform(x)
  call require(all(shape(p)==[24,4]),'stacking response and passthrough width')
  print *, 'Boosting voting/stacking validation and one-class responses: PASS'
end program
