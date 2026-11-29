program boosting_ensembles_invalid_driver
  use sklearn_common,only:dp
  use sklearn_voting,only:voting_estimator,voting_classifier
  use sklearn_stacking,only:stacking_regressor
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier,hist_gradient_boosting_regressor
  use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier
  use sklearn_naive_bayes,only:gaussian_nb
  use sklearn_linear_model,only:linear_regression
  use, intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(voting_estimator)::bases(2)
  type(voting_classifier)::voter
  type(stacking_regressor)::stack
  type(hist_gradient_boosting_classifier)::hc
  type(hist_gradient_boosting_regressor)::hr
  type(gradient_boosting_classifier)::gc
  type(gaussian_nb)::nb
  type(linear_regression)::final
  real(dp)::x(24,3),y(24)
  real(dp),allocatable::p(:,:),v(:)
  integer::labels(24),i
  character(40)::name
  call get_command_argument(1,name)
  do i=1,24
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp)]
    y(i)=real(i,dp);labels(i)=mod(i,2)
  end do
  hc%max_iter=2;hc%min_samples_leaf=3;hr%max_iter=2;hr%min_samples_leaf=3;gc%n_estimators=2
  bases(1)%name='a';bases(2)%name='b';voter%voting='soft';stack%cv=3;stack%passthrough=.true.
  select case(trim(name))
  case('classic_nan_fit','classic_nan_query')
    allocate(bases(1)%estimator,source=gc);allocate(bases(2)%estimator,source=gc)
    if(name=='classic_nan_fit')x(1,1)=ieee_value(0._dp,ieee_quiet_nan)
    call voter%fit(x,labels,bases);x(1,1)=ieee_value(0._dp,ieee_quiet_nan)
    p=voter%predict_proba(x)
  case('hist_category_inf')
    hc%categorical_indices=[3];x(1,3)=ieee_value(0._dp,ieee_positive_inf)
    allocate(bases(1)%estimator,source=hc);allocate(bases(2)%estimator,source=hc)
    call voter%fit(x,labels,bases)
  case('single_probability_width')
    allocate(bases(1)%estimator,source=hc);allocate(bases(2)%estimator,source=nb)
    call voter%fit(x,0*labels,bases);p=voter%predict_proba(x)
  case('stack_final_nan_fit','stack_final_nan_query')
    allocate(bases(1)%estimator,source=hr);allocate(bases(2)%estimator,source=hr)
    if(name=='stack_final_nan_fit')x(1,1)=ieee_value(0._dp,ieee_quiet_nan)
    call stack%fit(x,y,bases,final);x(1,1)=ieee_value(0._dp,ieee_quiet_nan)
    v=stack%predict(x)
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
