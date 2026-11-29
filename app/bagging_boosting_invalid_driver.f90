program bagging_boosting_invalid_driver
  use sklearn_common,only:dp
  use sklearn_bagging,only:bagging_classifier
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier
  use, intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(bagging_classifier)::model
  type(hist_gradient_boosting_classifier)::hist
  type(gradient_boosting_classifier)::classic
  real(dp)::x(24,3)
  real(dp),allocatable::p(:,:)
  integer::y(24),i
  character(40)::name
  call get_command_argument(1,name)
  do i=1,24
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp)];y(i)=mod(i,2)
  end do
  model%n_estimators=3;hist%max_iter=2;hist%min_samples_leaf=3;classic%n_estimators=2
  select case(trim(name))
  case('classic_nan_fit','classic_nan_query')
    if(name=='classic_nan_fit')x(1,1)=ieee_value(0._dp,ieee_quiet_nan)
    call model%fit(x,y,classic);x(1,1)=ieee_value(0._dp,ieee_quiet_nan)
    p=model%predict_proba(x)
  case('hist_category_inf')
    hist%categorical_indices=[3];x(1,3)=ieee_value(0._dp,ieee_positive_inf)
    call model%fit(x,y,hist)
  case('single_probability','single_oob')
    model%oob_score=name=='single_oob';call model%fit(x,0*y,hist)
    p=model%predict_proba(x)
  case('constraint_width')
    hist%monotonic_cst=[1,0,0];model%max_features=2;call model%fit(x,y,hist)
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
