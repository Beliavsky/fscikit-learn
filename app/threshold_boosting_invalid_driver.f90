program threshold_boosting_invalid_driver
  use sklearn_common,only:dp
  use sklearn_threshold,only:fixed_threshold_classifier,tuned_threshold_classifier_cv
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting,only:gradient_boosting_classifier
  use, intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(fixed_threshold_classifier)::fixed
  type(tuned_threshold_classifier_cv)::tuned
  type(hist_gradient_boosting_classifier)::hist
  type(gradient_boosting_classifier)::classic
  real(dp)::x(24,3)
  integer::y(24),i
  integer,allocatable::predicted(:)
  character(40)::name
  call get_command_argument(1,name)
  do i=1,24
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp)];y(i)=mod(i,2)
  end do
  hist%max_iter=3;hist%min_samples_leaf=3;classic%n_estimators=3;tuned%cv=3
  select case(trim(name))
  case('fixed_classic_nan_fit','tuned_classic_nan_fit')
    x(1,1)=ieee_value(0._dp,ieee_quiet_nan)
    if(name=='fixed_classic_nan_fit')then
      call fixed%fit(x,y,classic)
    else
      call tuned%fit(x,y,classic)
    end if
  case('classic_nan_query')
    call fixed%fit(x,y,classic);x(1,1)=ieee_value(0._dp,ieee_quiet_nan);predicted=fixed%predict(x)
  case('category_inf')
    hist%categorical_indices=[3];x(1,3)=ieee_value(0._dp,ieee_positive_inf);call fixed%fit(x,y,hist)
  case('constraint_width')
    hist%monotonic_cst=[1,0];call tuned%fit(x,y,hist)
  case('constant_curve')
    x=0;call tuned%fit(x,y,hist)
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
