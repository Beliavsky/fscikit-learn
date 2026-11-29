program calibrated_boosting_invalid_driver
  use sklearn_common, only: dp
  use sklearn_calibrated_classifier, only: calibrated_classifier_cv
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting, only: gradient_boosting_classifier
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(calibrated_classifier_cv) :: model
  type(hist_gradient_boosting_classifier) :: hist
  type(gradient_boosting_classifier) :: classic
  real(dp) :: x(24,3),w(24)
  real(dp),allocatable :: probability(:,:)
  integer :: y(24),i
  character(40) :: name
  call get_command_argument(1,name)
  do i=1,24
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp)]
    y(i)=mod(i,2)
  end do
  w=1;model%cv=3;hist%max_iter=2;hist%min_samples_leaf=3;classic%n_estimators=2
  select case(trim(name))
  case('prefit_unfit')
    model%prefit=.true.;call model%fit(x,y,hist)
  case('classic_nan_fit')
    x(1,1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,y,classic)
  case('classic_nan_query')
    call model%fit(x,y,classic);x(1,1)=ieee_value(0._dp,ieee_quiet_nan)
    probability=model%predict_proba(x)
  case('category_inf')
    hist%categorical_indices=[3];x(1,3)=ieee_value(0._dp,ieee_positive_inf)
    call model%fit(x,y,hist)
  case('weight_length')
    call model%fit(x,y,hist,w(:23))
  case('weight_nan')
    w(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,y,hist,w)
  case('query_width')
    call model%fit(x,y,hist);probability=model%predict_proba(x(:,:2))
  case('single_cv_margin')
    model%ensemble=.false.;call model%fit(x,0*y,hist)
  case('classic_single')
    call model%fit(x,0*y,classic)
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
