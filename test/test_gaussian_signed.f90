program test_gaussian_signed
  use sklearn_naive_bayes,only:gaussian_nb
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(gaussian_nb)::model
  real(dp)::x(2,1),weights(2),tiny(1,1)
  real(dp),allocatable::probability(:,:)
  character(32)::mode
  call get_command_argument(1,mode)
  x(:,1)=[0._dp,2._dp];weights=-1;tiny=3
  select case(trim(mode))
  case('nan_weight');weights(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,[-4,-4],weights)
  case('inf_weight');weights(1)=ieee_value(0._dp,ieee_positive_inf);call model%fit(x,[-4,-4],weights)
  case('negative_range');weights=-huge(1._dp);call model%fit(x,[-4,-4],weights)
  end select
  call require(len_trim(mode)==0,'signed Gaussian guard unexpectedly accepted')
  call model%fit(x,[-4,-4],weights)
  call require(model%class_count_(1)==-2.and.abs(model%theta_(1,1)-1)<1.e-14_dp,'negative Gaussian moments')
  call require(abs(model%var_(1,1)-(1+model%epsilon_))<1.e-14_dp.and.model%class_prior_(1)==1,'negative Gaussian variance/prior')
  probability=model%predict_joint_log_proba(x)
  call require(maxval(abs(probability(:,1)-(-.5_dp*log(2*acos(-1._dp)*(1+model%epsilon_)) &
    -.5_dp/(1+model%epsilon_))))<1.e-14_dp,'Gaussian public joint log probability alias')
  call model%partial_fit(x,[-4,-4],sample_weight=[1._dp,1._dp])
  call require(model%class_count_(1)==0.and.ieee_is_nan(model%theta_(1,1)).and.ieee_is_nan(model%var_(1,1)), &
    'Gaussian zero-total merge moments')
  probability=model%predict_proba(x);call require(all(ieee_is_nan(probability)),'Gaussian zero-total posterior')
  call model%partial_fit(x,[-4,-4],sample_weight=[1._dp,1._dp])
  call require(all(ieee_is_finite(model%theta_)).and.all(ieee_is_finite(model%var_)),'Gaussian zero-mass reinitialization')
  model%var_smoothing=0;call model%fit(x,[-4,-4],[2._dp,-1._dp])
  call require(model%theta_(1,1)==-2.and.model%var_(1,1)==-8,'signed Gaussian negative variance')
  probability=model%predict_proba(x);call require(all(ieee_is_nan(probability)),'negative Gaussian variance posterior')
  call model%fit(tiny,[-4],[-1.e-9_dp])
  call require(model%class_count_(1)==-1.e-9_dp.and.model%theta_(1,1)==0,'negative near-zero Gaussian skip')
  print *,'Signed GaussianNB moments, zero-mass merges, recovery and IEEE likelihoods: PASS'
end program
