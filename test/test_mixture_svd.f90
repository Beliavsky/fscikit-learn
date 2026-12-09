program test_mixture_svd
  use sklearn_common,only:dp,require
  use sklearn_mixture_svd,only:covariance_sample_factor
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::cov(2,2),factor(2,2),original(2,2),scalar(1,1),one(1,1)
  logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
  character(20)::guard
  call get_command_argument(1,guard)
  if(len_trim(guard)>0)then
    select case(guard)
    case('empty');call covariance_sample_factor(cov(:0,:0),factor(:0,:0))
    case('shape');call covariance_sample_factor(cov,factor(:1,:1))
    case('nonfinite');cov=ieee_value(0._dp,ieee_quiet_nan);call covariance_sample_factor(cov,factor)
    end select
    error stop 'mixture covariance guard unexpectedly accepted'
  endif
  cov=reshape([2._dp,1._dp,1._dp,2._dp],[2,2]);original=cov
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call covariance_sample_factor(cov,factor)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'mixture covariance SVD preserves IEEE state')
  call require(maxval(abs(factor(1,:)+sqrt(1.5_dp)))<2.e-14_dp,'Source leading SVD vector sign')
  call require(maxval(abs(factor(2,:)-[-sqrt(.5_dp),sqrt(.5_dp)]))<2.e-14_dp,'Source trailing SVD vector sign')
  call require(maxval(abs(matmul(transpose(factor),factor)-cov))<2.e-14_dp,'covariance factor reconstruction')
  call require(all(cov==original),'covariance input unchanged')
  cov=0;cov(1,1)=4;cov(2,2)=9;call covariance_sample_factor(cov,factor)
  call require(all(factor==reshape([0._dp,2._dp,3._dp,0._dp],[2,2])),'Source diagonal SVD axis order')
  cov=0;call covariance_sample_factor(cov,factor)
  call require(all(factor==0),'zero covariance factor')
  scalar=9;call covariance_sample_factor(scalar,one)
  call require(one(1,1)==3,'scalar covariance factor')
  scalar=0;call covariance_sample_factor(scalar,one)
  call require(one(1,1)==0,'zero scalar covariance factor')
  print *,'Mixture covariance SVD native passed'
end program
