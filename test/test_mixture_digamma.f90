program test_mixture_digamma
  use sklearn_common,only:dp,require
  use sklearn_mixture_special,only:mixture_digamma
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::x,v(3),y
  real(dp),parameter::arguments(3)=[.3_dp,5.75_dp,30.4_dp]
  integer::i
  logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  y=mixture_digamma(ieee_value(0._dp,ieee_quiet_nan))
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'digamma preserves IEEE state')
  call require(ieee_is_nan(y),'digamma propagates NaN')
  v=mixture_digamma([1._dp,2._dp,.5_dp])
  call require(abs(v(1)+.5772156649015328606_dp)<1.e-15_dp,'digamma unit argument')
  call require(abs(v(2)-v(1)-1)<1.e-15_dp,'digamma integer recurrence')
  call require(abs(v(3)-v(1)+2*log(2._dp))<1.e-15_dp,'digamma half argument')
  do i=1,3
    x=arguments(i)
    call require(abs(mixture_digamma(x+1)-mixture_digamma(x)-1/x)<2.e-14_dp,'digamma recurrence')
  enddo
  call require(abs(mixture_digamma(1.e10_dp)-log(1.e10_dp)+.5e-10_dp)<3.e-15_dp,'digamma asymptotic limit')
  print *,'Mixture digamma native passed'
end program
