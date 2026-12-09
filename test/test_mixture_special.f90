program test_mixture_special
  use sklearn_common,only:dp,require
  use sklearn_mixture_special,only:mixture_gammaln,mixture_betaln
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::value,values(3)
  logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  value=mixture_betaln(1.e8_dp,.5_dp)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'mixture special functions restore IEEE state')
  call require(ieee_is_finite(value),'large-ratio beta normalization remains finite')
  values=mixture_gammaln([1._dp,2._dp,5._dp])
  call require(all(abs(values-[0._dp,0._dp,log(24._dp)])<1.e-14_dp),'positive gamma recurrence and elemental calls')
  call require(abs(mixture_gammaln(.5_dp)-.5_dp*log(acos(-1._dp)))<1.e-14_dp,'half-integer gamma')
  call require(abs(mixture_betaln(1._dp,7._dp)+log(7._dp))<1.e-14_dp,'beta with unit shape')
  call require(mixture_betaln(2.3_dp,4.7_dp)==mixture_betaln(4.7_dp,2.3_dp),'beta symmetry')
  print *,'Mixture special-function native passed'
end program
