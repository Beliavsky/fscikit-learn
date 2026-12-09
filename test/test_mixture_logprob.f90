program test_mixture_logprob
  use sklearn_common,only:dp,require
  use sklearn_mixture_logprob,only:mixture_logsumexp,mixture_entropy
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::value,positive,negative,nan,q(3,2),expected
  logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
  positive=ieee_value(0._dp,ieee_positive_inf);negative=-positive;nan=ieee_value(0._dp,ieee_quiet_nan)
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  value=mixture_logsumexp([0._dp,-40._dp])
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'mixture normalizer restores IEEE state')
  call require(value>0.and.abs(value/exp(-40._dp)-1)<1.e-14_dp,'small nonmaximum mass survives normalization')
  value=mixture_logsumexp([2._dp,2._dp,2._dp,-100._dp])
  call require(abs(value-(2+log(3._dp)))<1.e-14_dp,'tied maximum multiplicity')
  value=mixture_logsumexp([real(dp)::])
  call require(value==negative,'empty log sum is negative infinity')
  value=mixture_logsumexp([negative,negative])
  call require(value==negative,'all negative-infinite log probabilities')
  value=mixture_logsumexp([positive,1._dp,positive])
  call require(value==positive,'positive-infinite log probabilities')
  value=mixture_logsumexp([positive,nan])
  call require(ieee_is_nan(value),'NaN propagates ahead of infinity')
  value=mixture_logsumexp([1.e308_dp,-1.e308_dp])
  call require(value==1.e308_dp,'finite shift overflow stays quiet')
  q=reshape([.5_dp,.2_dp,.1_dp,.5_dp,.8_dp,.9_dp],[3,2])
  expected=-sum(q*log(q));value=mixture_entropy(log(q))
  call require(abs(value-expected)<1.e-14_dp,'row-major responsibility entropy')
  value=mixture_entropy(reshape([real(dp)::],[0,2]))
  call require(value==0.and.ieee_is_negative(value),'empty entropy retains Source negative zero')
  value=mixture_entropy(reshape([negative,0._dp],[1,2]))
  call require(value==0,'native zero-mass entropy limit')
  print *,'Mixture likelihood normalization native passed'
end program
