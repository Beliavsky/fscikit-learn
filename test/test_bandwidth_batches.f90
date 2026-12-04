program test_bandwidth_batches
 use sklearn,only:dp,estimate_bandwidth
 use sklearn_common,only:require
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp)::x(1001,2),original(1001,2),value,expected,again
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 integer::i
 do i=1,size(x,1)
  x(i,:)=[real(i-1,dp),0._dp]
 end do
 original=x
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 value=estimate_bandwidth(x,1._dp)
 expected=0
 do i=1,size(x,1)
  expected=expected+max(real(i-1,dp),real(size(x,1)-i,dp))
 end do
 expected=expected/size(x,1)
 call require(abs(value-expected)<1.e-10_dp,'full-neighborhood bandwidth crosses two batch boundaries')
 call require(estimate_bandwidth(x,0._dp)==0,'zero quantile includes the explicit query point itself')
 value=estimate_bandwidth(x,.7_dp,n_samples=17,random_state=42)
 again=estimate_bandwidth(x,.7_dp,n_samples=17,random_state=42)
 call require(value==again.and.value>0,'batched bandwidth keeps seeded subsampling')
 call require(estimate_bandwidth(x,n_samples=1)==0,'one-row sample has zero bandwidth')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'bandwidth preserves IEEE flags and modes')
 call require(all(x==original),'bandwidth leaves caller data unchanged')
 print *,'Batched bandwidth, full neighborhoods, self matches, sampling and IEEE state: PASS'
end program
