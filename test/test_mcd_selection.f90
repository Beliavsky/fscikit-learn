program test_mcd_selection
 use sklearn_robust_covariance,only:fast_mcd
 use sklearn_common,only:dp,require
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp)::x(17,1)
 real(dp),allocatable::location(:),covariance(:,:),dist(:)
 logical,allocatable::support(:)
 logical::expected(17),flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 integer::i
 x(:,1)=[(real(i-1,dp),i=1,17)]
 call ieee_set_flag(ieee_all,.false.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 call fast_mcd(x,location,covariance,support,dist,random_state=7)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'raw FastMCD preserves IEEE state')
 expected=.false.;expected(5:14)=.true.
 call require(all(support.eqv.expected),'FastMCD NumPy boundary tie ordering')
 call require(location(1)==8.and.covariance(1,1)==8.25_dp,'shortest-half mean and original-order variance')
 x=3.25_dp
 call fast_mcd(x,location,covariance,support,dist,random_state=7)
 expected=.false.;expected(:10)=.true.
 call require(all(support.eqv.expected),'constant raw support ordering')
 call require(location(1)==3.25_dp.and.covariance(1,1)==0.and.all(dist==0),'constant raw moments/distances')
 print *,'FastMCD support ordering, original-row moments and raw IEEE state: PASS'
end program
