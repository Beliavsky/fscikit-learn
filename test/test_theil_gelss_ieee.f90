program test_theil_gelss_ieee
 use sklearn_common,only:dp,require
 use sklearn_theil_least_squares,only:theil_lstsq
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp)::x(2,2),y(2)
 real(dp),allocatable::weights(:,:)
 integer::indices(1,2)
 type(ieee_status_type)::saved
 logical::modes(size(ieee_all)),flags(size(ieee_all)),after_modes(size(ieee_all)),after_flags(size(ieee_all))
 x=0;x(1,1)=1;x(2,2)=1;y=[2._dp,4._dp];indices(1,:)=[1,2]
 call ieee_get_status(saved)
 call ieee_set_halting_mode(ieee_all,.false.);call ieee_set_flag(ieee_all,.false.)
 call ieee_set_flag(ieee_underflow,.true.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_halting_mode(ieee_divide_by_zero,.true.)
 call ieee_set_halting_mode(ieee_overflow,.true.)
 call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
 call theil_lstsq(x,y,indices,.false.,weights)
 call ieee_get_halting_mode(ieee_all,after_modes);call ieee_get_flag(ieee_all,after_flags)
 call ieee_set_status(saved)
 call require(all(modes.eqv.after_modes).and.all(flags.eqv.after_flags),'TheilSen GELSS preserves complete caller IEEE status')
 call require(maxval(abs(weights(1,:)-y))<1.e-14_dp,'GELSS identity subset solution')
 print *,'TheilSen GELSS subset solve and caller IEEE state PASS'
end program
