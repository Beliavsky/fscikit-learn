program test_covariance_queries
 use sklearn_common,only:dp,require
 use sklearn_covariance,only:empirical_covariance
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 use,intrinsic::ieee_exceptions
 implicit none
 type(empirical_covariance)::m
 real(dp),allocatable::v(:)
 real(dp)::q(1,2)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after_flags(size(ieee_all)),after_modes(size(ieee_all))
 m%location_=[.1_dp,-.2_dp];m%covariance_=reshape([1._dp,0._dp,0._dp,1._dp],[2,2])
 m%precision_=reshape([1.2_dp,.3_dp,.3_dp,.7_dp],[2,2]);q(1,:)=[.7_dp,.9_dp]
 v=m%mahalanobis(q)
 call require(v(1)==1.675_dp,'covariance queries square scipy distance (independent Source fixture)')
 m%precision_=-m%covariance_
 call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 v=m%mahalanobis(q)
 call ieee_get_flag(ieee_all,after_flags);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(ieee_is_nan(v)),'negative quadratic form returns NaN rather than clamped zero')
 call require(all(flags.eqv.after_flags).and.all(modes.eqv.after_modes),'covariance query preserves IEEE state')
 print *,'Covariance query fidelity: PASS'
end program
