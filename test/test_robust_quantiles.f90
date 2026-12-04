program test_robust_quantiles
 use sklearn_common,only:dp,require
 use sklearn_robust_quantiles,only:robust_chi2_isf
 use sklearn_robust_covariance,only:min_cov_det
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 ! SciPy 1.15.3 reference values; these include former one-to-four-ULP errors.
 integer,parameter::degrees(6)=[3,5,18,28,64,90]
 real(dp),parameter::medians(6)=[2.365973884375337_dp,4.351460191095528_dp, &
  17.337902368740735_dp,27.336229198689786_dp,63.334582023531965_dp,89.33421838441441_dp]
 real(dp),parameter::cutoffs(6)=[9.348403604496147_dp,12.83250199403003_dp, &
  31.52637844038662_dp,44.46079183631777_dp,88.00405100649752_dp,118.13589256061552_dp]
 type(min_cov_det)::model
 real(dp),allocatable::data(:,:)
 real(dp)::value
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 integer::i
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 do i=1,size(degrees)
  value=robust_chi2_isf(degrees(i),.5_dp)
  call require(value==medians(i),'robust chi-square median bitwise reference')
  value=robust_chi2_isf(degrees(i),.025_dp)
  call require(value==cutoffs(i),'robust chi-square cutoff bitwise reference')
  allocate(data(4,degrees(i)));data=0
  model%dist_=[ieee_next_after(value,0._dp),value,ieee_next_after(value,huge(value)),0._dp]
  call model%reweight_covariance(data)
  call require(all(model%support_.eqv.[.true.,.false.,.false.,.true.]),'strict robust cutoff neighbors')
  deallocate(data)
 end do
 value=robust_chi2_isf(0,.5_dp);call require(ieee_is_nan(value),'zero-degree quantile is NaN')
 value=robust_chi2_isf(-1,.025_dp);call require(ieee_is_nan(value),'negative-degree quantile is NaN')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'quantile IEEE state preservation')
 print *,'Robust chi-square quantiles, exact cutoff neighbors and IEEE state: PASS'
end program
