program test_csc_robust
 use sklearn_common,only:dp,require
 use sklearn_robust_scaling,only:robust_scaler,robust_scale
 use sklearn_csc,only:csc_matrix,csc_from_arrays
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
 use,intrinsic::ieee_exceptions
 implicit none
 type(robust_scaler)::model
 type(csc_matrix)::x,z,back,big
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 x=csc_from_arrays(4,2,[1,3,5],[4,1,2,3,1],[8._dp,4._dp,-2._dp,6._dp,99._dp])
 model%with_centering=.false.
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=model%fit_transform(x);back=model%inverse_transform(z)
 z=robust_scale(x,with_centering=.false.,axis=1)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC robust preserves caller IEEE state')
 call ieee_set_status(status)
 call require(all(model%scale_==[5._dp,2._dp]),'CSC robust quantiles include implicit zeros')
 call require(size(x%data)==5.and.all(back%data==x%data(:4)),'CSC robust fitting preserves raw input and queries prune capacity')
 call require(all(z%data==[2._dp,2._dp,-2._dp,2._dp]),'CSC robust row scaling')
 x=csc_from_arrays(4,1,[1,3],[1,1],[2._dp,6._dp]);call model%fit(x)
 call require(model%scale_(1)==3._dp,'CSC robust percentiles retain duplicate entries')
 x=csc_from_arrays(2,1,[1,3],[1,2],[ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_quiet_nan)])
 call model%fit(x);call require(ieee_is_nan(model%scale_(1)),'CSC robust all-missing scale remains NaN')
 model%with_scaling=.false.;call model%fit(x)
 call require(.not.allocated(model%scale_).and..not.allocated(model%center_),'CSC robust refit clears disabled statistics')
 x=csc_from_arrays(2,1,[1,2],[1,2],[2._dp,ieee_value(0._dp,ieee_positive_inf)])
 z=model%transform(x);call require(size(z%data)==1.and.z%data(1)==2,'CSC robust query prunes inactive infinity')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=2;big%indptr(1)=1;big%indices=100000;big%data=8
 model%with_scaling=.true.;z=model%fit_transform(big)
 call require(size(z%data)==1.and.z%data(1)==8.and.all(model%scale_==1),'large CSC robust lifecycle stays sparse')
 print *,'CSC RobustScaler quantiles, formats, IEEE and large sparse lifecycle: PASS'
end program
