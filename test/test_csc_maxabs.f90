program test_csc_maxabs
 use sklearn_common,only:dp,require
 use sklearn_maxabs_scaling,only:maxabs_scaler,maxabs_scale
 use sklearn_csc,only:csc_matrix,csc_from_arrays
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
 use,intrinsic::ieee_exceptions
 implicit none
 type(maxabs_scaler)::model
 type(csc_matrix)::x,z,back,big
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 x=csc_from_arrays(3,2,[1,4,5],[2,1,2,3,1],[1._dp,-2._dp,3._dp,-5._dp,99._dp])
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=model%fit_transform(x);call model%partial_fit(x)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC maxabs preserves caller IEEE state')
 call ieee_set_status(status)
 call require(all(model%max_abs_==[4._dp,5._dp]).and.model%n_samples_seen_==6,'CSC maxabs fitted state')
 call require(all(x%indptr==[1,3,4]).and.all(x%indices==[1,2,3]).and.size(x%data)==3,'CSC fit canonicalizes and prunes input')
 call require(all(z%data==[-.5_dp,1._dp,-1._dp]),'CSC transform retains CSC output order')
 back=model%inverse_transform(z);call require(all(back%data==x%data),'CSC maxabs round trip')
 x=csc_from_arrays(3,2,[1,4,5],[2,1,2,3],[1._dp,-2._dp,3._dp,-5._dp])
 z=maxabs_scale(x,1)
 call require(size(x%data)==4.and.all(x%indices==[2,1,2,3]),'CSC row scaling leaves raw input unchanged')
 call require(all(z%data==[.25_dp,-1._dp,.75_dp,-1._dp]),'CSC row free scaling retains uncoalesced entries')
 x=csc_from_arrays(3,2,[1,2,3],[1,3,2],[-2._dp,-5._dp,99._dp]);call model%fit(x)
 call require(all(model%max_abs_==[2._dp,99._dp]).and.size(x%data)==3,'CSC canonical reduction includes trailing data in last nonempty column')
 x=csc_from_arrays(3,2,[1,2,3],[1,3,2],[-2._dp,-5._dp,ieee_value(0._dp,ieee_positive_inf)])
 z=model%transform(x)
 call require(size(z%data)==2.and.all(z%data==[-1._dp,-0.05050505050505051_dp]),'CSC queries copy-prune inactive infinity')
 x=csc_from_arrays(2,1,[1,3],[1,2],[ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_quiet_nan)])
 call model%fit(x);call require(ieee_is_nan(model%max_abs_(1)),'CSC all-missing maximum remains NaN')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=2;big%indptr(1)=1;big%indices=100000;big%data=-2
 z=model%fit_transform(big)
 call require(size(z%data)==1.and.z%data(1)==-1.and.model%max_abs_(1)==2,'large CSC maxabs fit-transform stays sparse')
 print *,'CSC MaxAbsScaler canonicalization, streaming, formats, IEEE and large sparse lifecycle: PASS'
end program
