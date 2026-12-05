program test_sparse_variance
 use sklearn_common,only:dp,require
 use sklearn_feature_selection,only:variance_threshold
 use sklearn_csc,only:csc_matrix,csc_from_arrays
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(variance_threshold)::model
 type(csc_matrix)::x,back,big
 type(csr_matrix)::z
 type(feature_string)::input_names(3)
 type(feature_string),allocatable::names(:)
 logical,allocatable::mask(:)
 type(ieee_status_type)::status
 real(dp)::nan
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 nan=ieee_value(0._dp,ieee_quiet_nan)
 x=csc_from_arrays(4,3,[1,5,9,13],[4,1,3,2,1,2,3,4,1,2,3,4,1], &
  [3._dp,0._dp,2._dp,1._dp,5._dp,5._dp,5._dp,5._dp,nan,nan,nan,nan,99._dp])
 input_names(1)%text='varying';input_names(2)%text='constant';input_names(3)%text='missing'
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=model%fit_transform(x,input_names);back=model%inverse_transform(z);names=model%get_feature_names_out()
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'sparse variance selector preserves IEEE state')
 call ieee_set_status(status)
 call require(model%variances_(1)==1.25_dp.and.model%variances_(2)==0.and.ieee_is_nan(model%variances_(3)), &
  'sparse variance and NaN handling')
 call require(size(x%data)==12.and.all(x%indices(:4)==[1,2,3,4]),'zero-threshold CSC fit canonicalizes/prunes input')
 call require(z%n_cols==1.and.all(z%data==[0._dp,1._dp,2._dp,3._dp]),'selected CSC input returns source CSR layout')
 call require(back%n_cols==3.and.all(back%indptr==[1,5,5,5]),'sparse inverse inserts zero columns as CSC')
 call require(names(1)%text=='varying'.and.all(model%get_support_indices()==[1]),'variance names and one-based support indices')
 model%threshold=2;mask=model%get_support();z=model%transform(x)
 call require(.not.any(mask).and.z%n_cols==0,'support follows changed threshold dynamically')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 model=variance_threshold();z=model%fit_transform(big);back=model%inverse_transform(z)
 call require(z%n_cols==1.and.size(z%data)==1.and.back%n_cols==100000.and.size(back%data)==1, &
  'large sparse variance lifecycle never densifies input')
 print *,'Sparse VarianceThreshold statistics, mutation, IEEE and large sparse lifecycle: PASS'
end program
