program test_csc_polynomial
 use sklearn_common,only:dp,require
 use sklearn_polynomial,only:polynomial_features
 use sklearn_csc,only:csc_matrix,csc_from_arrays
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type(polynomial_features)::model
 type(csc_matrix)::x,z,big
 type(feature_string)::input_names(2)
 type(feature_string),allocatable::names(:)
 integer(int64),allocatable::powers(:,:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 x=csc_from_arrays(2,2,[1,4,5],[1,1,2,1,2],[2._dp,3._dp,4._dp,5._dp,99._dp])
 input_names(1)%text='left';input_names(2)%text='right';model%include_bias=.false.
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=model%fit_transform(x,input_names)
 call require(all(z%indptr==[1,4,5,9,11,12]),'CSC quadratic retains raw slot combinations')
 call require(all(z%data==[2._dp,3._dp,4._dp,5._dp,4._dp,6._dp,9._dp,16._dp,10._dp,15._dp,25._dp]), &
  'CSC quadratic duplicate products match raw CSR expansion')
 model%degree=4;z=model%fit_transform(x,input_names)
 call require(z%n_cols==14.and.all(z%indices(z%indptr(3):z%indptr(4)-1)==[2,1]),'CSC general products retain source traversal order')
 call require(all(z%data(z%indptr(3):z%indptr(4)-1)==[16._dp,25._dp]),'CSC higher degree duplicate sums precede products')
 names=model%get_feature_names_out();powers=model%get_powers()
 call require(names(3)%text=='left^2'.and.all(powers(3,:)==[2_int64,0_int64]),'CSC polynomial names and powers')
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC polynomial preserves complete IEEE state')
 call ieee_set_status(status)
 call require(size(x%data)==5.and.x%data(5)==99,'CSC polynomial preserves input capacity')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 model=polynomial_features();model%degree=1;model%include_bias=.false.;z=model%fit_transform(big)
 call require(z%n_cols==100000.and.size(z%data)==1.and.z%data(1)==8,'large CSC polynomial stays sparse')
 model%degree=2;call model%fit(big)
 call require(model%n_output_features_==5000150000_int64,'CSC polynomial fits wide int64 feature counts')
 print *,'CSC PolynomialFeatures raw products, IEEE and large sparse lifecycle: PASS'
end program
