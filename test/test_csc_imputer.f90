program test_csc_imputer
 use sklearn_common,only:dp,require
 use sklearn_simple_impute,only:simple_imputer
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan,ieee_is_negative
 use,intrinsic::ieee_exceptions
 implicit none
 type(simple_imputer)::model
 type(csc_matrix)::x,z,big
 type(csr_matrix)::rows
 type(feature_string)::names(3)
 type(feature_string),allocatable::learned(:)
 type(ieee_status_type)::status
 real(dp),allocatable::back(:,:)
 real(dp)::nan
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 nan=ieee_value(0._dp,ieee_quiet_nan)
 x=csc_from_arrays(4,3,[1,3,7,11],[1,3,1,2,3,4,1,2,3,4,1], &
  [nan,4._dp,2._dp,nan,6._dp,nan,nan,nan,nan,nan,ieee_value(0._dp,ieee_positive_inf)])
 names(1)%text='a';names(2)%text='b';names(3)%text='c';model%add_indicator=.true.
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=model%fit_transform(x,names);learned=model%get_feature_names_out()
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC imputer preserves IEEE state')
 call ieee_set_status(status)
 call require(model%statistics_(1)==4._dp/3.and.model%statistics_(2)==4.and.ieee_is_nan(model%statistics_(3)), &
  'CSC imputer statistics include implicit zeros and empty columns')
 call require(all(z%indptr==[1,3,7,8,10,14]).and.z%n_cols==5,'CSC imputer drops empty column and appends indicators')
 call require(size(x%data)==11.and.ieee_is_nan(x%data(1)),'CSC imputer preserves raw input and inactive infinity')
 call require(size(learned)==5.and.learned(3)%text=='missingindicator_a','CSC imputer feature names')
 back=model%inverse_transform(z%to_dense())
 call require(ieee_is_nan(back(1,1)).and.back(3,1)==4.and.all(ieee_is_nan(back(:,3))),'CSC state supports existing dense inverse')
 x=csc_from_arrays(3,1,[1,4],[3,1,2],[9._dp,3._dp,0._dp])
 model=simple_imputer();model%strategy='callable';model%statistic=>first_value;call model%fit(x)
 call require(model%statistics_(1)==9,'CSC callable observes raw column order with zeros removed')
 x=csc_from_arrays(3,2,[1,2,2],[1],[2._dp]);rows=csr_from_csc(x)
 model=simple_imputer();call model%fit(rows)
 call require(model%statistics_(2)==0.and..not.ieee_is_negative(model%statistics_(2)),'CSR empty-column sum identity is positive zero')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=2;big%indptr(1)=1;big%indices=100000;big%data=8
 z=model%fit_transform(big)
 call require(size(z%data)==1.and.z%data(1)==8.and.all(model%statistics_(2:)==0),'large CSC imputer stays sparse')
 call require(.not.any(ieee_is_negative(model%statistics_(2:))),'positive empty mean')
 print *,'CSC SimpleImputer statistics, indicators, IEEE and large sparse lifecycle: PASS'
contains
 function first_value(a)result(value)
  real(dp),intent(in)::a(:)
  real(dp)::value
  value=-777;if(size(a)>0)value=a(1)
 end function
end program
