program test_csc_indicator
 use sklearn_common,only:dp,require
 use sklearn_missing_indicator,only:missing_indicator
 use sklearn_csc,only:csc_matrix,csc_from_arrays
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(missing_indicator)::model
 type(csc_matrix)::x,z,big
 type(csr_matrix)::rows
 type(feature_string)::input_names(2)
 type(feature_string),allocatable::names(:)
 logical,allocatable::dense(:,:)
 type(ieee_status_type)::status
 real(dp)::nan
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 nan=ieee_value(0._dp,ieee_quiet_nan)
 x=csc_from_arrays(3,2,[1,4,4],[2,2,1,1],[nan,nan,7._dp,nan])
 input_names(1)%text='left';input_names(2)%text='right'
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=model%fit_transform(x);dense=model%fit_transform_dense(x);rows=model%fit_transform_csr(x)
 names=model%get_feature_names_out(input_names)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC MissingIndicator preserves caller IEEE state')
 call ieee_set_status(status)
 call require(z%n_cols==1.and.all(z%indptr==[1,3]).and.all(z%indices==[2,2]).and.all(z%data==1), &
  'CSC mask retains raw missing duplicate entries')
 call require(count(dense)==1.and.dense(2,1),'logical output combines duplicate masks by OR')
 call require(size(rows%data)==1.and.rows%data(1)==1,'canonical numeric CSR adapter uses Boolean OR')
 call require(all(model%features_==[1]).and.names(1)%text=='missingindicator_left','inactive missing tail does not create fitted features')
 call require(size(x%data)==4.and.all(ieee_is_nan(x%data([1,2,4]))),'CSC indicator preserves input and inactive storage')
 model%features='all';z=model%transform(x)
 call require(z%n_cols==2.and.all(z%indptr==[1,3,3]),'all-feature mode adds empty mask columns')
 x=csc_from_arrays(2,2,[1,2,3],[1,2],[2._dp,3._dp]);model%features='missing-only';call model%fit(x)
 z=model%transform(x);call require(z%n_cols==0.and.size(z%indptr)==1,'refit without missing values clears selected features')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=2;big%indptr(1)=1;big%indices=100000;big%data=nan
 z=model%fit_transform(big);dense=model%transform_dense(big);rows=model%transform_csr(big)
 call require(z%n_cols==1.and.size(z%data)==1.and.count(dense)==1,'large CSC selected indicator stays compact')
 model%features='all';z=model%fit_transform(big)
 call require(z%n_cols==100000.and.size(z%data)==1,'large all-feature CSC indicator stays sparse')
 print *,'CSC MissingIndicator raw masks, logical adapters, IEEE and large sparse lifecycle: PASS'
end program
