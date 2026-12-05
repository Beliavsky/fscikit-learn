program test_csc_binary
 use sklearn_common,only:dp,require
 use sklearn_stateless_preprocessing,only:binarizer,binarize,binarize_inplace,add_dummy_feature
 use sklearn_csc,only:csc_matrix,csc_from_arrays
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_quiet_nan
 use,intrinsic::ieee_exceptions
 implicit none
 type(binarizer)::model
 type(csc_matrix)::x,z,big
 type(feature_string)::names(2)
 type(feature_string),allocatable::learned(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 x=csc_from_arrays(3,2,[1,4,5],[2,1,2,3,1],[1._dp,-2._dp,3._dp,-5._dp,99._dp])
 names(1)%text='a';names(2)%text='b'
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=model%fit_transform(x,names);learned=model%get_feature_names_out()
 call require(all(z%indptr==[1,3,3]).and.all(z%indices==[2,2]).and.all(z%data==1),'CSC binarize retains positive duplicates')
 call require(size(x%data)==5.and.learned(2)%text=='b','CSC Binarizer preserves input and names')
 z=add_dummy_feature(x,0._dp)
 call require(all(z%indptr==[1,4,7,8]).and.size(z%data)==7,'CSC dummy prunes inactive capacity')
 call require(all(z%data(:3)==0).and.all(z%indices(4:)==[2,1,2,3]),'CSC dummy keeps explicit zeros and raw order')
 call binarize_inplace(x,2._dp)
 call require(all(x%indptr==[1,2,2]).and.x%indices(1)==2.and.x%data(1)==1,'CSC in-place compaction')
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC binary operations preserve IEEE state')
 call ieee_set_status(status)
 x=csc_from_arrays(2,2,[1,2,3],[2,1,2],[4._dp,2._dp,ieee_value(0._dp,ieee_positive_inf)])
 call model%fit(x);z=model%transform(x)
 call require(size(z%data)==2,'CSC fit converts and query copies before inactive infinity validation')
 model%threshold=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
 call require(model%n_features_in_==2,'CSC Binarizer fit accepts NaN threshold')
 model%threshold=ieee_value(0._dp,ieee_positive_inf);call model%fit(x)
 model%threshold=-model%threshold;call model%fit(x);model%threshold=0
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=2;big%indptr(1)=1;big%indices=100000;big%data=8
 z=model%fit_transform(big);call require(size(z%data)==1,'large CSC Binarizer stays sparse')
 z=add_dummy_feature(big,0._dp);call require(size(z%data)==100001,'large CSC dummy feature stays sparse')
 print *,'CSC binary preprocessing storage, names, IEEE and large sparse lifecycle: PASS'
end program
