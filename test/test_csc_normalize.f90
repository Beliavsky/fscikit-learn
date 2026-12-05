program test_csc_normalize
 use sklearn_common,only:dp,require
 use sklearn_stateless_preprocessing,only:normalizer,binarizer,normalize,normalize_columns
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
 use,intrinsic::ieee_exceptions
 implicit none
 type(normalizer)::model
 type(binarizer)::binary
 type(csc_matrix)::x,z,big
 type(csr_matrix)::rows,converted
 type(feature_string)::names(2)
 type(feature_string),allocatable::learned(:)
 type(ieee_status_type)::status
 real(dp),allocatable::scales(:),dense(:,:)
 real(dp)::thresholds(3)
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::i
 x=csc_from_arrays(3,2,[1,3,4],[2,1,1,1],[4._dp,3._dp,4._dp,99._dp])
 names(1)%text='a';names(2)%text='b'
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 rows=model%fit_transform(x,names);learned=model%get_feature_names_out()
 call require(all(rows%indptr==[1,3,4,4]).and.all(rows%data==[.6_dp,.8_dp,1._dp]),'CSC Normalizer returns CSR row ordering')
 z=normalize_columns(x,'max',scales)
 call require(all(z%indices==[1,2,1]).and.all(z%data==[.75_dp,1._dp,1._dp]),'CSC max columns canonicalize row order')
 call require(all(scales==[4._dp,4._dp]),'CSC max norms returned')
 converted=normalize(x,'max',0);call require(all(converted%data==[.75_dp,1._dp,1._dp]),'CSR generic column adapter')
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC normalization preserves IEEE state')
 call ieee_set_status(status)
 call require(size(x%data)==4.and.learned(2)%text=='b','CSC Normalizer preserves input and metadata')
 x=csc_from_arrays(2,1,[1,3],[1,1],[1e308_dp,1e308_dp]);z=normalize_columns(x,'max',scales)
 call require(size(z%data)==1.and.ieee_is_nan(z%data(1)),'CSC max normalization retains duplicate-overflow NaN')
 x=csc_from_arrays(2,2,[1,2,3],[2,1,2],[4._dp,2._dp,ieee_value(0._dp,ieee_positive_inf)])
 rows=model%fit_transform(x);z=normalize_columns(x)
 call require(size(rows%data)==2.and.size(z%data)==2,'CSC normalization prunes inactive infinity')
 converted=csr_from_csc(x);dense=converted%to_dense()
 thresholds=[ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_positive_inf),-ieee_value(0._dp,ieee_positive_inf)]
 do i=1,3
  binary%threshold=thresholds(i);call binary%fit(dense);call binary%fit(converted);call binary%fit(x)
  call require(binary%n_features_in_==2,'all Binarizer fit formats accept nonfinite thresholds')
 end do
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=2;big%indptr(1)=1;big%indices=100000;big%data=8
 rows=model%fit_transform(big);z=normalize_columns(big)
 call require(size(rows%data)==1.and.rows%data(1)==1.and.z%data(1)==1,'large CSC normalization stays sparse')
 print *,'CSC normalization formats, IEEE, Binarizer fit parity and large sparse lifecycle: PASS'
end program
