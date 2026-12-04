program test_missing_indicator_csr
 use sklearn_common,only:dp,require
 use sklearn_missing_indicator,only:missing_indicator
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(missing_indicator)::model,copy
 type(csr_matrix)::x,z,other
 type(feature_string),allocatable::names(:)
 logical,allocatable::dense(:,:)
 real(dp)::nan,a(2,4)
 integer,allocatable::ptr(:),cols(:)
 real(dp),allocatable::data(:)
 integer::i
 character(32)::mode
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 nan=ieee_value(0._dp,ieee_quiet_nan);call get_command_argument(1,mode)
 x=csr_from_arrays(2,4,[1,5,9],[4,2,2,1,2,4,3,4],[nan,1._dp,nan,0._dp,2._dp,nan,0._dp,nan])
 select case(trim(mode))
 case('unfitted');z=model%transform(x);error stop 'unfitted indicator accepted'
 case('zero_marker');model%missing_values=0;x%data=1;call model%fit(x);error stop 'sparse zero marker accepted'
 case('dense_capacity')
  allocate(ptr(50001));ptr=1
  x=csr_from_arrays(50000,50000,ptr,[integer::],[real(dp)::])
  model%features='all';call model%fit(x);dense=model%transform_dense(x)
  error stop 'oversized dense output accepted'
 end select
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 z=model%fit_transform(x)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'CSR indicator preserves IEEE state')
 call require(all(model%features_==[2,4]),'stored missing entries select sorted feature columns')
 names=model%get_feature_names_out()
 call require(names(1)%text=='missingindicator_x1'.and.names(2)%text=='missingindicator_x3','default feature names')
 call require(all(z%indptr==[1,3,4]).and.all(z%indices==[1,2,2]).and.all(z%data==1), &
  'raw CSR Boolean duplicates become canonical numeric indicators')
 dense=model%transform_dense(x)
 call require(all(shape(dense)==[2,2]).and.all(dense(1,:)).and..not.dense(2,1).and.dense(2,2), &
  'explicit dense output from CSR input')
 a=0;a(1,2)=nan;a(2,4)=nan
 other=model%transform_csr(a)
 call require(all(other%indptr==[1,2,3]).and.all(other%indices==[1,2]),'mixed input storage after CSR fit')
 copy=model;model%features='all';z=model%transform(x)
 call require(z%n_cols==4.and.all(model%features_==[2,4]),'mutated features mode uses Source transform behavior')
 a(1,3)=nan
 if(mode=='new_missing')then
  other=copy%transform_csr(a);error stop 'new missing feature accepted'
 end if
 if(mode=='feature_mismatch')then
  dense=copy%transform(a(:,:3));error stop 'feature mismatch accepted'
 end if
 copy%error_on_new=.false.;other=copy%transform_csr(a)
 call require(other%n_cols==2.and.size(other%data)==2,'new missing features omitted when allowed')
 z%data=0;call require(all(ieee_is_nan(x%data([1,3,6,8]))),'output ownership preserves raw missing entries')
 model=missing_indicator();model%missing_values=-9
 x=csr_from_arrays(2,3,[1,4,6],[1,1,2,1,3],[-9._dp,9._dp,0._dp,1._dp,-9._dp])
 z=model%fit_transform(x)
 call require(all(model%features_==[1,3]).and.all(z%data==1).and.size(z%data)==2, &
  'numeric markers are compared per raw stored entry before duplicate sums')
 if(mode=='--memory')then
  allocate(ptr(1000001),cols(1000000),data(1000000));cols=1000000000;data=nan
  do i=1,1000001
   ptr(i)=i
  end do
  x=csr_from_arrays(1000000,1000000000,ptr,cols,data)
  model=missing_indicator();z=model%fit_transform(x)
  call require(size(model%features_)==1.and.model%features_(1)==1000000000,'billion-feature sparse fitting')
  call require(z%n_rows==1000000.and.z%n_cols==1.and.size(z%data)==1000000.and.all(z%data==1), &
   'million-row sparse output retains missing indicators')
  names=model%get_feature_names_out()
  call require(names(1)%text=='missingindicator_x999999999','compact default names for billion-feature input')
  print *,'Million-row billion-feature indicator, dense and feature-width workspaces avoided: PASS'
 end if
 print *,'MissingIndicator raw CSR, typed outputs, numeric markers, ownership and IEEE state: PASS'
end program
