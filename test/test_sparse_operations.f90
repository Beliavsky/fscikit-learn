program test_sparse_operations
  use sklearn_sparse_operations,only:min_max_axis,inplace_column_scale,inplace_row_scale
  use sklearn_sparse_operations,only:inplace_csr_column_scale,inplace_csr_row_scale
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan,ieee_is_negative
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix)::x,before
  real(dp),allocatable::lo(:),hi(:)
  real(dp)::nan,inf
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  x=csr_from_arrays(2,3,[1,5,6],[3,1,3,2,2],[2._dp,-1._dp,3._dp,-0._dp,4._dp]);before=x
  call min_max_axis(x,0,lo,hi)
  call require(all(lo==[-1._dp,0._dp,0._dp]).and.all(hi==[0._dp,4._dp,5._dp]),'column extrema')
  call require(all(x%indices==before%indices).and.all(x%data==before%data),'axis zero preserves raw CSR')
  call min_max_axis(x,1,lo,hi)
  call require(all(lo==[-1._dp,0._dp]).and.all(hi==[5._dp,4._dp]),'row extrema')
  call require(all(x%indptr==[1,4,5]).and.all(x%indices==[1,2,3,2]),'row extrema canonicalize caller')
  call inplace_row_scale(x,[2,3])
  call require(all(x%data==[-2._dp,0._dp,10._dp,12._dp]),'integer row scales')
  call inplace_csr_column_scale(x,[1._real32,2._real32,3._real32])
  call require(all(x%data==[-2._dp,0._dp,30._dp,24._dp]),'real32 column scales')
  call inplace_column_scale(x,[.true.,.false.,.true.])
  call require(all(x%data==[-2._dp,0._dp,30._dp,0._dp]),'logical factors keep stored zeros')
  call inplace_csr_row_scale(x,[1_int64,-1_int64])
  call require(x%nnz()==4.and.ieee_is_negative(x%data(4)),'stored signed zero preserved')
  nan=ieee_value(0._dp,ieee_quiet_nan);inf=ieee_value(0._dp,ieee_positive_inf)
  x=csr_from_arrays(2,2,[1,3,4],[1,2,1],[nan,nan,nan])
  call min_max_axis(x,-1,lo,hi,ignore_nan=.true.)
  call require(ieee_is_nan(lo(1)).and.lo(2)==0.and.hi(2)==0,'all NaN versus implicit zeros')
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  x=csr_from_arrays(1,3,[1,4],[1,2,3],[0._dp,huge(1._dp),nan])
  call inplace_column_scale(x,[inf,huge(1._dp),0._dp]);call min_max_axis(x,1,lo,hi)
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'complete IEEE state restored')
  call require(ieee_is_nan(x%data(1)).and.ieee_is_nan(x%data(3)).and.ieee_is_nan(lo(1)),'nonfinite products and extrema')
  call ieee_set_status(status)
  print *,'sparse extrema mutation, implicit zeros, typed scaling, raw storage and IEEE: PASS'
end program
