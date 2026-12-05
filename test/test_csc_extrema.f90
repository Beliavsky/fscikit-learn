program test_csc_extrema
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix,csc_from_arrays
  use sklearn_sparse_operations,only:min_max_axis
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  type(csc_matrix)::x,original
  real(dp),allocatable::lo(:),hi(:)
  integer::i
  logical::raised,halting
  type(ieee_status_type)::status
  x=csc_from_arrays(3,2,[1,4,5],[2,1,2,3,1],[4._dp,-2._dp,-1._dp,5._dp,99._dp]);original=x
  call min_max_axis(x,1,lo,hi)
  call require(all(lo==[-2._dp,0._dp,0._dp]).and.all(hi==[0._dp,3._dp,5._dp]),'CSC row extrema')
  call require(all(x%indices==original%indices).and.all(x%data==original%data),'row extrema preserve raw CSC storage')
  call min_max_axis(x,-2,lo,hi)
  call require(all(lo==[-2._dp,0._dp]).and.all(hi==[3._dp,5._dp]),'CSC column extrema')
  call require(all(x%indptr==[1,3,4]).and.all(x%indices==[1,2,3]).and.size(x%data)==3,'column extrema canonicalize and prune')
  x=csc_from_arrays(3,1,[1,3],[1,3,2],[-2._dp,5._dp,99._dp])
  call min_max_axis(x,0,lo,hi)
  call require(size(x%data)==3.and.x%data(3)==99,'canonical CSC retains unused capacity')
  call require(lo(1)==-2.and.hi(1)==99,'Source canonical reduction includes trailing data')
  x=csc_from_arrays(3,3,[1,3,3,3],[1,3,2],[-2._dp,5._dp,99._dp])
  call min_max_axis(x,0,lo,hi)
  call require(all(lo==[-2._dp,0._dp,0._dp]).and.all(hi==[99._dp,0._dp,0._dp]), &
    'Source trailing data affects last nonempty column before empty columns')
  x=csc_from_arrays(2,1,[1,3],[1,2],[ieee_value(0._dp,ieee_quiet_nan),4._dp])
  call min_max_axis(x,0,lo,hi)
  call require(ieee_is_nan(lo(1)).and.ieee_is_nan(hi(1)),'CSC extrema propagate NaN by default')
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_halting_mode(ieee_invalid,.true.)
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call min_max_axis(x,0,lo,hi,ignore_nan=.true.)
  call ieee_get_flag(ieee_underflow,raised);call ieee_get_halting_mode(ieee_invalid,halting)
  call require(raised.and.halting.and.lo(1)==4.and.hi(1)==4,'CSC NaN ignore and caller IEEE state')
  call ieee_set_status(status)
  x%n_rows=100000;x%n_cols=200000
  deallocate(x%indptr,x%indices,x%data)
  allocate(x%indptr(200001),x%indices(100000),x%data(100000))
  x%indptr=100001;x%indptr(1)=1;x%indices=[(i,i=1,100000)];x%data=2
  call min_max_axis(x,0,lo,hi)
  call require(lo(1)==2.and.hi(1)==2.and.all(lo(2:)==0).and.all(hi(2:)==0),'large sparse CSC column extrema')
  call min_max_axis(x,-1,lo,hi)
  call require(all(lo==0).and.all(hi==2),'large sparse CSC row extrema')
  print *,'CSC extrema values, canonicalization, NaNs, IEEE state and large sparse shape: PASS'
end program
