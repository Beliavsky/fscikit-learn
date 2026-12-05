program test_csc_square
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix,csc_from_arrays
  use sklearn_safe_square,only:safe_sqr,safe_sqr_inplace
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_negative
  use,intrinsic::ieee_exceptions
  implicit none
  type(csc_matrix)::x,y
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  integer::i
  x=csc_from_arrays(2,2,[1,4,4],[1,1,2,1],[2._dp,-3._dp,-0._dp,7._dp]);y=safe_sqr(x)
  call require(size(y%data)==3.and.all(y%data==[4._dp,9._dp,0._dp]),'CSC copied square prunes capacity without coalescing')
  call require(all(x%data==[2._dp,-3._dp,0._dp,7._dp]).and.ieee_is_negative(x%data(3)), 'CSC copied square preserves input')
  call require(all(y%indptr==x%indptr).and.all(y%indices==x%indices(:3)),'CSC copied square preserves active structure')
  call safe_sqr_inplace(x)
  call require(all(x%data==[4._dp,9._dp,0._dp,49._dp]).and..not.ieee_is_negative(x%data(3)), 'CSC in-place square includes capacity')
  x=csc_from_arrays(2,1,[1,1],[integer::],[real(dp)::]);y=safe_sqr(x);call safe_sqr_inplace(x)
  call require(y%nnz()==0.and.x%nnz()==0,'CSC nonempty shape with no stored entries is accepted')
  x=csc_from_arrays(1,1,[1,2],[1,1],[tiny(1._dp),huge(1._dp)])
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.)
  call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  y=safe_sqr(x);call safe_sqr_inplace(x)
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC square restores caller IEEE state')
  call require(y%data(1)==0.and.size(y%data)==1.and..not.ieee_is_finite(x%data(2)), 'CSC copy prunes finite overflow tail; in-place squares it')
  call ieee_set_status(status)
  x%n_rows=100000;x%n_cols=200000
  deallocate(x%indptr,x%indices,x%data)
  allocate(x%indptr(200001),x%indices(100000),x%data(100000))
  x%indptr=100001;x%indptr(1)=1;x%indices=[(i,i=1,100000)];x%data=-3
  y=safe_sqr(x);call safe_sqr_inplace(x)
  call require(all(x%data==9).and.all(y%data==9),'large sparse CSC copy/in-place square')
  print *,'CSC square copy, capacity, raw duplicates, IEEE and large sparse shape: PASS'
end program
