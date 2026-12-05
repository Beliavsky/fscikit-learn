program test_csc_norms
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix,csc_from_arrays
  use sklearn_numeric_extmath,only:row_norms
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan,ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  type(csc_matrix)::x,original
  real(dp),allocatable::values(:)
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  integer::i
  x=csc_from_arrays(3,2,[1,3,4],[1,1,2,3],[3._dp,-4._dp,12._dp,99._dp]);original=x
  values=row_norms(x)
  call require(all(values==[5._dp,12._dp,0._dp]),'CSC duplicate entries are squared independently')
  values=row_norms(x,.true.)
  call require(all(values==[25._dp,144._dp,0._dp]),'CSC squared row norms')
  call require(all(x%indptr==original%indptr).and.all(x%indices==original%indices).and. &
    all(transfer(x%data,[0_int64])==transfer(original%data,[0_int64])),'CSC norms preserve raw input and ignore inactive data')
  x=csc_from_arrays(3,1,[1,4],[1,2,3], &
    [ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_positive_inf),huge(1._dp)])
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.)
  call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  values=row_norms(x)
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC norms preserve IEEE modes and flags through overflow')
  call require(ieee_is_nan(values(1)).and.all(.not.ieee_is_finite(values(2:))),'CSC NaN, infinity and overflow outputs')
  call ieee_set_status(status)
  x=csc_from_arrays(3,0,[1],[integer::],[real(dp)::]);values=row_norms(x)
  call require(all(values==0),'CSC zero-column norms')
  x%n_rows=100000;x%n_cols=200000
  deallocate(x%indptr,x%indices,x%data)
  allocate(x%indptr(200001),x%indices(100000),x%data(100000))
  x%indptr=100001;x%indptr(1)=1;x%indices=[(i,i=1,100000)];x%data=3
  values=row_norms(x)
  call require(all(values==3),'large rectangular CSC row norms stay sparse')
  values=row_norms(x,.true.)
  call require(all(values==9),'large rectangular CSC squared norms stay sparse')
  print *,'CSC row norms raw duplicates, capacity, IEEE and large sparse shape: PASS'
end program
