program test_csc_density
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix,csc_from_arrays
  use sklearn_numeric_extmath,only:density
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions
  implicit none
  type(csc_matrix)::x,original
  real(dp)::value
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  x=csc_from_arrays(2,2,[1,4,4],[1,1,2,1], &
    [0._dp,1._dp,ieee_value(0._dp,ieee_quiet_nan),99._dp]);original=x
  value=density(x)
  call require(value==.75_dp,'CSC density counts stored zeros, duplicates and NaNs, ignoring capacity')
  call require(all(x%indptr==original%indptr).and.all(x%indices==original%indices).and. &
    all(transfer(x%data,[0_int64])==transfer(original%data,[0_int64])),'CSC density does not change input storage')
  x=csc_from_arrays(1,1,[1,4],[1,1,1],[0._dp,1._dp,-1._dp])
  call require(density(x)==3,'CSC raw duplicates can produce density greater than one')
  x=csc_from_arrays(1,3,[1,2,2,2],[1],[0._dp])
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.)
  call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  value=density(x)
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(value==1._dp/3.and.all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC density preserves IEEE modes and flags')
  call ieee_set_status(status)
  x%n_rows=2147483647;x%n_cols=4194305
  deallocate(x%indptr,x%indices,x%data)
  allocate(x%indptr(x%n_cols+1),x%indices(3),x%data(3))
  x%indptr=2;x%indptr(1)=1;x%indices=1;x%data=0
  value=density(x)
  call require(value==1._dp/real(int(x%n_rows,int64)*x%n_cols,dp),'CSC density uses wide shape product')
  call require(value>0.and.x%nnz()==1.and.size(x%data)==3,'large CSC density remains sparse and ignores capacity')
  print *,'CSC density stored counts, raw capacity, IEEE and huge sparse shape: PASS'
end program
