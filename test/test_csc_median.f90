program test_csc_median
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix,csc_from_arrays,csc_from_dense
  use sklearn_sparse_medians,only:csc_median_axis_0
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(csc_matrix)::x
  real(dp)::a(5,3),nan
  real(dp),allocatable::median(:)
  integer(int64),allocatable::before(:)
  type(ieee_status_type)::saved
  type(ieee_flag_type)::flags(5)=[ieee_invalid,ieee_divide_by_zero,ieee_overflow,ieee_underflow,ieee_inexact]
  logical::modes(5),raised(5),after_modes(5),after_flags(5)
  nan=ieee_value(0._dp,ieee_quiet_nan)
  a(:,1)=[-5,0,2,0,9];a(:,2)=2;a(:,3)=[1,3,5,7,9]
  x=csc_from_dense(a);median=csc_median_axis_0(x)
  call require(all(median==[0._dp,2._dp,5._dp]),'implicit zeros and ordinary column medians')
  x=csc_from_arrays(3,1,[1,6],[1,1,1,2,3],[-5._dp,-4._dp,1._dp,2._dp,3._dp])
  median=csc_median_axis_0(x)
  call require(median(1)==-4,'Source raw duplicates contribute separately, including negative implicit-zero count')
  x=csc_from_arrays(5,1,[1,2],[1],[nan]);before=transfer(x%data,[0_int64],size(x%data))
  call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_invalid,.true.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_set_halting_mode(ieee_overflow,.true.)
  call ieee_get_halting_mode(flags,modes);call ieee_get_flag(flags,raised)
  median=csc_median_axis_0(x)
  call ieee_get_halting_mode(flags,after_modes);call ieee_get_flag(flags,after_flags)
  call require(all(modes.eqv.after_modes).and.all(raised.eqv.after_flags),'CSC median preserves caller IEEE modes and raised flags')
  call ieee_set_status(saved)
  call require(median(1)==0.and.all(transfer(x%data,[0_int64],size(x%data))==before),'implicit zeros mask NaN without mutating input')
  x=csc_from_arrays(2,1,[1,3],[1,2],[huge(1._dp),huge(1._dp)])
  median=csc_median_axis_0(x)
  call require(.not.ieee_is_finite(median(1)).and.median(1)>0,'direct Source central sum preserves overflow to infinity')
  x=csc_from_arrays(0,2,[1,1,1],[integer::],[real(dp)::]);median=csc_median_axis_0(x)
  call require(all(ieee_is_nan(median)),'zero-row medians are NaN')
  x=csc_from_arrays(2000000000,4,[1,2,3,4,5],[1,123,999,2000000000], &
    [-3._dp,ieee_value(0._dp,ieee_positive_inf),nan,7._dp])
  median=csc_median_axis_0(x)
  call require(all(median==0),'two-billion-row sparse median uses stored-column data only')
  print *,'CSC medians implicit zeros, duplicate semantics, IEEE state, overflow and tall sparse shape: PASS'
end program
