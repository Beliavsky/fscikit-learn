program test_finiteness
  use sklearn_common,only:dp,require
  use sklearn_finiteness,only:assert_all_finite
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix
  use,intrinsic::iso_fortran_env,only:real32,int8,int16,int32,int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::a(4,2),nan
  type(csr_matrix)::x
  type(csc_matrix)::c
  type(ieee_status_type)::saved
  type(ieee_flag_type)::flags(5)=[ieee_invalid,ieee_divide_by_zero,ieee_overflow,ieee_underflow,ieee_inexact]
  logical::modes(5),raised(5),after_modes(5),after_flags(5)
  nan=ieee_value(0._dp,ieee_quiet_nan)
  call assert_all_finite([huge(1._dp),huge(1._dp)])
  call assert_all_finite([huge(1._real32),huge(1._real32)])
  call assert_all_finite([1_int8,2_int8]);call assert_all_finite([1_int16,2_int16])
  call assert_all_finite([1_int32,2_int32]);call assert_all_finite([huge(1_int64),-huge(1_int64)])
  call assert_all_finite([.true.,.false.]);call assert_all_finite(['nan','inf'])
  call assert_all_finite(reshape([1._dp,nan],[2,1,1,1,1,1,1,1,1,1,1,1,1,1,1]),allow_nan=.true.)
  call assert_all_finite(reshape([1._real32,real(nan,real32)],[2,1,1,1,1,1,1,1,1,1,1,1,1,1,1]),allow_nan=.true.)
  call assert_all_finite(reshape([cmplx(1._dp,nan,dp)],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]),allow_nan=.true.)
  call assert_all_finite(reshape([cmplx(1._real32,real(nan,real32),real32)],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]), &
    allow_nan=.true.)
  a=nan
  call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_set_halting_mode(ieee_invalid,.true.)
  call ieee_get_halting_mode(flags,modes);call ieee_get_flag(flags,raised)
  call assert_all_finite(a,allow_nan=.true.)
  call assert_all_finite(a(1::2,:),allow_nan=.true.)
  x%data=[nan];c%data=[nan]
  call assert_all_finite(x,allow_nan=.true.);call assert_all_finite(c,allow_nan=.true.)
  call ieee_get_halting_mode(flags,after_modes);call ieee_get_flag(flags,after_flags)
  call require(all(modes.eqv.after_modes).and.all(raised.eqv.after_flags),'finiteness preserves IEEE flags and modes')
  call ieee_set_status(saved)
  print *,'full-rank finiteness native passed'
end program
