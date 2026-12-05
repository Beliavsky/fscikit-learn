program test_csc_scaling
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix,csc_from_dense,csc_from_arrays
  use sklearn_sparse_operations,only:inplace_column_scale,inplace_row_scale
  use,intrinsic::iso_fortran_env,only:real32
  use,intrinsic::ieee_arithmetic,only:ieee_is_negative,ieee_value,ieee_positive_inf
  use,intrinsic::ieee_exceptions
  implicit none
  type(csc_matrix)::x
  real(dp)::a(3,2)
  integer,allocatable::columns(:)
  real(real32),allocatable::rows(:)
  integer::i,axis
  type(ieee_status_type)::saved
  type(ieee_flag_type)::flags(5)=[ieee_invalid,ieee_divide_by_zero,ieee_overflow,ieee_underflow,ieee_inexact]
  logical::modes(5),raised(5),after_modes(5),after_flags(5)
  a(1,:)=[1,0];a(2,:)=[2,3];a(3,:)=[0,4]
  x=csc_from_dense(a)
  call inplace_column_scale(x,[2._dp,-1._dp]);call inplace_row_scale(x,[1,-2,0])
  call require(all(x%data==[2._dp,-8._dp,6._dp,0._dp]).and.ieee_is_negative(x%data(4)), &
    'CSC typed scales preserve storage order and signed zero multiplication')
  x=csc_from_arrays(3,1,[1,4],[1,2,3,2],[1._dp,2._dp,3._dp,99._dp])
  call inplace_column_scale(x,[2._dp])
  call require(all(x%data==[2._dp,4._dp,6._dp,99._dp]),'shared transpose scales active prefix only')
  x=csc_from_arrays(3,1,[1,4],[1,2,3,1,2,3,1],[1._dp,2._dp,3._dp,4._dp,5._dp,6._dp,7._dp])
  call inplace_column_scale(x,[2._dp])
  call require(all(x%data==[2._dp,4._dp,6._dp,4._dp,5._dp,6._dp,7._dp]),'integer-half capacity boundary still shares data')
  x=csc_from_arrays(3,1,[1,4],[1,2,3,1,2,3,1,2],[1._dp,2._dp,3._dp,4._dp,5._dp,6._dp,7._dp,8._dp])
  call inplace_row_scale(x,[2._dp,3._dp,4._dp])
  call require(all(x%data==[(real(i,dp),i=1,8)]),'copy-pruned Source transpose leaves original CSC unchanged')
  do axis=0,1
    x=csc_from_arrays(1,1,[1,2],[1],[ieee_value(0._dp,ieee_positive_inf)])
    call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
    call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
    call ieee_set_halting_mode(ieee_invalid,.true.)
    call ieee_get_halting_mode(flags,modes);call ieee_get_flag(flags,raised)
    if(axis==0)then
      call inplace_column_scale(x,[0._dp])
    else
      call inplace_row_scale(x,[.false.])
    end if
    call ieee_get_halting_mode(flags,after_modes);call ieee_get_flag(flags,after_flags)
    call require(all(modes.eqv.after_modes).and.all(raised.eqv.after_flags),'CSC scaling preserves caller IEEE modes and flags')
    call ieee_set_status(saved)
  end do
  x%n_rows=100000;x%n_cols=200000
  deallocate(x%indptr,x%indices,x%data)
  allocate(x%indptr(200001),x%indices(100000),x%data(100000),columns(200000),rows(100000))
  x%indptr=100001;x%indptr(1)=1;x%indices=[(i,i=1,100000)];x%data=1
  columns=2;rows=.5_real32
  call inplace_column_scale(x,columns);call inplace_row_scale(x,rows)
  call require(all(x%data==1).and.x%nnz()==100000,'large rectangular CSC scaling stays sparse')
  print *,'CSC row/column scaling typed values, signed zeros, pruning boundaries and large sparse shape: PASS'
end program
