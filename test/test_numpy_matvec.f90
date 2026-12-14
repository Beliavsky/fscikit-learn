program test_numpy_matvec
  use sklearn_common,only:dp,require
  use sklearn_numpy_matvec,only:numpy_matvec
  use,intrinsic::ieee_arithmetic,only:ieee_is_negative,ieee_value,ieee_quiet_nan
  implicit none
  real(dp)::a(2,3)=reshape([1._dp,4._dp,2._dp,5._dp,3._dp,6._dp],[2,3]),before(2,3)
  real(dp)::column(2,1),scalar(1,1),empty(3,0)
  real(dp),allocatable::y(:)
  integer::order
  before=a
  do order=0,1
    y=numpy_matvec(a,[2._dp,-1._dp,3._dp],c_order=order==1)
    call require(all(y==[9._dp,21._dp]),'C/F matrix-vector analytic product')
    y=numpy_matvec(a,[2._dp,-1._dp],transposed=.true.,c_order=order==1)
    call require(all(y==[-2._dp,-1._dp,0._dp]),'C/F transposed matrix-vector analytic product')
  end do
  call require(all(a==before),'matrix-vector products preserve input')
  column(:,1)=[0._dp,-0._dp];y=numpy_matvec(column,[-0._dp])
  call require(all(y==0).and..not.any(ieee_is_negative(y)),'scalar AXPY clears signed-zero output')
  column=ieee_value(0._dp,ieee_quiet_nan);y=numpy_matvec(column,[0._dp])
  call require(all(y==0),'scalar zero-alpha AXPY skips nonfinite matrix values')
  scalar=0;y=numpy_matvec(scalar,[-0._dp])
  call require(ieee_is_negative(y(1)),'scalar-scalar dispatch retains multiplication zero sign')
  y=numpy_matvec(empty,[real(dp)::])
  call require(size(y)==3.and.all(y==0),'empty contraction produces zeros')
  print *,'NumPy matvec C/F dispatch, singleton signs, zero alpha, empty inputs and preservation: PASS'
end program
