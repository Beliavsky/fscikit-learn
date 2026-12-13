program reference_numpy_tanh_driver
  use sklearn_common,only:dp
  use sklearn_numpy_tanh,only:numpy_tanh
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  integer::n,i
  real(dp)::x
  read(*,*)n
  do i=1,n
    read(*,*)x
    print '(Z16.16)',transfer(numpy_tanh(x),0_int64)
  end do
end program
