subroutine reference_ridge_eigen_diagonal(m,n,q,weights,diagonal)bind(C)
  use,intrinsic::iso_c_binding,only:c_int,c_double
  use,intrinsic::ieee_exceptions
  use sklearn_ridge_eigen_diagonal,only:ridge_eigen_diagonal
  implicit none
  integer(c_int),value,intent(in)::m,n
  real(c_double),intent(in)::q(m,n),weights(n)
  real(c_double),intent(out)::diagonal(m)
  type(ieee_status_type)::saved
  call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
  diagonal=ridge_eigen_diagonal(q,weights)
  call ieee_set_status(saved)
end subroutine
