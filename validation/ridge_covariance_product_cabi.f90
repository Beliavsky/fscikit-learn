subroutine reference_ridge_covariance_product(d,r,q,weights,a)bind(C)
  use,intrinsic::iso_c_binding,only:c_int,c_double
  use,intrinsic::ieee_exceptions
  use sklearn_ridge_covariance_product,only:ridge_covariance_product
  implicit none
  integer(c_int),value,intent(in)::d,r
  real(c_double),intent(in)::q(d,r),weights(r)
  real(c_double),intent(out)::a(d,d)
  type(ieee_status_type)::saved
  call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
  a=ridge_covariance_product(q,weights)
  call ieee_set_status(saved)
end subroutine
