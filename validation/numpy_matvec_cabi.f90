subroutine reference_numpy_matvec(m,n,transposed,c_order,a,x,y)bind(C)
  use,intrinsic::iso_c_binding,only:c_int,c_double
  use,intrinsic::ieee_exceptions
  use sklearn_numpy_matvec,only:numpy_matvec
  implicit none
  integer(c_int),value,intent(in)::m,n,transposed,c_order
  real(c_double),intent(in)::a(m,n),x(*)
  real(c_double),intent(out)::y(*)
  integer::inputs,outputs
  type(ieee_status_type)::saved
  inputs=n;outputs=m
  if(transposed/=0)then
    inputs=m;outputs=n
  end if
  call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
  y(:outputs)=numpy_matvec(a,x(:inputs),transposed/=0,c_order/=0)
  call ieee_set_status(saved)
end subroutine
