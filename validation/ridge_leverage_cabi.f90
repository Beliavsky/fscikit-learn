subroutine reference_ridge_leverage(n,d,x,a,product,diagonal)bind(C)
  use,intrinsic::iso_c_binding,only:c_int,c_double
  use,intrinsic::ieee_exceptions
  use sklearn_ridge_leverage,only:ridge_batch_product,ridge_batch_diagonal
  implicit none
  integer(c_int),value,intent(in)::n,d
  real(c_double),intent(in)::x(n,d),a(d,d)
  real(c_double),intent(out)::product(n,d),diagonal(n)
  type(ieee_status_type)::saved
  call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
  product=ridge_batch_product(x,a);diagonal=ridge_batch_diagonal(x,a)
  call ieee_set_status(saved)
end subroutine

subroutine reference_ridge_sparse_leverage(n,p,nnz,ptr,ind,data,a,means,scale,intercept,diagonal)bind(C)
  use,intrinsic::iso_c_binding,only:c_int,c_double
  use,intrinsic::ieee_exceptions
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_ridge_leverage,only:ridge_sparse_leverage
  implicit none
  integer(c_int),value,intent(in)::n,p,nnz,intercept
  integer(c_int),intent(in)::ptr(n+1),ind(nnz)
  real(c_double),intent(in)::data(nnz),a(p+intercept,p+intercept),means(p),scale(n)
  real(c_double),intent(out)::diagonal(n)
  type(csr_matrix)::x
  type(ieee_status_type)::saved
  call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
  x=csr_from_arrays(n,p,ptr,ind,data)
  diagonal=ridge_sparse_leverage(x,a,means,scale,intercept/=0)
  call ieee_set_status(saved)
end subroutine
