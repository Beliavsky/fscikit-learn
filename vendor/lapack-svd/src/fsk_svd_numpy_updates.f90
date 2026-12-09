! Native BLAS entry adapters. Invalid parameters retain reference XERBLA behavior.
subroutine fsk_svd_numpy_dgemv(trans,m,n,alpha,a,lda,x,incx,beta,y,incy)
  use,intrinsic::iso_fortran_env,only:dp=>real64
  use fsk_svd_blas_updates,only:svd_gemv
  implicit none
  character,intent(in)::trans
  integer,intent(in)::m,n,lda,incx,incy
  real(dp),intent(in)::alpha,beta,a(lda,*),x(*)
  real(dp),intent(inout)::y(*)
  interface
    subroutine fsk_svd_dgemv(trans,m,n,alpha,a,lda,x,incx,beta,y,incy)
      import dp
      character::trans
      integer::m,n,lda,incx,incy
      real(dp)::alpha,beta,a(lda,*),x(*),y(*)
    end subroutine
  end interface
  if(index('NnTtCc',trans)==0.or.m<0.or.n<0.or.lda<max(1,m).or.incx==0.or.incy==0)then
    call fsk_svd_dgemv(trans,m,n,alpha,a,lda,x,incx,beta,y,incy)
    return
  endif
  call svd_gemv(trans,m,n,alpha,a,lda,x,incx,beta,y,incy)
end subroutine

subroutine fsk_svd_numpy_dger(m,n,alpha,x,incx,y,incy,a,lda)
  use,intrinsic::iso_fortran_env,only:dp=>real64
  use fsk_svd_blas_updates,only:svd_ger
  implicit none
  integer,intent(in)::m,n,lda,incx,incy
  real(dp),intent(in)::alpha,x(*),y(*)
  real(dp),intent(inout)::a(lda,*)
  interface
    subroutine fsk_svd_dger(m,n,alpha,x,incx,y,incy,a,lda)
      import dp
      integer::m,n,lda,incx,incy
      real(dp)::alpha,x(*),y(*),a(lda,*)
    end subroutine
  end interface
  if(m<0.or.n<0.or.lda<max(1,m).or.incx==0.or.incy==0)then
    call fsk_svd_dger(m,n,alpha,x,incx,y,incy,a,lda)
    return
  endif
  call svd_ger(m,n,alpha,x,incx,y,incy,a,lda)
end subroutine
