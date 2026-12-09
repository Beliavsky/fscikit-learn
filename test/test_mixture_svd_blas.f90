program test_mixture_svd_blas
  use sklearn_common,only:dp,require
  implicit none
  real(dp)::a(5,3),original(5,3),x(5),y(7),w(5)
  integer::m,n,lda,incx,incy
  character(20)::guard
  character::trans
  interface
    subroutine fsk_svd_numpy_dgemv(trans,m,n,alpha,a,lda,x,incx,beta,y,incy)
      import dp
      character,intent(in)::trans
      integer,intent(in)::m,n,lda,incx,incy
      real(dp),intent(in)::alpha,beta,a(lda,*),x(*)
      real(dp),intent(inout)::y(*)
    end subroutine
    subroutine fsk_svd_numpy_dger(m,n,alpha,x,incx,y,incy,a,lda)
      import dp
      integer,intent(in)::m,n,lda,incx,incy
      real(dp),intent(in)::alpha,x(*),y(*)
      real(dp),intent(inout)::a(lda,*)
    end subroutine
  end interface
  a=-99;a(:3,:2)=reshape([1._dp,2._dp,3._dp,4._dp,5._dp,6._dp],[3,2]);original=a
  x=[1._dp,-77._dp,2._dp,-77._dp,3._dp];w=[2._dp,-77._dp,4._dp,-77._dp,6._dp];y=-9
  m=3;n=2;lda=5;incx=2;incy=3;trans='N'
  call get_command_argument(1,guard)
  if(len_trim(guard)>0)then
    select case(trim(guard))
    case('gemv_trans');trans='?'
    case('gemv_m','ger_m');m=-1
    case('gemv_n','ger_n');n=-1
    case('gemv_lda','ger_lda');lda=0
    case('gemv_incx','ger_incx');incx=0
    case('gemv_incy','ger_incy');incy=0
    end select
    if(index(guard,'gemv')==1)then
      call fsk_svd_numpy_dgemv(trans,m,n,1._dp,a,lda,x,incx,0._dp,y,incy)
    else
      call fsk_svd_numpy_dger(m,n,1._dp,x,incx,w,incy,a,lda)
    endif
    error stop 'BLAS invalid parameter unexpectedly returned'
  endif
  call fsk_svd_numpy_dgemv('N',3,2,1._dp,a,5,x,2,0._dp,y,3)
  call require(all(y([1,4,7])==[9._dp,12._dp,15._dp]),'strided matrix-vector update')
  call require(all(y([2,3,5,6])==-9),'matrix-vector output padding unchanged')
  call require(all(a==original),'matrix-vector input unchanged')
  y=-9
  call fsk_svd_numpy_dgemv('N',3,2,1._dp,a,5,x,-2,0._dp,y,-3)
  call require(all(y([7,4,1])==[6._dp,9._dp,12._dp]),'negative-stride matrix-vector update')
  y=-9
  call fsk_svd_numpy_dgemv('T',3,2,1._dp,a,5,x,2,1._dp,y,3)
  call require(all(y([1,4])==[5._dp,23._dp]).and.y(7)==-9,'transposed update and beta')
  call fsk_svd_numpy_dger(3,2,.5_dp,x,2,w,2,a,5)
  call require(all(a(:3,:2)==reshape([2._dp,4._dp,6._dp,6._dp,9._dp,12._dp],[3,2])),'rank-one update')
  call require(all(a(4:,:)==original(4:,:)).and.all(a(:,3)==original(:,3)),'rank-one matrix padding unchanged')
  call fsk_svd_numpy_dger(0,2,1._dp,x,2,w,2,a,5)
  call fsk_svd_numpy_dgemv('N',0,2,1._dp,a,5,x,2,0._dp,y,3)
  print *,'Mixture SVD BLAS native passed'
end program
