! Internal NumPy 2.2.6 real64 dot layout adapter; original integration MIT.
! Uses attributed OpenBLAS DDOT/GEMV translations and retained BSD notices.
module sklearn_numpy_matvec
  use sklearn_common,only:dp,require
  use sklearn_blas_reduction,only:ddot_lanes
  use fsk_svd_blas_updates,only:svd_gemv
  use,intrinsic::ieee_arithmetic,only:ieee_fma
  implicit none
  private
  public::numpy_matvec
contains
  function numpy_matvec(a,x,transposed,c_order)result(y)
    real(dp),contiguous,intent(in)::a(:,:)
    real(dp),intent(in)::x(:)
    logical,optional,intent(in)::transposed,c_order
    real(dp),allocatable::y(:),stored(:,:)
    integer::m,n,inputs,outputs,i
    logical::t,c
    character::operation
    m=size(a,1);n=size(a,2);t=.false.;c=.false.
    if(present(transposed))t=transposed
    if(present(c_order))c=c_order
    inputs=n;outputs=m
    if(t)then
      inputs=m;outputs=n
    end if
    call require(size(x)==inputs,'NumPy matvec dimension mismatch')
    allocate(y(outputs));y=0
    if(outputs==0.or.inputs==0)return
    if(outputs==1)then
      if(t)then
        y(1)=ddot_lanes(a(:,1),x)
      else
        y(1)=ddot_lanes(a(1,:),x)
      end if
    else if(inputs==1)then
      ! NumPy's scalar branch uses AXPY into zero-filled output. The BLAS
      ! zero-alpha return matters for signed zero and nonfinite matrix data.
      if(x(1)==0)return
      do i=1,outputs
        if(t)then
          y(i)=ieee_fma(x(1),a(1,i),y(i))
        else
          y(i)=ieee_fma(x(1),a(i,1),y(i))
        end if
      end do
    else if(c)then
      stored=transpose(a);operation='T';if(t)operation='N'
      call svd_gemv(operation,n,m,1._dp,stored,n,x,1,0._dp,y,1)
    else
      operation='N';if(t)operation='T'
      call svd_gemv(operation,m,n,1._dp,a,m,x,1,0._dp,y,1)
    end if
  end function
end module
