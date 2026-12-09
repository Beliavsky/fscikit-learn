! OpenBLAS 0.3.28 POTRF/POTF2 and generic triangular-solve arithmetic.
! Copyright 2009, 2010 The University of Texas at Austin; BSD notices retained
! in LICENSES/OpenBLAS-level3-BSD and THIRD_PARTY_NOTICES.md. Native adapter MIT.
! DDOT/GEMV copyright 2014 The OpenBLAS Project; LICENSES/OpenBLAS-LICENSE.
module sklearn_mixture_precision
  use sklearn_common,only:dp,require
  use sklearn_kernel_dispatch,only:kernel_blas_self_product
  use fsk_svd_blas_updates,only:svd_gemv
  use,intrinsic::ieee_arithmetic,only:ieee_fma,ieee_is_finite
  implicit none
  private
  public::mixture_precision_factor,mixture_cholesky_factor,mixture_precision_cholesky
contains
  real(dp)function strided_dot(x,y)result(value)
    real(dp),intent(in)::x(:),y(:)
    real(dp)::first,second,m3,m4
    integer::i,whole
    first=0;second=0;whole=size(x)-mod(size(x),4)
    do i=1,whole,4
      m3=y(i+2)*x(i+2);m4=y(i+3)*x(i+3)
      first=first+ieee_fma(y(i),x(i),m3);second=second+ieee_fma(y(i+1),x(i+1),m4)
    enddo
    do i=whole+1,size(x)
      first=ieee_fma(y(i),x(i),first)
    enddo
    value=first+second
  end function
  recursive subroutine factor_panel(a,offset,n,info)
    real(dp),intent(inout)::a(:,:)
    integer,intent(in)::offset,n
    integer,intent(out)::info
    real(dp)::pivot,reciprocal,part
    real(dp),allocatable::matrix(:,:),vector(:),column(:)
    integer::j,i,r,k,width,bk,first,last,local_info,lda,ncols
    info=0
    if(n<=32)then
      do j=offset,offset+n-1
        pivot=a(j,j)-strided_dot(a(j,offset:j-1),a(j,offset:j-1))
        if(pivot<=0.or..not.ieee_is_finite(pivot))then
          info=j-offset+1;return
        endif
        pivot=sqrt(pivot);a(j,j)=pivot;i=offset+n-j-1
        if(i>0)then
          lda=size(a,1);ncols=j-offset
          if(allocated(matrix))deallocate(matrix,vector)
          allocate(matrix(lda,ncols),vector(max(1,lda*ncols)));matrix=0;vector=0
          matrix(:i,:)=a(j+1:offset+n-1,offset:j-1)
          do k=1,ncols
            vector(1+(k-1)*lda)=a(j,offset+k-1)
          enddo
          column=a(j+1:offset+n-1,j)
          call svd_gemv('N',i,ncols,-1._dp,matrix,lda,vector,lda,1._dp,column,1)
          reciprocal=1/pivot;a(j+1:offset+n-1,j)=column*reciprocal
        endif
      enddo
      return
    endif
    width=384
    if(n<=4*384)width=n/4
    do first=offset,offset+n-1,width
      bk=min(width,offset+n-first);last=first+bk-1
      call factor_panel(a,first,bk,local_info)
      if(local_info/=0)then
        info=first-offset+local_info;return
      endif
      do r=first,last
        reciprocal=1/a(r,r)
        do i=last+1,offset+n-1
          part=a(i,r)
          do k=first,r-1
            part=ieee_fma(-a(r,k),a(i,k),part)
          enddo
          a(i,r)=part*reciprocal
        enddo
      enddo
      do j=last+1,offset+n-1
        do i=j,offset+n-1
          part=0
          do k=first,last
            part=ieee_fma(a(i,k),a(j,k),part)
          enddo
          a(i,j)=a(i,j)-part
        enddo
      enddo
    enddo
  end subroutine
  subroutine mixture_cholesky_factor(covariance,lower,info)
    real(dp),intent(in)::covariance(:,:)
    real(dp),intent(out)::lower(:,:)
    integer,intent(out)::info
    integer::n,j
    n=size(covariance,1)
    call require(size(covariance,2)==n.and.all(shape(lower)==[n,n]),'mixture Cholesky shape mismatch')
    lower=covariance
    call factor_panel(lower,1,n,info)
    do j=1,n
      lower(:j-1,j)=0
    enddo
  end subroutine
  subroutine invert_lower(lower,inverse)
    real(dp),intent(in)::lower(:,:)
    real(dp),intent(out)::inverse(:,:)
    real(dp)::part,reciprocal,term
    integer::n,start,last,width,i,j,r,k,remaining
    n=size(lower,1);inverse=0
    do j=1,n
      inverse(j,j)=1
    enddo
    start=1
    do while(start<=n)
      remaining=n-start+1;width=16
      do while(width>remaining)
        width=width/2
      enddo
      last=start+width-1
      if(start>1)then
        do j=1,n
          do i=start,last
            part=0
            do k=1,start-1
              part=ieee_fma(lower(i,k),inverse(k,j),part)
            enddo
            inverse(i,j)=inverse(i,j)-part
          enddo
        enddo
      endif
      do i=start,last
        reciprocal=1/lower(i,i)
        do j=1,n
          term=inverse(i,j)*reciprocal;inverse(i,j)=term
          do r=i+1,last
            inverse(r,j)=ieee_fma(-term,lower(r,i),inverse(r,j))
          enddo
        enddo
      enddo
      start=last+1
    enddo
  end subroutine
  subroutine mixture_precision_cholesky(covariance,precision_cholesky,info)
    real(dp),intent(in)::covariance(:,:)
    real(dp),intent(out)::precision_cholesky(:,:)
    integer,intent(out)::info
    real(dp)::lower(size(covariance,1),size(covariance,1)),inverse(size(covariance,1),size(covariance,1))
    integer::n
    n=size(covariance,1)
    call require(all(shape(precision_cholesky)==[n,n]),'mixture precision Cholesky shape mismatch')
    precision_cholesky=0
    call mixture_cholesky_factor(covariance,lower,info)
    if(info/=0)return
    call invert_lower(lower,inverse)
    precision_cholesky=transpose(inverse)
  end subroutine
  subroutine mixture_precision_factor(covariance,precision_cholesky,precision,info)
    real(dp),intent(in)::covariance(:,:)
    real(dp),intent(out)::precision_cholesky(:,:),precision(:,:)
    integer,intent(out)::info
    integer::n
    n=size(covariance,1)
    call require(all(shape(precision)==[n,n]),'mixture precision shape mismatch')
    precision=0
    call mixture_precision_cholesky(covariance,precision_cholesky,info)
    if(info/=0)return
    precision=kernel_blas_self_product(precision_cholesky)
  end subroutine
end module
