! OpenBLAS 0.3.29 x86_64 GEMV accumulation translated to scalar Fortran.
! Copyright (c) 2014, The OpenBLAS Project. Retained BSD terms in
! OPENBLAS-LICENSE. DGER dispatch follows Copyright 2009, 2010 The University
! of Texas at Austin; retained terms in OPENBLAS-GER-LICENSE. Native adapter MIT.
! This module is internal to the namespaced mixture SVD dependency.
module fsk_svd_blas_updates
  use,intrinsic::iso_fortran_env,only:dp=>real64
  use,intrinsic::ieee_arithmetic,only:ieee_fma
  implicit none
  private
  public::svd_gemv,svd_ger
contains
  subroutine svd_ger(m,n,alpha,x,incx,y,incy,a,lda)
    integer,intent(in)::m,n,incx,incy,lda
    real(dp),intent(in)::alpha,x(*),y(*)
    real(dp),intent(inout)::a(lda,*)
    real(dp)::scaled
    integer::i,j,kx,ky
    if(m==0.or.n==0.or.alpha==0)return
    kx=1;ky=1
    if(incx<0)kx=1-(m-1)*incx
    if(incy<0)ky=1-(n-1)*incy
    do j=1,n
      scaled=alpha*y(ky+(j-1)*incy)
      do i=1,m
        a(i,j)=ieee_fma(scaled,x(kx+(i-1)*incx),a(i,j))
      enddo
    enddo
  end subroutine
  subroutine svd_gemv(trans,m,n,alpha,a,lda,x,incx,beta,y,incy)
    character,intent(in)::trans
    integer,intent(in)::m,n,lda,incx,incy
    real(dp),intent(in)::alpha,beta,a(lda,*),x(*)
    real(dp),intent(inout)::y(*)
    real(dp)::lane(4),part,tail,xx(4),buffer(2048),value
    integer::lx,ly,kx,ky,i,j,k,l,whole,first,last,stop,block,ix,iy,group,rem
    logical::forward,buffered
    forward=trans=='N'.or.trans=='n'
    if(m==0.or.n==0.or.(alpha==0.and.beta==1))return
    lx=m;ly=n
    if(forward)then
      lx=n;ly=m
    endif
    kx=1;ky=1
    if(incx<0)kx=1-(lx-1)*incx
    if(incy<0)ky=1-(ly-1)*incy
    if(beta/=1)then
      do i=0,ly-1
        iy=ky+i*incy
        if(beta==0)then
          y(iy)=0
        else
          y(iy)=beta*y(iy)
        endif
      enddo
    endif
    if(alpha==0)return
    whole=m-mod(m,4)
    if(.not.forward)then
      do first=1,whole,2048
        last=min(whole,first+2047)
        do j=1,n
          lane=0
          group=4
          if(j>n-mod(n,4))group=2
          if(mod(n,2)==1.and.j==n)group=1
          do k=first,last
            l=mod(k-first,4)+1
            if(group==2)l=mod(k-first,2)+1
            ix=kx+(k-1)*incx
            if(group==4)then
              lane(l)=ieee_fma(a(k,j),x(ix),lane(l))
            else
              lane(l)=ieee_fma(1._dp,a(k,j)*x(ix),lane(l))
            endif
          enddo
          if(group/=2)then
            part=(lane(1)+lane(3))+(lane(2)+lane(4))
          else
            part=lane(1)+lane(2)
          endif
          iy=ky+(j-1)*incy
          if(group==4.and.incy==1)then
            y(iy)=ieee_fma(1._dp,alpha*part,y(iy))
          else
            y(iy)=ieee_fma(alpha,part,y(iy))
          endif
        enddo
      enddo
      rem=m-whole
      if(rem>0)then
        do k=1,rem
          xx(k)=x(kx+(whole+k-1)*incx)*alpha
        enddo
        do j=1,n
          iy=ky+(j-1)*incy
          select case(rem)
          case(1)
            y(iy)=ieee_fma(a(whole+1,j),xx(1),y(iy))
          case(2)
            tail=ieee_fma(a(whole+1,j),xx(1),a(whole+2,j)*xx(2))
            y(iy)=y(iy)+tail
          case(3)
            tail=ieee_fma(a(whole+1,j),xx(1),a(whole+2,j)*xx(2))
            tail=ieee_fma(a(whole+3,j),xx(3),tail);y(iy)=y(iy)+tail
          end select
        enddo
      endif
    else
      buffered=incy/=1
      do first=1,whole,2048
        last=min(whole,first+2047);block=last-first+1
        if(buffered)buffer(:block)=0
        j=1
        do while(j<=n)
          group=min(4,n-j+1)
          if(group==3)group=2
          if(incx/=1.and.group<4)group=1
          do k=1,group
            xx(k)=x(kx+(j+k-2)*incx)
          enddo
          if(group==1)xx(1)=alpha*xx(1)
          do i=first,last
            iy=ky+(i-1)*incy
            value=0
            if(buffered)then
              value=buffer(i-first+1)
            else
              value=y(iy)
            endif
            select case(group)
            case(4)
              part=ieee_fma(a(i,j),xx(1),a(i,j+1)*xx(2))
              part=ieee_fma(a(i,j+2),xx(3),part);part=ieee_fma(a(i,j+3),xx(4),part)
              value=ieee_fma(alpha,part,value)
            case(2)
              part=ieee_fma(a(i,j),xx(1),a(i,j+1)*xx(2));value=ieee_fma(alpha,part,value)
            case(1)
              value=ieee_fma(1._dp,a(i,j)*xx(1),value)
            end select
            if(buffered)then
              buffer(i-first+1)=value
            else
              y(iy)=value
            endif
          enddo
          j=j+group
        enddo
        if(buffered)then
          do i=first,last
            iy=ky+(i-1)*incy;y(iy)=y(iy)+buffer(i-first+1)
          enddo
        endif
      enddo
      do i=whole+1,m
        part=0;j=1
        if(lda==m.and.m<4.and.incx==1)then
          stop=n-mod(n,4)
          if(m==1)then
            do j=1,stop,4
              tail=ieee_fma(a(i,j),x(kx+j-1),a(i,j+1)*x(kx+j))
              tail=ieee_fma(a(i,j+2),x(kx+j+1),tail)
              tail=ieee_fma(a(i,j+3),x(kx+j+2),tail);part=part+tail
            enddo
          else
            do j=1,stop,2
              tail=ieee_fma(a(i,j),x(kx+j-1),a(i,j+1)*x(kx+j));part=part+tail
            enddo
          endif
          j=stop+1
        endif
        do k=j,n
          part=ieee_fma(a(i,k),x(kx+(k-1)*incx),part)
        enddo
        iy=ky+(i-1)*incy;y(iy)=ieee_fma(alpha,part,y(iy))
      enddo
    endif
  end subroutine
end module
