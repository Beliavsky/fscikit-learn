! OpenBLAS 0.3.29 double/complex-double dot order, portable scalar emulation.
! Copyright (c) 2014, 2015 The OpenBLAS Project; BSD-3-Clause.
! Level-one partitioning: Copyright 2009, 2010 University of Texas at Austin.
! Retained full notices: LICENSES/OpenBLAS-count-dot-BSD.
! Native integer-count operands and backend controls are MIT adapters.
module sklearn_count_dot
  use sklearn_common,only:dp,require
  use sklearn_ieee_math,only:ieee_product,ieee_difference
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_fma
  implicit none
  private
  public::count_dot_real,count_dot_complex,count_complex_product
contains
  complex(dp) function count_complex_product(x,y)result(z)
    real(dp),intent(in)::x
    complex(dp),intent(in)::y
    real(dp)::re,im
    re=ieee_difference(ieee_product(x,real(y,dp)),ieee_product(0._dp,aimag(y)))
    im=ieee_difference(ieee_product(x,aimag(y)),-ieee_product(0._dp,real(y,dp)))
    z=cmplx(re,im,kind=dp)
  end function
  real(dp) function real_serial(x,y,nonunit)result(value)
    real(dp),intent(in)::x(:),y(:)
    logical,intent(in)::nonunit
    real(dp)::wide(8,4),narrow(4,4),v(4),a,b,p3,p4
    integer::n,n16,n32,i,j,k,index
    n=size(x);value=0
    if(n==1)then
      value=ieee_product(x(1),y(1));return
    end if
    if(nonunit)then
      a=0;b=0
      do i=1,n-modulo(n,4),4
        p3=ieee_product(x(i+2),y(i+2));p4=ieee_product(x(i+3),y(i+3))
        ! The reference compiler contracts m1+m3 and m2+m4 with
        ! the first product fused into the rounded third/fourth product.
        a=a+ieee_fma(x(i),y(i),p3);b=b+ieee_fma(x(i+1),y(i+1),p4)
      end do
      do i=n-modulo(n,4)+1,n
        a=ieee_fma(x(i),y(i),a)
      end do
      value=a+b;return
    end if
    n16=n-modulo(n,16);n32=n16-modulo(n16,32);wide=0;narrow=0
    do i=1,n32,32
      do j=1,4
        do k=1,8
          index=i+(j-1)*8+k-1;wide(k,j)=ieee_fma(x(index),y(index),wide(k,j))
        end do
      end do
    end do
    do j=1,4
      do k=1,4
        narrow(k,j)=wide(k,j)+wide(k+4,j)
      end do
    end do
    if(n16>n32)then
      do j=1,4
        do k=1,4
          index=n32+(j-1)*4+k;narrow(k,j)=ieee_fma(x(index),y(index),narrow(k,j))
        end do
      end do
    end if
    if(n16>0)then
      do k=1,4
        v(k)=((narrow(k,1)+narrow(k,2))+narrow(k,3))+narrow(k,4)
      end do
      value=(v(1)+v(3))+(v(2)+v(4))
    end if
    do i=n16+1,n
      value=ieee_fma(x(i),y(i),value)
    end do
  end function
  complex(dp) function complex_serial(x,y,nonunit)result(value)
    real(dp),intent(in)::x(:)
    complex(dp),intent(in)::y(:)
    logical,intent(in)::nonunit
    real(dp)::same(4,4),cross(4,4),s(4),c(4),dot(4),xr,xi,yr,yi
    integer::n,n8,i,g,k,index
    n=size(x);value=cmplx(0._dp,0._dp,kind=dp)
    if(n==1)then
      value=count_complex_product(x(1),y(1));return
    end if
    same=0;cross=0;dot=0;n8=0
    if(.not.nonunit)n8=n-modulo(n,8)
    do i=1,n8,8
      do g=1,4
        do k=1,4
          index=i+(g-1)*2+(k-1)/2
          xr=x(index);xi=0;yr=real(y(index),dp);yi=aimag(y(index))
          if(modulo(k,2)==1)then
            same(k,g)=ieee_fma(xr,yr,same(k,g));cross(k,g)=ieee_fma(xr,yi,cross(k,g))
          else
            same(k,g)=ieee_fma(xi,yi,same(k,g));cross(k,g)=ieee_fma(xi,yr,cross(k,g))
          end if
        end do
      end do
    end do
    if(n8>0)then
      do k=1,4
        s(k)=(same(k,1)+same(k,2))+(same(k,3)+same(k,4))
        c(k)=(cross(k,1)+cross(k,2))+(cross(k,3)+cross(k,4))
      end do
      dot=[s(1)+s(3),s(2)+s(4),c(1)+c(3),c(2)+c(4)]
    end if
    do i=n8+1,n
      yr=real(y(i),dp);yi=aimag(y(i))
      dot(1)=ieee_fma(x(i),yr,dot(1));dot(2)=ieee_fma(0._dp,yi,dot(2))
      dot(3)=ieee_fma(x(i),yi,dot(3));dot(4)=ieee_fma(0._dp,yr,dot(4))
    end do
    value=cmplx(dot(1)-dot(2),dot(3)+dot(4),kind=dp)
  end function
  real(dp) function count_dot_real(x,y,threads,nonunit)result(value)
    real(dp),intent(in)::x(:),y(:)
    integer,intent(in)::threads
    logical,intent(in)::nonunit
    integer::first,left,used,width
    call require(size(x)==size(y),'count dot length mismatch')
    if(size(x)<=10000.or.threads==1)then
      value=real_serial(x,y,nonunit);return
    end if
    value=0;first=1;left=size(x);used=0
    do while(left>0)
      width=int((int(left,int64)+threads-used-1)/(threads-used))
      value=value+real_serial(x(first:first+width-1),y(first:first+width-1),nonunit)
      first=first+width;left=left-width;used=used+1
    end do
  end function
  complex(dp) function count_dot_complex(x,y,threads,nonunit)result(value)
    real(dp),intent(in)::x(:)
    complex(dp),intent(in)::y(:)
    integer,intent(in)::threads
    logical,intent(in)::nonunit
    integer::first,left,used,width
    complex(dp)::partial
    real(dp)::re,im
    call require(size(x)==size(y),'count dot length mismatch')
    if(size(x)<=10000.or.threads==1)then
      value=complex_serial(x,y,nonunit);return
    end if
    re=0;im=0;first=1;left=size(x);used=0
    do while(left>0)
      width=int((int(left,int64)+threads-used-1)/(threads-used))
      partial=complex_serial(x(first:first+width-1),y(first:first+width-1),nonunit)
      re=re+real(partial,dp);im=im+aimag(partial)
      first=first+width;left=left-width;used=used+1
    end do
    value=cmplx(re,im,kind=dp)
  end function
end module
