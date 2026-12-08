! Internal generative-model linear algebra; original adapters MIT.
! OpenBLAS GETF2/GEMV/DDOT notices are retained in LICENSES/OpenBLAS-level3-BSD
! and LICENSES/OpenBLAS-LICENSE; LAPACK DGETRI uses LICENSES/LAPACK-LICENSE.txt.
! This module is not exported by sklearn.
module sklearn_probability_linalg
 use sklearn_common,only:dp,require
 use sklearn_kernel_dispatch,only:kernel_blas_dot
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_fma
 implicit none
 private
 public::probability_product,probability_inverse
contains
  function probability_product(a,b)result(product)
    real(dp),intent(in)::a(:,:),b(:,:)
    real(dp)::product(size(a,1),size(b,2))
    integer::i,j
    do j=1,size(b,2)
      do i=1,size(a,1)
        product(i,j)=kernel_blas_dot(a(i,:),b(:,j),size(a,1),size(b,2),i,j)
      end do
    end do
  end function

  function probability_inverse(a,context,source_order)result(inverse)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::inverse(:,:),lu(:,:),rhs(:)
    integer,allocatable::pivots(:)
    integer::n,i,j,k,info
    character(*),optional,intent(in)::context
    logical,optional,intent(in)::source_order
    character(:),allocatable::label
    real(dp)::temp
    label="IncrementalPCA precision"
    if(present(context))label=context
    call require(all(ieee_is_finite(a)),label//' inverse requires finite values')
    call probability_lu(a,lu,pivots,info)
    call require(info==0,label//' covariance is singular')
    n=size(a,1);allocate(inverse(n,n),rhs(n))
    if(present(source_order))then
      if(source_order)then
        inverse=lu
        ! DGETRI: invert U, then form inv(U)*inv(L), then undo pivots.
        ! LAPACK DGETRI and OpenBLAS TRTI2/TRMV; retained BSD notices.
        do j=1,n
          inverse(j,j)=1/inverse(j,j);rhs(:j-1)=inverse(:j-1,j)
          do k=1,j-1
            temp=rhs(k)
            do i=1,k-1
              rhs(i)=ieee_fma(temp,inverse(i,k),rhs(i))
            end do
            rhs(k)=rhs(k)*inverse(k,k)
          end do
          inverse(:j-1,j)=rhs(:j-1)*(-inverse(j,j))
        end do
        do j=n,1,-1
          rhs(j+1:)=inverse(j+1:,j);inverse(j+1:,j)=0
          if(j<n)call probability_gemv(inverse(:,j+1:),rhs(j+1:),inverse(:,j))
        end do
        do j=n-1,1,-1
          k=pivots(j);rhs=inverse(:,j);inverse(:,j)=inverse(:,k);inverse(:,k)=rhs
        end do
        return
      end if
    end if
    do j=1,n
      rhs=0;rhs(j)=1
      do k=1,n
        i=pivots(k);temp=rhs(k);rhs(k)=rhs(i);rhs(i)=temp
      end do
      do i=1,n
        rhs(i)=rhs(i)-dot_product(lu(i,:i-1),rhs(:i-1))
      end do
      do i=n,1,-1
        rhs(i)=(rhs(i)-dot_product(lu(i,i+1:),rhs(i+1:)))/lu(i,i)
      end do
      inverse(:,j)=rhs
    end do
  end function

  subroutine probability_gemv(a,x,y)
    ! OpenBLAS GEMV_N alpha=-1, beta=1; whole four-row blocks and tail.
    real(dp),intent(in)::a(:,:),x(:)
    real(dp),intent(inout)::y(:)
    real(dp)::part
    integer::i,k,first,count,whole,n
    n=size(x);whole=size(y)-mod(size(y),4)
    do i=1,size(y)
      if(i<=whole)then
        first=1
        do while(n-first+1>=2)
          count=2;if(n-first+1>=4)count=4
          part=ieee_fma(a(i,first),x(first),a(i,first+1)*x(first+1))
          do k=first+2,first+count-1
            part=ieee_fma(a(i,k),x(k),part)
          end do
          y(i)=y(i)-part;first=first+count
        end do
        if(first<=n)y(i)=y(i)-a(i,first)*x(first)
      else
        part=0
        do k=1,n
          part=ieee_fma(a(i,k),x(k),part)
        end do
        y(i)=y(i)-part
      end if
    end do
  end subroutine

  subroutine probability_lu(a,lu,pivots,info)
    ! SciPy's OpenBLAS 0.3.28 GETF2_K, including strided DDOT and GEMV_N
    ! reduction order. Copyright 2009/2010 The University of Texas at Austin;
    ! GEMV/DDOT Copyright (c) 2014 The OpenBLAS Project. BSD notices are
    ! retained in LICENSES/OpenBLAS-level3-BSD and OpenBLAS-LICENSE.
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable,intent(out)::lu(:,:)
    integer,allocatable,intent(out)::pivots(:)
    integer,intent(out)::info
    integer::n,j,i,k,p,whole,first,count,l
    real(dp)::temp,inverse,part,lane(2)
    n=size(a,1);lu=a;allocate(pivots(n));info=0
    do j=1,n
      do i=1,j-1
        p=pivots(i);temp=lu(i,j);lu(i,j)=lu(p,j);lu(p,j)=temp
      end do
      do i=2,j-1
        whole=i-1-mod(i-1,4);lane=0
        do first=1,whole,4
          do l=0,1
            part=ieee_fma(lu(i,first+l),lu(first+l,j),lu(i,first+l+2)*lu(first+l+2,j))
            lane(l+1)=lane(l+1)+part
          end do
        end do
        do k=whole+1,i-1
          lane(1)=ieee_fma(lu(i,k),lu(k,j),lane(1))
        end do
        lu(i,j)=lu(i,j)-(lane(1)+lane(2))
      end do
      whole=n-j+1-mod(n-j+1,4)
      do i=j,n
        if(i<j+whole)then
          first=1
          do while(j-first>=2)
            count=2;if(j-first>=4)count=4
            part=ieee_fma(lu(i,first),lu(first,j),lu(i,first+1)*lu(first+1,j))
            do k=first+2,first+count-1
              part=ieee_fma(lu(i,k),lu(k,j),part)
            end do
            lu(i,j)=lu(i,j)-part;first=first+count
          end do
          if(first<j)lu(i,j)=lu(i,j)-lu(i,first)*lu(first,j)
        else
          part=0
          do k=1,j-1
            part=ieee_fma(lu(i,k),lu(k,j),part)
          end do
          lu(i,j)=lu(i,j)-part
        end if
      end do
      p=j-1+maxloc(abs(lu(j:,j)),dim=1);pivots(j)=p
      if(lu(p,j)==0)then
        if(info==0)info=j
      else if(abs(lu(p,j))>=tiny(1._dp))then
        inverse=1/lu(p,j)
        do k=1,j
          temp=lu(j,k);lu(j,k)=lu(p,k);lu(p,k)=temp
        end do
        lu(j+1:,j)=lu(j+1:,j)*inverse
      end if
    end do
  end subroutine
end module
