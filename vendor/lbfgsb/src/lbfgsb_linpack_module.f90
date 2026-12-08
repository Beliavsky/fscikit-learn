
!*******************************************************************************
!> license: BSD
!
!  LINPACK support routines for LBFGSB.
!  These have been refactored into modern Fortran.

module lbfgsb_linpack_module

   use,intrinsic::ieee_arithmetic,only:ieee_fma
   use lbfgsb_blas_module
   use lbfgsb_kinds_module, only: wp => lbfgsb_wp

   implicit none

   private

   public :: dpotrf_upper,dpofa,dtrsl,dtrsm_upper_transpose

   contains
!*******************************************************************************

!*******************************************************************************
!>
!  dpofa factors a real symmetric positive definite matrix.
!
!### History
!  * linpack.  this version dated 08/14/78 .
!    cleve moler, university of new mexico, argonne national lab.

   subroutine dpofa(a,lda,n,info)

   integer,intent(in) :: lda !! the leading dimension of the array `a`.
   integer,intent(in) :: n !! the order of the matrix a.
   integer,intent(out) :: info !!  * `info = 0` for normal return.
                               !!  * `info = k` signals an error condition.  the leading minor
                               !!     of order `k` is not positive definite.
   real(wp),intent(inout) :: a(lda,*) !! Dimension `(lda, n)`:
                                      !!
                                      !!  * On entry: the symmetric matrix to be factored.  only the
                                      !!    diagonal and upper triangle are used.
                                      !!  * On return: an upper triangular matrix `r` so that `a = trans(r)*r`
                                      !!    where `trans(r)` is the transpose.
                                      !!    the strict lower triangle is unaltered.
                                      !!    if `info /= 0`, the factorization is not complete.

   real(wp) :: t
   real(wp) :: s
   integer :: j,jm1,k

      do j = 1, n
         info = j
         s = 0.0_wp
         jm1 = j - 1
         if (jm1 >= 1) then
            do k = 1, jm1
               t = a(k,j) - ddot(k-1,a(1,k),1,a(1,j),1)
               t = t/a(k,k)
               a(k,j) = t
               s = s + t*t
            end do
         end if
         s = a(j,j) - s
         if (s <= 0.0_wp) return
         a(j,j) = sqrt(s)
      end do
      info = 0
   end subroutine dpofa
!*******************************************************************************

!*******************************************************************************
!>
!  dtrsl solves systems of the form
!
!   `t * x = b`
!
!  or
!
!   `trans(t) * x = b`
!
!  where t is a triangular matrix of order n. here trans(t)
!  denotes the transpose of the matrix t.
!
!### History
!  * linpack. this version dated 08/14/78 .
!    g. w. stewart, university of maryland, argonne national lab.

subroutine dtrsl(t,ldt,n,b,job,info)

integer,intent(in) :: ldt !! the leading dimension of the array t.
integer,intent(in) :: n !! the order of the system.
integer,intent(in) :: job !! job specifies what kind of system is to be solved.
                          !! if job is:
                          !!
                          !!  * `00`   solve `t*x=b`, t lower triangular,
                          !!  * `01`   solve `t*x=b`, t upper triangular,
                          !!  * `10`   solve `trans(t)*x=b`, t lower triangular,
                          !!  * `11`   solve `trans(t)*x=b`, t upper triangular.
integer,intent(out) :: info !! info contains zero if the system is nonsingular.
                            !! otherwise info contains the index of
                            !! the first zero diagonal element of t.
real(wp),intent(in) :: t(ldt,*) !! t contains the matrix of the system. the zero
                                !! elements of the matrix are not referenced, and
                                !! the corresponding elements of the array can be
                                !! used to store other information.
real(wp),intent(inout) :: b(*) !! On entry: the right hand side of the system.
                               !! On return: the solution, if info == 0. otherwise b is unaltered.

real(wp) :: temp
integer :: case,j,jj

   ! check for zero diagonal elements.
   do info = 1, n
      if (t(info,info) == 0.0_wp) return
   end do
   info = 0

   ! determine the task and go to it.
   case = 1
   if (mod(job,10) /= 0) case = 2
   if (mod(job,100)/10 /= 0) case = case + 2

   select case (case)
   case(1) ! solve t*x=b for t lower triangular
      b(1) = b(1)/t(1,1)
      if (n >= 2) then
         do j = 2, n
            temp = -b(j-1)
            call daxpy(n-j+1,temp,t(j,j-1),1,b(j),1)
            b(j) = b(j)/t(j,j)
         end do
      end if

   case(2) ! solve t*x=b for t upper triangular.
      b(n) = b(n)/t(n,n)
      if (n >= 2) then
         do jj = 2, n
            j = n - jj + 1
            temp = -b(j+1)
            call daxpy(j,temp,t(1,j+1),1,b(1),1)
            b(j) = b(j)/t(j,j)
         end do
      end if

   case(3) ! solve trans(t)*x=b for t lower triangular.
      b(n) = b(n)/t(n,n)
      if (n >= 2) then
         do jj = 2, n
            j = n - jj + 1
            b(j) = b(j) - ddot(jj-1,t(j+1,j),1,b(j+1),1)
            b(j) = b(j)/t(j,j)
         end do
      end if

   case(4) ! solve trans(t)*x=b for t upper triangular.
      b(1) = b(1)/t(1,1)
      if (n >= 2) then
         do j = 2, n
            b(j) = b(j) - ddot(j-1,t(1,j),1,b(1),1)
            b(j) = b(j)/t(j,j)
         end do
      end if

   end select

end subroutine dtrsl

! Multi-RHS upper-transpose solve, matching SciPy's DTRTRS/DTRSM route.
! Reciprocal scaling, 16/8/4/2/1 row blocks and fused updates follow
! OpenBLAS 0.3.28 generic TRSM_LT (Texas at Austin, 2009/2010, BSD).
! Retained notice: LICENSES/OpenBLAS-potf2-BSD.txt.
subroutine dtrsm_upper_transpose(n,nrhs,a,lda,b,ldb,info)
 integer,intent(in)::n,nrhs,lda,ldb
 real(wp),intent(in)::a(lda,*)
 real(wp),intent(inout)::b(ldb,*)
 integer,intent(out)::info
 integer::i,j,k,first,width
 real(wp)::inverse,total
 info=0
 if(n<0)then
  info=-4
 else if(nrhs<0)then
  info=-5
 else if(lda<max(1,n))then
  info=-7
 else if(ldb<max(1,n))then
  info=-9
 end if
 if(info/=0)return
 if(n==0.or.nrhs==0)return
 do i=1,n
  if(a(i,i)==0)then
   info=i;return
  end if
 end do
 if(nrhs==1)then
  call dtrsl(a,lda,n,b(1,1),11,info);return
 end if
 first=1;width=16
 do while(width>0)
  do while(n-first+1>=width)
   if(first>1)then
    do i=first,first+width-1
     do j=1,nrhs
      total=0
      do k=1,first-1
       total=ieee_fma(a(k,i),b(k,j),total)
      end do
      b(i,j)=b(i,j)-total
     end do
    end do
   end if
   do i=first,first+width-1
    inverse=1.0_wp/a(i,i)
    do j=1,nrhs
     b(i,j)=b(i,j)*inverse
     do k=i+1,first+width-1
      b(k,j)=ieee_fma(-a(i,k),b(i,j),b(k,j))
     end do
    end do
   end do
   first=first+width
  end do
  width=width/2
 end do
end subroutine dtrsm_upper_transpose


! OpenBLAS 0.3.28 small-matrix POTF2_U row update order (BSD).
! Copyright 2009, 2010 The University of Texas at Austin.
! GEMV reductions: Copyright (c) 2014, The OpenBLAS Project.
! Retained notices: LICENSES/OpenBLAS-potf2-BSD.txt and OpenBLAS-LICENSE.
subroutine dpotrf_upper(a,lda,n,info)
 integer,intent(in)::lda,n
 real(wp),intent(inout)::a(lda,*)
 integer,intent(out)::info
 real(wp)::diagonal,inverse,lane(4),part
 integer::j,k,i,l,whole,outputs
 info=0
 if(n<0)then
  info=-2;return
 else if(lda<max(1,n))then
  info=-4;return
 end if
 do j=1,n
  diagonal=a(j,j)-ddot(j-1,a(1,j),1,a(1,j),1)
  if(diagonal<=0)then
   a(j,j)=diagonal;info=j;return
  end if
  a(j,j)=sqrt(diagonal);inverse=1._wp/a(j,j)
  whole=j-1-mod(j-1,4);outputs=n-j
  do k=j+1,n
   lane=0
   do i=1,whole
    if(k-j<=outputs-mod(outputs,4))then
     l=mod(i-1,4)+1;lane(l)=ieee_fma(a(i,j),a(i,k),lane(l))
    else if(mod(outputs,2)==1.and.k==n)then
     l=mod(i-1,4)+1;lane(l)=lane(l)+a(i,j)*a(i,k)
    else
     l=mod(i-1,2)+1;lane(l)=lane(l)+a(i,j)*a(i,k)
    end if
   end do
   if(whole>0)a(j,k)=a(j,k)-((lane(1)+lane(3))+(lane(2)+lane(4)))
   select case(j-1-whole)
   case(1)
    a(j,k)=ieee_fma(-a(whole+1,j),a(whole+1,k),a(j,k))
   case(2,3)
    part=ieee_fma(-a(whole+1,j),a(whole+1,k),-a(whole+2,j)*a(whole+2,k))
    if(j-1-whole==3)part=ieee_fma(-a(whole+3,j),a(whole+3,k),part)
    a(j,k)=a(j,k)+part
   end select
   a(j,k)=a(j,k)*inverse
  end do
 end do
end subroutine dpotrf_upper

end module lbfgsb_linpack_module