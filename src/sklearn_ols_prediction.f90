! NumPy 2.2.6 C-order prediction; typed integration is MIT.
! Small NT GEMM order: Copyright (c) 2021, The OpenBLAS Project (BSD-3-Clause).
! Full retained conditions: vendor/lapack-svd/OPENBLAS-SMALL-GEMM-LICENSE.
module sklearn_ols_prediction
 use sklearn_common,only:dp,require
 use sklearn_numpy_matvec,only:numpy_matvec
 use,intrinsic::ieee_arithmetic,only:ieee_fma
 implicit none
 private
 public::ols_prediction_product
contains
 function ols_prediction_product(x,coefficients)result(y)
  real(dp),intent(in)::x(:,:),coefficients(:,:)
  real(dp),allocatable::y(:,:)
  integer::n,p,t,i,j,k
  n=size(x,1);p=size(x,2);t=size(coefficients,1)
  call require(size(coefficients,2)==p,'OLS prediction product width differs')
  allocate(y(n,t))
  if(t==1)then
   y(:,1)=numpy_matvec(x,coefficients(1,:),c_order=.true.)
  else if(n==1)then
   y(1,:)=numpy_matvec(coefficients,x(1,:),c_order=.true.)
  else if(real(n,dp)*real(t,dp)*real(p,dp)<=1000000._dp)then
   ! OpenBLAS SkylakeX small NT kernel, alpha=1 and beta=0. Each output
   ! lane accumulates K in order with FMA, without horizontal reduction.
   y=0
   do k=1,p
    do j=1,t
     do i=1,n
      y(i,j)=ieee_fma(x(i,k),coefficients(j,k),y(i,j))
     enddo
    enddo
   enddo
  else
   y=matmul(x,transpose(coefficients))
  endif
 end function
end module
