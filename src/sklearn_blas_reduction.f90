! OpenBLAS 0.3.29 SkylakeX DDOT reduction lanes; retained OpenBLAS BSD notices.
! Extracted native real64 adapter shared by pairwise dispatch and LIBSVM kernels.
module sklearn_blas_reduction
 use sklearn_common,only:dp
 use,intrinsic::ieee_arithmetic,only:ieee_fma
 implicit none
 private
 public::ddot_lanes
contains
 real(dp) function ddot_lanes(x,y) result(value)
  real(dp),intent(in)::x(:),y(:)
  real(dp)::wide(8,4),narrow(4,4),v(4)
  integer::n,n16,n32,i,j,k,index
  n=size(x);value=0
  if(n==1) then
   value=x(1)*y(1);return
  end if
  n16=n-mod(n,16);n32=n16-mod(n16,32);wide=0;narrow=0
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
  if(n16>n32) then
   do j=1,4
    do k=1,4
     index=n32+(j-1)*4+k;narrow(k,j)=ieee_fma(x(index),y(index),narrow(k,j))
    end do
   end do
  end if
  if(n16>0) then
   do k=1,4
    v(k)=((narrow(k,1)+narrow(k,2))+narrow(k,3))+narrow(k,4)
   end do
   value=(v(1)+v(3))+(v(2)+v(4))
  end if
  do i=n16+1,n
   value=ieee_fma(x(i),y(i),value)
  end do
 end function
end module
