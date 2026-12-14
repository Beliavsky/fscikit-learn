! NumPy 2.2.6 C-input PCA products with F-layout fitted components.
! Reuses native OpenBLAS reduction adapters; see LICENSES/OpenBLAS-LICENSE.
! NumPy pairwise mean follows the existing QDA reduction adapter.
module sklearn_pca_product
 use,intrinsic::ieee_arithmetic,only:ieee_fma
 use sklearn_common,only:dp
 use sklearn_kernel_dispatch,only:kernel_blas_dot,kernel_blas_transpose_column
 implicit none
 private
 public::pca_project,pca_product,pca_source_mean
contains
 function pca_source_mean(x)result(mean)
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::mean(:)
  mean=sum(x,dim=1)/size(x,1)
  if(size(x,2)==1)mean(1)=pairwise_sum(x(:,1))/size(x,1)
 end function
 function pca_project(x,components)result(value)
  real(dp),intent(in)::x(:,:),components(:,:)
  real(dp),allocatable::value(:,:)
  integer::i,j,l,n,k
  n=size(x,1);k=size(components,1);allocate(value(n,k))
  do j=1,k
   do i=1,n
    if(n==1.and.k>1)then
     value(i,j)=kernel_blas_transpose_column(components(j,:),x(i,:),j,k)
    else if(n>1.and.k>1)then
     ! C input times the C transpose of F components uses the serial TT kernel.
     value(i,j)=0
     do l=1,size(x,2)
      value(i,j)=ieee_fma(x(i,l),components(j,l),value(i,j))
     end do
    else
     value(i,j)=kernel_blas_dot(x(i,:),components(j,:),n,k,i,j)
    end if
   end do
  end do
 end function
 function pca_product(a,b)result(value)
  real(dp),intent(in)::a(:,:),b(:,:)
  real(dp),allocatable::value(:,:)
  integer::i,j
  allocate(value(size(a,1),size(b,2)))
  do j=1,size(b,2)
   do i=1,size(a,1)
    value(i,j)=kernel_blas_dot(a(i,:),b(:,j),size(a,1),size(b,2),i,j)
   end do
  end do
 end function
  recursive real(dp)function pairwise_sum(a)result(value)
    real(dp),intent(in)::a(:)
    real(dp)::parts(8)
    integer::n,i,whole,half
    n=size(a);value=-0._dp
    if(n<8)then
      do i=1,n
        value=value+a(i)
      end do
    else if(n<=128)then
      parts=a(:8);whole=n-mod(n,8)
      do i=9,whole,8
        parts=parts+a(i:i+7)
      end do
      value=((parts(1)+parts(2))+(parts(3)+parts(4)))+((parts(5)+parts(6))+(parts(7)+parts(8)))
      do i=whole+1,n
        value=value+a(i)
      end do
    else
      half=n/2;half=half-mod(half,8);value=pairwise_sum(a(:half))+pairwise_sum(a(half+1:))
    end if
  end function
end module
