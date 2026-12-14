! FastICA SVD whitening and scipy.linalg.pinv mixing factorization.
! sklearn 1.6.1 / SciPy 1.15.3 algorithms; retained BSD notices in THIRD_PARTY_NOTICES.md.
! Original MIT economy-LAPACK adapters; no feature-square workspace.
module sklearn_ica_factorization
 use sklearn_common,only:dp,require
 use sklearn_economy_svd,only:economy_svd_right
 use sklearn_kernel_dispatch,only:kernel_blas_dot
 implicit none
 private
 public::ica_svd_whitening,ica_mixing_inverse
contains
 function ica_svd_whitening(centered,k)result(whitening)
  real(dp),intent(in)::centered(:,:)
  integer,intent(in)::k
  real(dp),allocatable::whitening(:,:),s(:),left(:,:),vt(:,:)
  integer::j,p
  p=size(centered,2)
  call require(k>=1.and.k<=minval(shape(centered)),'invalid ICA whitening component count')
  ! Source factors XT, not X: the left vectors and null directions depend on this.
  call economy_svd_right(transpose(centered),s,vt,left)
  call require(all(s(:k)>0),'FastICA whitening singular values must be positive')
  do j=1,k
   if(left(1,j)<0)left(:,j)=-left(:,j)
   if(left(1,j)==0)left(:,j)=0
  end do
  whitening=transpose(left(:,:k))/spread(s(:k),2,p)
 end function
 function ica_mixing_inverse(components)result(mixing)
  real(dp),intent(in)::components(:,:)
  real(dp),allocatable::mixing(:,:),s(:),u(:,:),vt(:,:),scaled(:,:),product(:,:)
  integer::rank,i,j,k,p
  k=size(components,1);p=size(components,2)
  call economy_svd_right(components,s,vt,u)
  rank=count(s>max(k,p)*epsilon(1._dp)*maxval(s))
  scaled=u(:,:rank)/spread(s(:rank),1,k)
  allocate(product(k,p))
  do j=1,p
   do i=1,k
    product(i,j)=kernel_blas_dot(scaled(i,:),vt(:rank,j),k,p,i,j)
   end do
  end do
  mixing=transpose(product)
 end function
end module
