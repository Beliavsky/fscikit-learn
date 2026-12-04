program test_kernel_real_degree
  use sklearn_common,only:dp,require
  use sklearn_kernel_pca,only:kernel_pca
  use sklearn_kernel_dispatch,only:pairwise_kernels
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(kernel_pca)::dense,sparse
  type(csr_matrix)::s
  real(dp)::x(9,2)
  real(dp),allocatable::z(:,:),t(:,:),k(:,:),back(:,:)
  integer::i
  do i=1,9
    x(i,:)=[real(i,dp)/12,real(mod(i,4),dp)/8]
  end do
  dense%kernel='poly';dense%degree=2.5_dp;dense%gamma=.4_dp
  dense%coef0=1;dense%n_components=2
  sparse=dense;s=csr_from_dense(x,store_zeros=.true.)
  z=dense%fit_transform(x);t=sparse%fit_transform(s)
  call require(abs(dense%degree-2.5_dp)<epsilon(1._dp),'KernelPCA retains real degree')
  call require(maxval(abs(z-t))<1.e-9_dp,'fractional degree dense/CSR coordinates')
  t=dense%transform(s)
  call require(maxval(abs(z-t))<1.e-9_dp,'fractional degree dense fit CSR projection')
  t=sparse%transform(x)
  call require(maxval(abs(z-t))<1.e-9_dp,'fractional degree CSR fit dense projection')
  dense%fit_inverse_transform=.true.;dense%alpha=.3_dp
  z=dense%fit_transform(x);back=dense%inverse_transform(z)
  k=pairwise_kernels(z,z,metric='poly',degree=2.5_dp,gamma=.4_dp,coef0=1._dp)
  call require(maxval(abs(back-matmul(k,dense%dual_coef_)))<1.e-12_dp,'fractional preimage kernel')
  do i=1,9
    k(i,i)=k(i,i)+dense%alpha
  end do
  call require(maxval(abs(matmul(k,dense%dual_coef_)-x))<1.e-11_dp,'fractional preimage ridge equations')
  dense%fit_inverse_transform=.false.;dense%degree=0
  z=dense%fit_transform(x)
  call require(all(z==0),'degree zero remains supported')
  print *,'KernelPCA real degree, mixed storage and learned inverse: PASS'
end program
