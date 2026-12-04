program kernel_arpack_example
  use sklearn,only:dp,kernel_pca,csr_from_dense
  implicit none
  type(kernel_pca)::model
  real(dp)::x(221,5)
  real(dp),allocatable::z(:,:),query(:,:)
  integer::i,j
  do j=1,5
    do i=1,221
      x(i,j)=sin(.137_dp*i*j)+.13_dp*j*cos(.031_dp*i)
    end do
  end do
  model%kernel='rbf';model%gamma=.2_dp;model%n_components=3
  model%eigen_solver='auto';model%tol=1.e-9_dp;model%random_state=7
  z=model%fit_transform(csr_from_dense(x));query=model%transform(x(:4,:))
  if(any(shape(z)/=[221,3]).or.any(shape(query)/=[4,3]))error stop 'KernelPCA output shape'
  print *,'KernelPCA ARPACK eigenvalues:',model%eigenvalues_
  print *,'KernelPCA latent/query shapes:',shape(z),shape(query)
end program
