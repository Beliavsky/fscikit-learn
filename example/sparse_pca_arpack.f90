program sparse_pca_arpack_example
  use sklearn,only:dp,pca
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  type(pca)::model,covariance
  type(csr_matrix)::x
  real(dp),allocatable::scores(:,:),projected(:,:)
  x=csr_from_arrays(6,4,[1,3,4,5,7,9,11],[1,4,2,3,1,4,2,3,3,4], &
    [1._dp,2._dp,3._dp,4._dp,2._dp,1._dp,2._dp,1._dp,3._dp,1._dp])
  model%svd_solver='auto';model%n_components=2;model%random_state=7
  scores=model%fit_transform(x);projected=model%transform(x)
  covariance%svd_solver='covariance_eigh';covariance%n_components=2
  call covariance%fit(x)
  print *,trim(model%fit_svd_solver_) ! arpack
  print *,shape(scores)              ! 6, 2
  print *,maxval(abs(scores-projected))
  print *,maxval(abs(model%explained_variance_-covariance%explained_variance_))
end program
