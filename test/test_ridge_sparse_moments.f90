program test_ridge_sparse_moments
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_ridge_sparse_moments,only:ridge_row_scale,ridge_sparse_product,ridge_sparse_mean,ridge_numpy_sum
  implicit none
  type(csr_matrix)::x,y
  real(dp),allocatable::g(:,:),mean(:)
  real(dp)::scale(2)=[2._dp,0._dp]
  x=csr_from_arrays(2,3,[1,6,8],[3,1,3,2,1,1,2],[.25_dp,2._dp,.75_dp,0._dp,-1._dp,3._dp,4._dp])
  y=ridge_row_scale(x,scale)
  call require(all(y%indptr==[1,3,3]).and.all(y%indices==[1,3]),'DIA times CSR reverse encounter and zero pruning')
  call require(all(y%data==[2._dp,2._dp]),'DIA times CSR duplicate accumulation')
  g=ridge_sparse_product(y,.true.)
  call require(all(g==reshape([8._dp,0._dp,0._dp,0._dp],[2,2])),'sparse Gram product')
  g=ridge_sparse_product(y,.false.)
  call require(all(g==reshape([4._dp,0._dp,4._dp,0._dp,0._dp,0._dp,4._dp,0._dp,4._dp],[3,3])), &
    'CSC covariance product')
  mean=ridge_sparse_mean(y,scale,4._dp,.true.)
  call require(all(mean==[1._dp,0._dp,1._dp]),'twice-scaled sparse feature means')
  call require(all(x%data==[.25_dp,2._dp,.75_dp,0._dp,-1._dp,3._dp,4._dp]),'caller sparse data preserved')
  call require(ridge_numpy_sum([1._dp,2._dp,3._dp,4._dp,5._dp,6._dp,7._dp,8._dp,9._dp])==45, &
    'NumPy pairwise reduction short remainder')
  print *,'Ridge sparse scaling, duplicate/zero order, Gram/covariance, moments and input preservation: PASS'
end program
