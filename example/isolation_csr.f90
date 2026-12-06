program isolation_csr
  use sklearn,only:dp,isolation_forest
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(isolation_forest)::model
  type(csr_matrix)::query
  real(dp)::x(10,2),points(3,2)
  integer::i
  do i=1,10
    x(i,1)=real(i-1,dp)/3;x(i,2)=0
  end do
  points(:,1)=[-.5_dp,1._dp,8._dp];points(:,2)=0;query=csr_from_dense(points)
  model%n_estimators=7;model%random_state=7
  call model%fit(x)
  print '(a,3f12.7)','IsolationForest CSR scores:',model%score_samples(query)
end program
