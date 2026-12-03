program sparse_optics_example
  use sklearn,only:dp,csr_matrix,csr_from_dense,optics
  implicit none
  type(optics)::model
  real(dp)::x(7,1)
  integer,allocatable::labels(:)
  x(:,1)=[0._dp,.1_dp,.2_dp,5._dp,5.1_dp,5.2_dp,20._dp]
  model%metric='euclidean';model%min_samples=2;model%max_eps=1
  model%cluster_method='dbscan';model%eps=.3_dp
  labels=model%fit_predict(csr_from_dense(x))
  print '(a,7i3)','Labels: ',labels
  print '(a,i0)','Features: ',model%n_features_in_
end program
