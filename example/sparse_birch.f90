program sparse_birch_example
  use sklearn,only:dp,csr_matrix,csr_from_dense,birch
  implicit none
  type(birch)::model
  real(dp)::x(8,1)
  integer,allocatable::labels(:)
  x(:,1)=[0._dp,.1_dp,.2_dp,.3_dp,5._dp,5.1_dp,5.2_dp,5.3_dp]
  model%threshold=.2_dp;model%branching_factor=2;model%n_clusters=0
  call model%partial_fit(csr_from_dense(x(:4,:)))
  call model%partial_fit(x(5:,:))
  labels=model%predict(csr_from_dense(x))
  print '(a,2f9.4)','Centers: ',model%subcluster_centers_(:,1)
  print '(a,8i3)','Labels: ',labels
  print '(a,i0)','Samples: ',model%n_samples_seen_
end program
