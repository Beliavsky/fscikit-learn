program sparse_affinity_example
  use sklearn,only:dp,affinity_propagation,csr_from_dense
  implicit none
  type(affinity_propagation)::model
  real(dp)::x(6,2)
  integer,allocatable::labels(:)
  x(:,1)=[-3._dp,-2._dp,-1._dp,1._dp,2._dp,3._dp];x(:,2)=0
  model%preference=-5
  labels=model%fit_predict(csr_from_dense(x))
  print '(a,6i3)','Labels: ',labels
  print '(a,i0)','Sparse exemplars: ',model%cluster_centers_csr_%n_rows
end program
