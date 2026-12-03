program optics_core_chunks_example
  use sklearn,only:dp,optics,csr_from_dense
  implicit none
  type(optics)::model
  real(dp)::x(7,1)
  integer,allocatable::labels(:)
  x(:,1)=[0._dp,.1_dp,.2_dp,5._dp,5.1_dp,5.2_dp,20._dp]
  model%min_samples=2;model%metric='euclidean';model%max_eps=1
  model%cluster_method='dbscan';model%eps=.3_dp
  ! A deliberately tiny budget shows two-row core-neighbor batches.
  model%working_memory=64._dp/1048576._dp
  labels=model%fit_predict(csr_from_dense(x))
  print '(a,7i3)','Labels: ',labels
  print '(a,i0)','Core rows: ',model%core_batch_rows_
  print '(a,i0)','Core batches: ',model%n_core_batches_
end program
