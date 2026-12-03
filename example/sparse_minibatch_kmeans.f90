program sparse_minibatch_kmeans
  use sklearn,only:dp,csr_matrix,csr_from_dense,mini_batch_kmeans
  implicit none
  type(mini_batch_kmeans)::model
  type(csr_matrix)::first,last,training
  real(dp)::x(6,2)
  x(:,1)=[0._dp,1._dp,2._dp,8._dp,9._dp,10._dp];x(:,2)=[0._dp,1._dp,0._dp,0._dp,1._dp,0._dp]
  first=csr_from_dense(x(:3,:));last=csr_from_dense(x(4:,:));training=csr_from_dense(x)
  model%n_clusters=2;model%reassignment_ratio=0
  allocate(model%initial_centers(2,2));model%initial_centers=x([1,4],:)
  call model%partial_fit(first);call model%partial_fit(last)
  print *, 'Centers x:',model%cluster_centers_(:,1)
  print *, 'Counts:',model%counts_
  print *, 'Labels:',model%predict(training)
end program
