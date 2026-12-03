program sparse_lof
  use sklearn,only:dp,csr_matrix,csr_from_dense,local_outlier_factor
  implicit none
  type(local_outlier_factor)::model
  type(csr_matrix)::training,query
  real(dp)::x(6,2),q(2,2)
  x(:,1)=[0._dp,.1_dp,.2_dp,.3_dp,.4_dp,10._dp];x(:,2)=2*x(:,1)
  training=csr_from_dense(x)
  model%n_neighbors=2
  print *, 'Training labels:',model%fit_predict(training)
  model%novelty=.true.;call model%fit(training)
  q(1,:)=x(1,:);q(2,:)=20;query=csr_from_dense(q)
  print *, 'Novelty labels:',model%predict(query)
  print *, 'Novelty scores:',model%score_samples(query)
end program
