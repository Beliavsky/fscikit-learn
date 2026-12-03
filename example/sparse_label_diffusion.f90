program sparse_label_diffusion
  use sklearn,only:dp,csr_matrix,csr_from_dense,label_propagation,label_spreading
  implicit none
  type(label_propagation)::propagation
  type(label_spreading)::spreading
  type(csr_matrix)::training,query
  real(dp)::x(6,2)
  integer::labels(6)
  x(:,1)=[0._dp,1._dp,2._dp,10._dp,11._dp,12._dp];x(:,2)=0
  labels=[-7,-1,-1,11,-1,-1];training=csr_from_dense(x)
  query=csr_from_dense(x([2,4],:))
  propagation%gamma=.4_dp;call propagation%fit(training,labels)
  print *, 'RBF labels:',propagation%predict(query)
  spreading%gamma=.4_dp;call spreading%fit(training,labels)
  print *, 'Spreading labels:',spreading%predict(query)
  propagation%kernel='knn';propagation%n_neighbors=1
  call propagation%fit(training,labels)
  print *, 'Disconnected KNN probabilities:',propagation%predict_proba(query)
end program
