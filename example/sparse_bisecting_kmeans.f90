program sparse_bisecting_example
  use sklearn,only:dp,csr_matrix,csr_from_dense,bisecting_kmeans
  implicit none
  type(bisecting_kmeans)::model
  type(csr_matrix)::features
  real(dp)::x(6,2),weights(6)
  x(:,1)=[-3._dp,-2._dp,-1._dp,1._dp,2._dp,3._dp];x(:,2)=0
  weights=[1._dp,2._dp,1._dp,1._dp,1._dp,2._dp]
  features=csr_from_dense(x)
  model%n_clusters=2;model%n_init=3;model%algorithm='elkan';model%tol=0
  call model%fit(features,sample_weight=weights)
  print '(a,2f10.4)','Centers x: ',minval(model%cluster_centers_(:,1)),maxval(model%cluster_centers_(:,1))
  print '(a,f10.4)','Inertia: ',model%inertia_
  print '(a,6i3)','Labels: ',model%predict(features)
end program
