program spectral_clustering_solvers
  use sklearn,only:dp,spectral_clustering,csr_from_dense
  implicit none
  type(spectral_clustering)::model
  real(dp)::x(64,2)
  integer,allocatable::labels(:)
  integer::i
  do i=1,64
    x(i,:)=[sin(.17_dp*i),cos(.11_dp*i)]+real(mod(i,3),dp)*2
  end do
  model%n_clusters=3;model%random_state=7;model%eigen_solver='arpack'
  labels=model%fit_predict(x)
  print *,'Spectral clustering solver: ',trim(model%eigen_solver_used_)
  labels=spectral_clustering(csr_from_dense(model%affinity_matrix_),n_clusters=3,random_state=7)
  print *,'Functional CSR labels: ',labels
end program
