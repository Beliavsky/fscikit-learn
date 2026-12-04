program test_spectral_cluster_solvers
  use sklearn_common,only:dp,require
  use sklearn_cluster,only:spectral_clustering
  use sklearn_spectral,only:spectral_vectors_from_affinity
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(spectral_clustering)::model
  type(legacy_random_state)::state,expected
  real(dp)::x(64,3),a(64,64),draw
  real(dp),allocatable::z(:,:)
  integer,allocatable::labels(:),other(:)
  integer::i,j,connected
  do j=1,3
    do i=1,64
      x(i,j)=sin(.17_dp*i*j)+.02_dp*i*j
    end do
  end do
  model%n_clusters=3;model%n_init=3;model%random_state=7;model%gamma=.3_dp
  model%eigen_solver='arpack';model%assign_labels='discretize'
  labels=model%fit_predict(x);a=model%affinity_matrix_
  call require(model%eigen_solver_used_=='arpack'.and.model%eigen_info_==0,'SpectralClustering actual ARPACK')
  other=spectral_clustering(a,n_clusters=3,random_state=7,n_init=3,assign_labels='discretize')
  call require(all(labels==other),'SpectralClustering functional ARPACK route')
  other=spectral_clustering(csr_from_dense(a),n_clusters=3,random_state=7,n_init=3,assign_labels='discretize')
  call require(all(labels==other),'SpectralClustering functional CSR route')
  call state%seed(7);call expected%seed(7)
  z=spectral_vectors_from_affinity(a,3,.false.,connected,.false.,eigen_solver='arpack',rng=state)
  do i=1,64
    draw=expected%uniform()
  end do
  call require(state%raw_uint32()==expected%raw_uint32(),'ARPACK advances shared RNG by the actual start-vector draws')
  call state%seed(7);call expected%seed(7)
  z=spectral_vectors_from_affinity(a,3,.false.,connected,.false.,eigen_solver='lobpcg',rng=state,eigen_tol=1.e-10_dp)
  do i=1,64
    do j=1,4
      draw=expected%normal()
    end do
  end do
  call require(state%normal()==expected%normal(),'LOBPCG advances shared Gaussian state')
  call require(state%raw_uint32()==expected%raw_uint32(),'LOBPCG advances shared raw state')
  call state%seed(7);call expected%seed(7)
  z=spectral_vectors_from_affinity(a(:4,:4),4,.false.,connected,.false.,eigen_solver='arpack',rng=state)
  do i=1,4
    draw=expected%uniform()
  end do
  call require(state%raw_uint32()==expected%raw_uint32(),'ARPACK dense fallback still consumes its starting-vector draws')
  model%eigen_solver='lobpcg';model%assign_labels='kmeans';model%eigen_tol=1.e-10_dp
  labels=model%fit_predict(x)
  call require(model%eigen_solver_used_=='lobpcg','SpectralClustering iterative LOBPCG')
  print *,'SpectralClustering solvers, functions and shared RNG stream: PASS'
end program
