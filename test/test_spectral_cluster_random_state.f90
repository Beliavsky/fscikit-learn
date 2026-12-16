program test_spectral_cluster_random_state
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:spectral_clustering
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(spectral_clustering)::model
 type(legacy_random_state)::rng,control
 type(csr_matrix)::sparse
 real(dp)::a(18,18)
 integer,allocatable::labels(:),expected(:)
 integer::i,j
 do i=1,18
  do j=1,18;a(i,j)=exp(-.1_dp*(i-j)**2);end do
 end do
 sparse=csr_from_dense(a)
 model%n_clusters=3;model%n_init=2;model%affinity='precomputed';model%eigen_solver='arpack';model%random_state=42
 expected=model%fit_predict(a)
 call rng%seed(42);labels=model%fit_predict(a,random_state=rng)
 call require(all(labels==expected),'borrowed first fit matches integer seed')
 call rng%seed(42);call control%seed(42)
 labels=spectral_clustering(sparse,random_state=rng,n_clusters=3,n_init=2,eigen_solver='arpack')
 call model%fit(sparse,random_state=control)
 call require(all(labels==model%labels_),'sparse functional/estimator borrowed labels match')
 call require(rng%raw_uint32()==control%raw_uint32(),'functional/estimator RNG advances match')
 model%eigen_solver='dense';model%assign_labels='cluster_qr';control=rng
 call model%fit(a,random_state=rng)
 call require(rng%raw_uint32()==control%raw_uint32(),'native dense QR extension consumes no randomness')
 print *,'SpectralClustering borrowed function, dense/CSR estimator and dense extension PASS'
end program
