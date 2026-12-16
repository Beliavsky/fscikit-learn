program test_spectral_random_state
 use sklearn_common,only:dp,require
 use sklearn_spectral,only:spectral_embedding
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(spectral_embedding)::model
 type(legacy_random_state)::rng,control
 type(csr_matrix)::sparse
 real(dp)::a(8,8)
 real(dp),allocatable::z(:,:),expected(:,:)
 integer::i,j
 do i=1,8
  do j=1,8;a(i,j)=exp(-.1_dp*(i-j)**2);end do
 end do
 sparse=csr_from_dense(a)
 call rng%seed(42)
 z=spectral_embedding(a,random_state=rng,n_components=2,eigen_solver='arpack')
 expected=spectral_embedding(a,random_state=42,n_components=2,eigen_solver='arpack')
 call require(maxval(abs(z-expected))<1.e-12_dp,'borrowed function matches first seeded fit')
 call rng%seed(42);call control%seed(42)
 model%affinity='precomputed';model%eigen_solver='arpack'
 z=model%fit_transform(sparse,random_state=rng)
 expected=spectral_embedding(sparse,random_state=control,n_components=2,eigen_solver='arpack')
 call require(maxval(abs(z-expected))<1.e-12_dp,'CSR estimator forwards borrowed stream')
 call require(rng%raw_uint32()==control%raw_uint32(),'CSR estimator advances borrowed stream')
 control=rng
 model%eigen_solver='lobpcg';call model%fit(a,random_state=rng)
 call require(rng%raw_uint32()==control%raw_uint32(),'small LOBPCG fallback consumes no randomness')
 print *,'SpectralEmbedding borrowed function, dense/CSR methods and fallback RNG PASS'
end program
