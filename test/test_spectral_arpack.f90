program test_spectral_arpack
  use sklearn_common,only:dp,require
  use sklearn_spectral,only:spectral_embedding,spectral_vectors_from_affinity
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(spectral_embedding)::model,copied
  real(dp)::x(64,3),a(64,64),degree(64),lap(64,64),rayleigh
  real(dp),allocatable::z(:,:),other(:,:),vectors(:,:),residual(:)
  integer::i,j,connected,info,nseed
  integer,allocatable::before(:),after(:)
  character(16)::used
  do j=1,3
    do i=1,64
      x(i,j)=sin(.17_dp*i*j)+.02_dp*i*j
    end do
  end do
  model%affinity='rbf';model%gamma=.3_dp;model%n_components=3
  model%eigen_solver='arpack';model%random_state=7
  call random_seed(size=nseed);allocate(before(nseed),after(nseed));call random_seed(get=before)
  z=model%fit_transform(x);a=model%affinity_matrix_;call random_seed(get=after)
  call require(all(before==after),'SpectralEmbedding preserves global RNG')
  call require(model%eigen_solver_used_=='arpack'.and.model%eigen_info_==0,'SpectralEmbedding actual ARPACK route')
  degree=sum(a,dim=1)
  do i=1,64
    degree(i)=sqrt(degree(i)-a(i,i))
  end do
  vectors=z*spread(degree,2,3);lap=-a
  do j=1,64
    do i=1,64
      lap(i,j)=lap(i,j)/degree(j)/degree(i)
    end do
    lap(j,j)=1
  end do
  do j=1,3
    rayleigh=dot_product(vectors(:,j),matmul(lap,vectors(:,j)))
    residual=matmul(lap,vectors(:,j))-rayleigh*vectors(:,j)
    call require(maxval(abs(residual))<1.e-10_dp,'SpectralEmbedding original Laplacian eigenpair residual')
  end do
  other=spectral_vectors_from_affinity(a,3,.true.,connected,.false.,eigen_solver='arpack',random_state=7)
  call require(maxval(abs(z-other))<1.e-11_dp,'SpectralEmbedding functional/object route')
  copied=model;model%affinity='precomputed';other=model%fit_transform(csr_from_dense(a))
  call require(maxval(abs(z-other))<1.e-8_dp,'SpectralEmbedding CSR precomputed ARPACK')
  other=spectral_vectors_from_affinity(a,3,.true.,connected,.false.,eigen_solver='lobpcg', &
    random_state=7,eigen_tol=1.e-10_dp,solver_used=used,solver_info=info)
  call require(used=='lobpcg'.and.info==0,'SpectralEmbedding explicit LOBPCG iterations')
  call require(maxval(abs(z-other))<1.e-7_dp,'SpectralEmbedding ARPACK/LOBPCG well-separated coordinates')
  print *,'SpectralEmbedding ARPACK, functional/CSR routes and LOBPCG: PASS'
end program
