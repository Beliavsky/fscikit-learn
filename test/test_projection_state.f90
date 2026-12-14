program test_projection_state
  use sklearn,only:dp,gaussian_random_projection,sparse_random_projection,csr_matrix,composition_matrix
  use sklearn_sparse,only:csr_from_dense
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_common,only:require
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(gaussian_random_projection)::gaussian
  type(sparse_random_projection)::sparse
  type(legacy_random_state)::rng
  type(composition_matrix)::mapped
  type(csr_matrix)::xcsr
  real(dp)::x(3,3),discard
  real(dp),allocatable::z(:,:),components(:,:),first(:,:)
  integer,allocatable::before(:),after(:)
  integer::i,n
  x=reshape([(real(i,dp)/10,i=1,9)],shape(x));xcsr=csr_from_dense(x)
  call random_seed(size=n);allocate(before(n),after(n));call random_seed(get=before)
  call rng%seed(42);discard=rng%normal()
  gaussian%n_components=2;gaussian%random_state=-1
  call gaussian%fit(x,random_state=rng)
  call require(abs(gaussian%components_(1,1)+.09776762495416377_dp)<1.e-15_dp,'Source warmed Gaussian components')
  sparse%n_components=2;sparse%density=.5_dp;sparse%store_sparse_components=.true.;sparse%random_state=-1
  z=sparse%fit_transform(xcsr,random_state=rng);components=sparse%components_csr_%to_dense()
  call require(all(components==reshape([0._dp,1._dp,0._dp,-1._dp,0._dp,-1._dp],[2,3])), &
    'Source shared-stream sparse components after Gaussian fit')
  call require(rng%normal()==.7674347291529088_dp,'sparse sampling preserves Gaussian cache')
  call require(rng%raw_uint32()==787716372_int64,'Source continuation across both projection types')
  gaussian%n_components=1;gaussian%random_state=4294967295_int64
  z=gaussian%fit_transform(x(:,:1))
  call require(gaussian%components_(1,1)==.6484086742306527_dp,'maximum uint32 Gaussian seed')
  first=gaussian%components_;call gaussian%fit(x(:,:1))
  call require(all(gaussian%components_==first),'integer projection seed resets')
  call rng%seed(42);mapped=sparse%fit_transform_mixed(xcsr,random_state=rng)
  call require(mapped%is_sparse(),'mutable mixed sparse projection output')
  xcsr=sparse%fit_transform_sparse(csr_from_dense(x),random_state=rng)
  call require(xcsr%n_cols==2,'mutable explicit sparse projection output')
  call random_seed(get=after);call require(all(before==after),'projection fits preserve intrinsic RNG')
  print *,'Projection mutable RNG, shared streams, uint32, cache and mixed/sparse APIs: PASS'
end program
