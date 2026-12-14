program test_nystroem_rng
  use sklearn,only:dp,nystroem,csr_matrix
  use sklearn_sparse,only:csr_from_dense
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_common,only:require
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(nystroem)::model
  type(legacy_random_state)::rng
  type(csr_matrix)::sparse
  real(dp)::x(7,3),discard
  real(dp),allocatable::z(:,:)
  integer,allocatable::before(:),after(:)
  integer::i,n
  x=reshape([(real(i,dp)/100,i=1,21)],shape(x));sparse=csr_from_dense(x)
  call random_seed(size=n);allocate(before(n),after(n));call random_seed(get=before)
  model%n_components=3;model%random_state=-1
  call rng%seed(42);discard=rng%normal()
  call model%fit(x,random_state=rng)
  call require(all(model%component_indices_==[4,1,2]),'Source warmed mutable first permutation')
  z=model%fit_transform(sparse,random_state=rng)
  call require(all(model%component_indices_==[5,2,1]),'Source warmed mutable second permutation')
  call require(rng%normal()==-.13826430117118466_dp,'permutation preserves Gaussian cache')
  call require(rng%raw_uint32()==613608295_int64,'Source continuation after two mutable fits')
  model%random_state=4294967295_int64
  z=model%fit_transform(x)
  call require(all(model%component_indices_==[2,6,1]),'uint32 maximum field seed')
  call model%fit(sparse)
  call require(all(model%component_indices_==[2,6,1]),'integer field seed restarts on each fit')
  call seed_legacy_uint32(rng,4294967295_int64)
  z=model%fit_transform(x,random_state=rng)
  call require(all(model%component_indices_==[2,6,1]),'explicit maximum-seeded state')
  call model%fit(sparse,random_state=rng)
  call require(all(model%component_indices_==[4,5,6]),'explicit maximum-seeded state continues')
  call random_seed(get=after);call require(all(before==after),'Nystroem seed/state fits preserve intrinsic RNG')
  print *,'Nystroem mutable dense/CSR fits, uint32 seeds, cache, continuation and default reset: PASS'
end program
