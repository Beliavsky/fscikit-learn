program test_randomized_range
  use sklearn_randomized_range,only:randomized_range_finder
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  real(dp)::a(5,3),identity(2,2),tail
  real(dp),allocatable::q(:,:),r(:,:),copy(:,:),empty(:,:)
  type(csr_matrix)::sparse
  type(legacy_random_state)::rng,expected
  integer::i
  a=reshape([(sin(real(i,dp)),i=1,15)],[5,3]);identity=0;identity(1,1)=1;identity(2,2)=1
  q=randomized_range_finder(a,2,3,random_state=42)
  call require(all(shape(q)==[5,2]),'randomized range output dimensions')
  call require(maxval(abs(matmul(transpose(q),q)-identity))<1.e-12_dp,'range basis orthonormal')
  sparse=csr_from_dense(a);r=randomized_range_finder(sparse,2,3,random_state=42)
  call require(maxval(abs(matmul(q,transpose(q))-matmul(r,transpose(r))))<1.e-12_dp,'CSR range matches dense')
  copy=q;q=0;call require(maxval(abs(copy))>0,'range basis owns storage')
  q=randomized_range_finder(a,9,0);call require(all(shape(q)==[5,5]),'oversized range clips final QR width')
  q=randomized_range_finder(a,0,3);call require(all(shape(q)==[5,0]),'zero width range')
  q=randomized_range_finder(reshape([2._dp],[1,1]),1,0)
  call require(q(1,1)==1,'LAPACK scalar QR is identity')
  allocate(empty(5,0));q=randomized_range_finder(empty,2,2)
  call require(all(shape(q)==[5,2]),'zero feature input range shape')
  q=randomized_range_finder(a,2,-3,'unknown',42);r=randomized_range_finder(a,2,0,'none',42)
  call require(all(q==r),'undecorated Source negative iterations and unknown normalizer')
  call seed_legacy_uint32(rng,4294967295_int64);expected=rng
  tail=rng%normal();tail=expected%normal()
  q=randomized_range_finder(a,2,1,'QR',rng)
  do i=1,6;tail=expected%normal();end do
  call require(rng%normal()==expected%normal(),'mutable RNG preserves normal cache and continuation')
  r=randomized_range_finder(a,2,1,'QR',4294967295_int64)
  call require(all(shape(r)==[5,2]),'full uint32 seed accepted')
  print *,'randomized_range_finder dense/CSR, shape, ownership and RNG: PASS'
end program
