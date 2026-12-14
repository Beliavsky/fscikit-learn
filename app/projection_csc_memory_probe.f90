program projection_csc_memory_probe
  use sklearn_random_projection,only:sparse_random_projection
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  integer,parameter::n=128,p=200000,k=64
  integer::ptr(n+1),cols(n),i
  real(dp)::values(n)
  real(dp),allocatable::z(:,:)
  type(csr_matrix)::rows
  type(csc_matrix)::x
  type(sparse_random_projection)::model
  type(legacy_random_state)::rng
  do i=1,n;ptr(i)=i;cols(i)=mod(997*i,p)+1;values(i)=1;end do
  ptr(n+1)=n+1;rows=csr_from_arrays(n,p,ptr,cols,values);x=csc_from_csr(rows)
  model%n_components=k;model%density=1.e-4_dp;model%store_sparse_components=.true.;model%random_state=-1
  call seed_legacy_uint32(rng,4294967295_int64)
  z=model%fit_transform(x,random_state=rng)
  call require(all(shape(z)==[n,k]).and.all(ieee_is_finite(z)),'large mutable sparse projection')
  call require(.not.allocated(model%components_),'large mutable fit omits dense components')
  call require(model%components_csr_%nnz()<5000,'large sparse component count')
  print *,'Large CSC projection: PASS'
end program
