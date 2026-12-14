program count_sketch_state_memory_probe
  use sklearn_common,only:dp,require
  use sklearn_polynomial_count_sketch,only:polynomial_count_sketch
  use sklearn_sparse,only:csr_from_arrays
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  integer,parameter::n=256,p=100000
  integer::ptr(n+1),cols(n),i
  real(dp)::values(n)
  real(dp),allocatable::z(:,:)
  type(csc_matrix)::x
  type(polynomial_count_sketch)::model
  type(legacy_random_state)::rng
  do i=1,n
    ptr(i)=i;cols(i)=mod(997*i,p)+1;values(i)=real(mod(i,7)+1,dp)/7
  end do
  ptr(n+1)=n+1;x=csc_from_csr(csr_from_arrays(n,p,ptr,cols,values))
  model%degree=3;model%n_components=17;model%coef0=.7_dp;model%random_state=-1
  call seed_legacy_uint32(rng,4294967295_int64)
  z=model%fit_transform(x,random_state=rng)
  call require(all(shape(z)==[n,17]).and.all(ieee_is_finite(z)),'large sparse mutable CSC sketch')
  call require(all(shape(model%index_hash_)==[3,p+1]),'large augmented hash shape')
  print *,'Large CSC mutable CountSketch: PASS'
end program
