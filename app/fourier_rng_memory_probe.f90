program fourier_rng_memory_probe
  use sklearn_kernel_approximation,only:rbf_sampler,skewed_chi2_sampler
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  integer,parameter::n=256,p=100000
  integer::ptr(n+1),cols(n),i
  real(dp)::data(n)
  real(dp),allocatable::z(:,:),dense(:,:)
  type(csr_matrix)::x
  type(rbf_sampler)::rbf
  type(skewed_chi2_sampler)::skewed
  type(legacy_random_state)::rng
  do i=1,n
    ptr(i)=i;cols(i)=mod(i*997,p)+1;data(i)=real(mod(i,7)+1,dp)/7
  end do
  ptr(n+1)=n+1;x=csr_from_arrays(n,p,ptr,cols,data)
  call seed_legacy_uint32(rng,4294967295_int64)
  rbf%n_components=2;rbf%gamma_scale=.true.;rbf%random_state=-1
  z=rbf%fit_transform(x,random_state=rng)
  call require(all(shape(z)==[n,2]).and.all(ieee_is_finite(z)),'large mutable RBF CSR projection')
  allocate(dense(1,p));dense=1;skewed%n_components=2;skewed%random_state=-1
  z=skewed%fit_transform(dense,random_state=rng)
  call require(all(shape(z)==[1,2]).and.all(ieee_is_finite(z)),'wide mutable skewed projection')
  print *,'Large Fourier mutable RNG fits: PASS'
end program
