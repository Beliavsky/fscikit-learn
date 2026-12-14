program test_kernel_csc
  use sklearn_common,only:dp,require
  use sklearn_kernel_approximation,only:rbf_sampler,nystroem,additive_chi2_sampler
  use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
  use sklearn_sparse,only:csr_matrix
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  implicit none
  type(csc_matrix)::x
  type(csr_matrix)::rows,u,v
  type(rbf_sampler)::r,s
  type(nystroem)::ny,nz
  type(additive_chi2_sampler)::a,b
  type(legacy_random_state)::rng,reference
  real(dp)::values(7)
  real(dp),allocatable::z(:,:),want(:,:)
  integer,allocatable::before(:),after(:)
  integer::n
  values=[.25_dp,.75_dp,0._dp,2._dp,1._dp,0._dp,ieee_value(0._dp,ieee_quiet_nan)]
  x=csc_from_arrays(3,2,[1,4,7],[3,3,1,2,1,1,1],values);rows=csr_from_csc(x)
  call random_seed(size=n);allocate(before(n),after(n));call random_seed(get=before)
  call rng%seed(42);reference=rng
  r%n_components=3;s%n_components=3;r%gamma_scale=.true.;s%gamma_scale=.true.
  z=r%fit_transform(x,rng);want=s%fit_transform(rows,reference)
  call require(all(z==want).and.all(r%random_weights_==s%random_weights_),'CSC RBF scale and transform')
  ny%n_components=2;nz%n_components=2
  z=ny%fit_transform(x,rng);want=nz%fit_transform(rows,reference)
  call require(all(z==want).and.all(ny%component_indices_==nz%component_indices_),'CSC Nystroem basis and transform')
  call require(rng%raw_uint32()==reference%raw_uint32(),'CSC shared RBF/Nystroem stream')
  u=a%fit_transform(x);v=b%fit_transform(rows)
  call require(all(u%indptr==v%indptr).and.all(u%indices==v%indices),'CSC additive CSR structure')
  call require(all(transfer(u%data,[0_int64],size(u%data))==transfer(v%data,[0_int64],size(v%data))), &
    'CSC additive CSR data including nonfinite entries')
  call require(all(x%indptr==[1,4,7]).and.all(x%indices==[3,3,1,2,1,1,1]),'CSC kernel input indices preserved')
  call require(all(x%data(:6)==values(:6)).and.ieee_is_nan(x%data(7)),'CSC kernel data and inactive padding preserved')
  call random_seed(get=after);call require(all(before==after),'CSC kernel fits preserve intrinsic RNG')
  print *,'CSC RBF, Nystroem and AdditiveChi2 storage, state and input preservation: PASS'
end program
