program kernel_csc_memory_probe
  use sklearn_common,only:dp,require
  use sklearn_kernel_approximation,only:rbf_sampler,nystroem,additive_chi2_sampler
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  integer,parameter::n=128,p=200000
  type(csc_matrix)::x
  type(csr_matrix)::rows,out
  type(rbf_sampler)::r
  type(nystroem)::ny
  type(additive_chi2_sampler)::a
  type(legacy_random_state)::rng
  integer::i,ptr(n+1),cols(n)
  real(dp)::values(n)
  real(dp),allocatable::z(:,:)
  do i=1,n;ptr(i)=i;cols(i)=997*i+1;values(i)=1;end do
  ptr(n+1)=n+1;rows=csr_from_arrays(n,p,ptr,cols,values);x=csc_from_csr(rows)
  r%n_components=2;r%gamma_scale=.true.;ny%n_components=2;a%sample_steps=3
  call rng%seed(42)
  z=r%fit_transform(x,rng);call require(all(shape(z)==[n,2]).and.all(ieee_is_finite(z)),'large CSC RBF')
  z=ny%fit_transform(x,rng);call require(all(shape(z)==[n,2]).and.all(ieee_is_finite(z)),'large CSC Nystroem')
  call require(allocated(ny%components_csr_).and..not.allocated(ny%components_),'CSC Nystroem keeps sparse basis')
  out=a%fit_transform(x);call require(out%n_cols==5*p.and.out%nnz()==5*n,'large CSC additive sparse output')
  call require(all(ieee_is_finite(out%data)),'large CSC additive finite output')
  print *,'Large CSC kernel feature maps: PASS'
end program
