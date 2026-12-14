program nystroem_lapack_memory_probe
  use sklearn_common,only:dp,require
  use sklearn_kernel_approximation,only:nystroem
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  integer,parameter::n=256,p=100000
  integer::ptr(n+1),cols(n),i
  real(dp)::data(n)
  real(dp),allocatable::z(:,:)
  type(csr_matrix)::x
  type(nystroem)::model
  do i=1,n
    ptr(i)=i;cols(i)=mod(i*997,p)+1;data(i)=real(mod(i,7)+1,dp)/7
  end do
  ptr(n+1)=n+1;x=csr_from_arrays(n,p,ptr,cols,data)
  model%n_components=24;model%kernel='rbf';model%gamma=.5_dp
  z=model%fit_transform(x)
  call require(all(shape(z)==[n,24]).and.all(ieee_is_finite(z)),'large sparse Nystroem finite projection')
  call require(allocated(model%components_csr_).and..not.allocated(model%components_),'large sparse landmarks retain CSR storage')
  call require(size(model%components_csr_%data)==24,'large sparse stored landmark count')
  print *,'Large sparse Nystroem LAPACK normalization: PASS'
end program
