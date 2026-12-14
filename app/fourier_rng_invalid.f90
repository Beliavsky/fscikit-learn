program fourier_rng_invalid
  use sklearn_kernel_approximation,only:rbf_sampler,skewed_chi2_sampler
  use sklearn_sparse,only:csr_from_dense
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(rbf_sampler)::rbf
  type(skewed_chi2_sampler)::skewed
  integer(int64)::seed
  integer::kind,storage
  character(40)::arg
  real(dp)::x(3,2)
  call get_command_argument(1,arg);read(arg,*)seed
  call get_command_argument(2,arg);read(arg,*)kind
  call get_command_argument(3,arg);read(arg,*)storage
  x=1
  if(kind==0)then
    rbf%random_state=seed
    if(storage==0)then
      call rbf%fit(x)
    else
      call rbf%fit(csr_from_dense(x))
    end if
  else
    skewed%random_state=seed;call skewed%fit(x)
  end if
  error stop 'invalid Fourier seed accepted'
end program
