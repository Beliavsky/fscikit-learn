program nystroem_rng_invalid
  use sklearn_kernel_approximation,only:nystroem
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(nystroem)::model
  type(csr_matrix)::s
  integer(int64)::seed
  integer::storage
  character(40)::arg
  real(dp)::x(3,2)
  call get_command_argument(1,arg);read(arg,*)seed
  call get_command_argument(2,arg);read(arg,*)storage
  x=1;model%random_state=seed
  if(storage==0)then
    call model%fit(x)
  else
    s=csr_from_dense(x);call model%fit(s)
  end if
  error stop 'invalid seed accepted'
end program
