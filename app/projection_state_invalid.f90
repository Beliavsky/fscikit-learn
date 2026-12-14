program projection_state_invalid
  use sklearn_random_projection,only:gaussian_random_projection,sparse_random_projection
  use sklearn_sparse,only:csr_from_dense
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  class(gaussian_random_projection),allocatable::model
  integer(int64)::seed
  integer::kind,storage
  character(40)::arg
  real(dp)::x(3,2)
  call get_command_argument(1,arg);read(arg,*)seed
  call get_command_argument(2,arg);read(arg,*)kind
  call get_command_argument(3,arg);read(arg,*)storage
  if(kind==0)then
    allocate(gaussian_random_projection::model)
  else
    allocate(sparse_random_projection::model)
  end if
  x=1;model%n_components=1;model%random_state=seed
  if(storage==0)then
    call model%fit(x)
  else
    call model%fit(csr_from_dense(x))
  end if
  error stop 'invalid projection seed accepted'
end program
