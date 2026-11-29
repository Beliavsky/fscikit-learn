program safe_sparse_dot_invalid_driver
  use sklearn_sparse_dot,only:safe_sparse_dot
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  implicit none
  real(dp),allocatable::out(:,:),tensor(:,:,:),vector(:)
  real(dp)::scalar
  type(csr_matrix)::a,b,c
  character(32)::arg
  integer,allocatable::ptr(:)
  call get_command_argument(1,arg)
  select case(trim(arg))
  case('dense');call safe_sparse_dot(reshape([1._dp,2._dp],[1,2]),reshape([1._dp],[1,1]),out)
  case('vector');call safe_sparse_dot([1._dp,2._dp],[1._dp],scalar)
  case('tensor');call safe_sparse_dot(reshape([1._dp,2._dp],[1,1,2]),reshape([1._dp],[1,1]),tensor)
  case('left');a=csr_from_dense(reshape([1._dp,2._dp],[1,2]));call safe_sparse_dot(a,reshape([1._dp],[1,1]),out)
  case('right');b=csr_from_dense(reshape([1._dp],[1,1]));call safe_sparse_dot(reshape([1._dp,2._dp],[1,2]),b,out)
  case('sparse')
    a=csr_from_dense(reshape([1._dp,2._dp],[1,2]));b=csr_from_dense(reshape([1._dp],[1,1]))
    call safe_sparse_dot(a,b,c)
  case('storage_left');call safe_sparse_dot(a,reshape([1._dp],[1,1]),out)
  case('storage_right');call safe_sparse_dot(reshape([1._dp],[1,1]),b,out)
  case('capacity')
    allocate(ptr(50001));ptr=1
    a=csr_from_arrays(50000,0,ptr,[integer::],[real(dp)::])
    b=csr_from_arrays(0,50000,[1],[integer::],[real(dp)::]);call safe_sparse_dot(a,b,out)
  end select
  error stop 'dot rejection unexpectedly accepted'
end program
