program randomized_svd_public_invalid_driver
  use sklearn_randomized_svd,only:randomized_svd,randomized_svd_result
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  real(dp)::a(2,2)
  real(dp),allocatable::empty(:,:)
  type(randomized_svd_result)::out
  type(csr_matrix)::sparse
  character(32)::arg
  call get_command_argument(1,arg);a=1
  select case(trim(arg))
  case('components');out=randomized_svd(a,0)
  case('oversampling');out=randomized_svd(a,1,n_oversamples=-1)
  case('iterations');out=randomized_svd(a,1,n_iter=-1)
  case('normalizer');out=randomized_svd(a,1,power_iteration_normalizer='unknown')
  case('normalizer_padding');out=randomized_svd(a,1,power_iteration_normalizer='LU ')
  case('seed');out=randomized_svd(a,1,random_state=-1)
  case('seed64');out=randomized_svd(a,1,random_state=4294967296_int64)
  case('finite');a(1,1)=ieee_value(0._dp,ieee_quiet_nan);out=randomized_svd(a,1,n_iter=0)
  case('csr_storage');sparse%n_rows=2;sparse%n_cols=2;out=randomized_svd(sparse,1)
  case('capacity');out=randomized_svd(a,huge(0),n_oversamples=0)
  case('addition');out=randomized_svd(a,huge(0),n_oversamples=1)
  case('empty_sign');allocate(empty(0,2));out=randomized_svd(empty,1)
  end select
  error stop 'public SVD rejection unexpectedly accepted'
end program
