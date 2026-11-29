program randomized_range_invalid_driver
  use sklearn_randomized_range,only:randomized_range_finder
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  real(dp)::a(2,2)
  real(dp),allocatable::q(:,:)
  type(csr_matrix)::sparse
  character(32)::arg
  call get_command_argument(1,arg);a=1
  select case(trim(arg))
  case('size');q=randomized_range_finder(a,-1,1)
  case('seed');q=randomized_range_finder(a,1,1,random_state=-1)
  case('seed64');q=randomized_range_finder(a,1,1,random_state=4294967296_int64)
  case('finite');a(1,1)=ieee_value(0._dp,ieee_quiet_nan);q=randomized_range_finder(a,1,1)
  case('csr_finite')
    sparse=csr_from_arrays(2,2,[1,2,2],[1],[ieee_value(0._dp,ieee_quiet_nan)])
    q=randomized_range_finder(sparse,1,1)
  case('csr_storage');sparse%n_rows=2;sparse%n_cols=2;q=randomized_range_finder(sparse,1,1)
  case('capacity');q=randomized_range_finder(a,huge(0),1)
  end select
  error stop 'range rejection unexpectedly accepted'
end program
