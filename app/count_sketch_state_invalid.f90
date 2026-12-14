program count_sketch_state_invalid
  use sklearn_common,only:dp
  use sklearn_polynomial_count_sketch,only:polynomial_count_sketch
  use sklearn_sparse,only:csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(polynomial_count_sketch)::model
  type(csc_matrix)::x
  real(dp)::a(3,2)
  integer(int64)::seed
  integer::storage
  character(40)::arg
  call get_command_argument(1,arg);read(arg,*)seed
  call get_command_argument(2,arg);read(arg,*)storage
  a=1;model%random_state=seed
  select case(storage)
  case(0);call model%fit(a)
  case(1);call model%fit(csr_from_dense(a))
  case(2);call model%fit(csc_from_dense(a))
  case(3)
    x=csc_from_dense(a);x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
  case(4)
    x=csc_from_dense(a);x%indices(1)=0;call model%fit(x)
  case(5)
    x=csc_from_dense(a);x%indptr(1)=0;call model%fit(x)
  end select
  error stop 'invalid CountSketch input accepted'
end program
