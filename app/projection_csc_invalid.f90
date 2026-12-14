program projection_csc_invalid
  use sklearn_common,only:dp
  use sklearn_random_projection,only:gaussian_random_projection,sparse_random_projection
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(csc_matrix)::x
  type(gaussian_random_projection),target::g
  type(sparse_random_projection),target::s
  class(gaussian_random_projection),pointer::model
  real(dp),allocatable::z(:,:)
  integer::mode,kind
  character(32)::arg
  call get_command_argument(1,arg);read(arg,*)mode
  call get_command_argument(2,arg);read(arg,*)kind
  model=>g;if(kind==1)model=>s
  model%n_components=1;x=csc_from_dense(reshape([1._dp,2._dp,3._dp,4._dp],[2,2]))
  if(mode/=7)call model%fit(x)
  select case(mode)
  case(0,1,2);x%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  case(3);x%data(1)=ieee_value(0._dp,ieee_positive_inf)
  case(4);x%indptr(1)=0
  case(5);x%indices(1)=3
  case(6);x=csc_from_dense(reshape([1._dp,2._dp],[2,1]))
  case(8);x=csc_from_dense(reshape([real(dp)::],[0,2]))
  end select
  select case(mode)
  case(0,3,4,5,8);call model%fit(x)
  case(2);z=model%inverse_transform(x)
  case default;z=model%transform(x)
  end select
  error stop 'invalid CSC projection input accepted'
end program
