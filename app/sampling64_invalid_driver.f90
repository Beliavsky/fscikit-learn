program sampling64_invalid_driver
  use sklearn_random,only:sample_without_replacement
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(legacy_random_state)::rng
  integer(int64),allocatable::out(:)
  character(32)::name
  call get_command_argument(1,name)
  select case(trim(name))
  case('negative_population')
    out=sample_without_replacement(-1_int64,0)
  case('negative_sample')
    out=sample_without_replacement(10_int64,-1)
  case('oversample')
    out=sample_without_replacement(10_int64,11)
  case('method')
    out=sample_without_replacement(10_int64,2,'unknown')
  case('method_case')
    out=sample_without_replacement(10_int64,2,'Auto')
  case('method_padding')
    out=sample_without_replacement(10_int64,2,'auto ')
  case('negative_seed')
    out=sample_without_replacement(10_int64,2,random_state=-1)
  case('large_seed')
    out=sample_without_replacement(10_int64,2,random_state=4294967296_int64)
  case('unseeded_state')
    out=sample_without_replacement(10_int64,2,random_state=rng)
  case('pool_address_overflow')
    out=sample_without_replacement(huge(0_int64),1,'pool',random_state=42)
  case('count_range')
    out=sample_without_replacement(huge(0_int64),2147483648_int64)
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
