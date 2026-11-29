program train_test_invalid_driver
  use sklearn_model_selection,only:train_test_split
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  integer,allocatable::train(:),test(:)
  character(40)::name
  call get_command_argument(1,name)
  select case(trim(name))
  case('empty')
    call train_test_split(0,train,test)
  case('one_sample')
    call train_test_split(1,train,test)
  case('test_zero')
    call train_test_split(10,train,test,test_size=0)
  case('train_zero')
    call train_test_split(10,train,test,train_size=0)
  case('test_negative')
    call train_test_split(10,train,test,test_size=-1)
  case('test_count_large')
    call train_test_split(10,train,test,test_size=10)
  case('train_count_large')
    call train_test_split(10,train,test,train_size=10)
  case('test_fraction_one')
    call train_test_split(10,train,test,test_size=1._dp)
  case('train_fraction_negative')
    call train_test_split(10,train,test,train_size=-1._dp)
  case('test_nan')
    call train_test_split(10,train,test,test_size=ieee_value(0._dp,ieee_quiet_nan))
  case('train_inf')
    call train_test_split(10,train,test,train_size=ieee_value(0._dp,ieee_positive_inf))
  case('fractions_sum')
    call train_test_split(10,train,test,test_size=.6_dp,train_size=.5_dp)
  case('counts_sum')
    call train_test_split(10,train,test,test_size=6,train_size=5)
  case('mixed_sum')
    call train_test_split(10,train,test,test_size=.6_dp,train_size=5)
  case('empty_train')
    call train_test_split(10,train,test,train_size=.01_dp)
  case('strat_no_shuffle')
    call train_test_split(6,train,test,shuffle=.false.,stratify=[0,0,0,1,1,1])
  case('strat_length')
    call train_test_split(6,train,test,stratify=[0,0,0,1,1])
  case('strat_singleton')
    call train_test_split(6,train,test,stratify=[0,0,0,0,0,1])
  case('strat_test_small')
    call train_test_split(6,train,test,test_size=1,stratify=[0,0,0,1,1,1])
  case('strat_train_small')
    call train_test_split(6,train,test,train_size=1,stratify=[0,0,0,1,1,1])
  case('negative_seed')
    call train_test_split(10,train,test,random_state=-1,shuffle=.false.)
  case('logical_size')
    call train_test_split(10,train,test,test_size=.true.)
  case('int64_large')
    call train_test_split(10,train,test,test_size=huge(0_int64))
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
