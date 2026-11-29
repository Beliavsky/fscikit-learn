program kfold_invalid_driver
  use sklearn_model_selection,only:kfold,stratified_kfold,index_split
  implicit none
  type(kfold)::plain
  type(stratified_kfold)::strat
  type(index_split),allocatable::folds(:)
  character(32)::name
  call get_command_argument(1,name)
  select case(trim(name))
  case('plain_one')
    plain%n_splits=1;folds=plain%split(6)
  case('plain_large')
    plain%n_splits=7;folds=plain%split(6)
  case('plain_empty')
    folds=plain%split(0)
  case('plain_seed')
    plain%n_splits=3;plain%shuffle=.true.;plain%random_state=-1;folds=plain%split(6)
  case('strat_one')
    strat%n_splits=1;folds=strat%split([0,0,0,1,1,1])
  case('strat_large')
    strat%n_splits=7;folds=strat%split([0,0,0,1,1,1])
  case('strat_empty')
    folds=strat%split([integer::])
  case('strat_classes')
    strat%n_splits=3;folds=strat%split([0,0,1,1,2,2])
  case('strat_seed')
    strat%n_splits=3;strat%shuffle=.true.;strat%random_state=-1;folds=strat%split([0,0,0,1,1,1])
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
