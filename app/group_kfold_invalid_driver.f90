program group_kfold_invalid_driver
  use sklearn_model_selection,only:group_kfold,index_split
  implicit none
  type(group_kfold)::model
  type(index_split),allocatable::folds(:)
  character(32)::name
  call get_command_argument(1,name)
  select case(trim(name))
  case('empty')
    folds=model%split([integer::])
  case('one_split')
    model%n_splits=1;folds=model%split([0,1,2,3])
  case('few_samples')
    model%n_splits=2;folds=model%split([0])
  case('few_groups')
    model%n_splits=2;folds=model%split([0,0,0,0])
  case('negative_seed')
    model%n_splits=2;model%shuffle=.true.;model%random_state=-1;folds=model%split([0,1,2,3])
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
