program stratified_group_invalid_driver
  use sklearn_group_stratification,only:stratified_group_kfold
  use sklearn_resampling,only:index_split
  implicit none
  type(stratified_group_kfold)::model
  type(index_split),allocatable::folds(:)
  character(32)::name
  call get_command_argument(1,name)
  select case(trim(name))
  case('one_split')
    model%n_splits=1;folds=model%split([0,0,1,1],[0,1,2,3])
  case('too_many_samples')
    folds=model%split([0,0,1,1],[0,1,2,3])
  case('group_length')
    model%n_splits=2;folds=model%split([0,0,1,1],[0,1,2])
  case('class_counts')
    model%n_splits=3;folds=model%split([0,0,1,1,2,2],[0,1,2,3,4,5])
  case('empty')
    folds=model%split([integer::],[integer::])
  case('negative_seed')
    model%n_splits=2;model%shuffle=.true.;model%random_state=-1
    folds=model%split([0,0,1,1],[0,1,2,3])
  case default
    error stop 'unknown case'
  end select
  error stop 'invalid input accepted'
end program
