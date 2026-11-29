program reference_stratified_group_driver
  use sklearn_model_selection,only:stratified_group_kfold,index_split
  implicit none
  type(stratified_group_kfold)::model
  type(index_split),allocatable::folds(:),replay(:)
  integer,allocatable::y(:),groups(:)
  integer::n,shuffle,i
  logical::warning
  read(*,*)n,model%n_splits,shuffle,model%random_state
  allocate(y(n),groups(n))
  if(n>0)then
    read(*,*)y
    read(*,*)groups
  end if
  model%shuffle=shuffle/=0
  folds=model%split(y,groups,warning);replay=model%split(y,groups)
  print *,model%get_n_splits(),merge(1,0,warning)
  do i=1,size(folds)
    if(any(folds(i)%train/=replay(i)%train))error stop 'split repeatability'
    if(any(folds(i)%test/=replay(i)%test))error stop 'split repeatability'
    print *,size(folds(i)%train),size(folds(i)%test)
    print '(*(I0,1X))',folds(i)%train
    print '(*(I0,1X))',folds(i)%test
  end do
end program
