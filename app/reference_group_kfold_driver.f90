program reference_group_kfold_driver
  use sklearn_model_selection,only:group_kfold,index_split
  implicit none
  type(group_kfold)::model
  type(index_split),allocatable::folds(:),replay(:)
  integer,allocatable::groups(:),original(:)
  integer::n,shuffle,i
  read(*,*)n,model%n_splits,shuffle,model%random_state
  allocate(groups(n))
  if(n>0)read(*,*)groups
  original=groups;model%shuffle=shuffle/=0
  folds=model%split(groups);replay=model%split(groups)
  if(any(groups/=original))error stop 'split mutated groups'
  print *,model%get_n_splits()
  do i=1,size(folds)
    if(any(folds(i)%train/=replay(i)%train))error stop 'split repeatability'
    if(any(folds(i)%test/=replay(i)%test))error stop 'split repeatability'
    print *,size(folds(i)%train),size(folds(i)%test)
    print '(*(I0,1X))',folds(i)%train
    print '(*(I0,1X))',folds(i)%test
  end do
end program
