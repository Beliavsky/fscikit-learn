program reference_kfold_driver
  use sklearn_model_selection,only:kfold,stratified_kfold,index_split
  implicit none
  type(kfold)::plain
  type(stratified_kfold)::strat
  type(index_split),allocatable::folds(:),replay(:)
  integer,allocatable::y(:),original(:)
  integer::kind,n,k,shuffle,seed,i,configured
  logical::warning
  read(*,*)kind,n,k,shuffle,seed
  allocate(y(n))
  if(n>0)read(*,*)y
  original=y;warning=.false.
  if(kind==0)then
    plain%n_splits=k;plain%shuffle=shuffle/=0;plain%random_state=seed
    folds=plain%split(n);replay=plain%split(n);configured=plain%get_n_splits()
  else
    strat%n_splits=k;strat%shuffle=shuffle/=0;strat%random_state=seed
    folds=strat%split(y,warning);replay=strat%split(y);configured=strat%get_n_splits()
  end if
  if(any(y/=original))error stop 'split mutated target'
  print *,configured,merge(1,0,warning)
  do i=1,size(folds)
    if(any(folds(i)%train/=replay(i)%train))error stop 'split repeatability'
    if(any(folds(i)%test/=replay(i)%test))error stop 'split repeatability'
    print *,size(folds(i)%train),size(folds(i)%test)
    print '(*(I0,1X))',folds(i)%train
    print '(*(I0,1X))',folds(i)%test
  end do
end program
