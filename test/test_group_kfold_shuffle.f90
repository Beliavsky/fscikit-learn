program test_group_kfold_shuffle
  use sklearn_model_selection,only:group_kfold,index_split
  use sklearn_common,only:require
  implicit none
  type(group_kfold)::model
  type(index_split),allocatable::folds(:),copy(:)
  integer::groups(60),original(60),visits(60),f,i,j,counts(7)
  logical::used(7)
  groups=[(mod(i,7)*11-33,i=1,60)];original=groups
  model%n_splits=3;model%shuffle=.true.;model%random_state=42
  folds=model%split(groups);copy=model%split(groups)
  call require(model%get_n_splits()==3,'configured group split count')
  visits=0;counts=0
  do f=1,3
    call require(all(folds(f)%test==copy(f)%test),'group shuffle seeded replay')
    visits(folds(f)%test)=visits(folds(f)%test)+1;used=.false.
    do i=1,size(folds(f)%test)
      j=(groups(folds(f)%test(i))+33)/11+1;used(j)=.true.
      call require(.not.any(groups(folds(f)%train)==groups(folds(f)%test(i))),'group shuffle leakage')
    end do
    call require(count(used)==merge(3,2,f==1),'array_split balances unique group count')
  end do
  call require(all(visits==1).and.all(groups==original),'group partition and input preservation')
  copy(1)%test=0;call require(all(folds(1)%test>0),'group split arrays own storage')
  model%shuffle=.false.;folds=model%split(groups)
  call require(size(folds)==3,'unshuffled route remains available')
  print *,'GroupKFold seeded shuffling, group balance and ownership: PASS'
end program
