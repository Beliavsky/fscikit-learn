program test_stratified_group
  use sklearn_group_stratification,only:stratified_group_kfold
  use sklearn_resampling,only:index_split
  use sklearn_common,only:require
  implicit none
  type(stratified_group_kfold)::splitter
  type(index_split),allocatable::folds(:),copy(:)
  integer::y(30),groups(30),visits(30),i,j,f
  logical::warning
  y=[(mod(i,3),i=1,30)];groups=[((i-1)/3-4,i=1,30)]
  folds=splitter%split(y,groups,warning)
  call require(.not.warning.and.size(folds)==5,'balanced grouped fold count')
  visits=0
  do f=1,size(folds)
    visits(folds(f)%test)=visits(folds(f)%test)+1
    do i=1,size(folds(f)%test)
      do j=1,size(folds(f)%train)
        call require(groups(folds(f)%test(i))/=groups(folds(f)%train(j)),'groups remain disjoint')
      end do
    end do
  end do
  call require(all(visits==1),'each sample tested exactly once')
  splitter%shuffle=.true.;splitter%random_state=42
  folds=splitter%split(y,groups);copy=splitter%split(y,groups)
  do f=1,size(folds)
    call require(all(folds(f)%test==copy(f)%test),'seeded replay')
  end do
  copy(1)%test=0;call require(all(folds(1)%test>0),'split ownership')
  y=0;y(1)=1
  folds=splitter%split(y,groups,warning);call require(warning,'rare class warning flag')
  groups=0;y=0
  folds=splitter%split(y,groups)
  call require(count([(size(folds(i)%test)==0,i=1,size(folds))])==4,'source permits fewer groups than folds')
  print *,'StratifiedGroupKFold grouped coverage, warning and replay: PASS'
end program
