program test_kfold_parity
  use sklearn_model_selection,only:kfold,stratified_kfold,index_split
  use sklearn_common,only:require
  implicit none
  type(kfold)::plain
  type(stratified_kfold)::strat
  type(index_split),allocatable::folds(:),relabelled(:)
  integer::y(12),changed(12),nseed,i,f
  integer,allocatable::before(:),after(:)
  logical::warning
  call random_seed();call random_seed(size=nseed);allocate(before(nseed),after(nseed))
  call random_seed(get=before)
  plain%n_splits=3;plain%shuffle=.true.;plain%random_state=42
  folds=plain%split(12)
  call require(plain%get_n_splits()==3,'KFold split count')
  do f=1,3
    call require(all(folds(f)%test(2:)>folds(f)%test(:3)),'KFold test indices in sample order')
    call require(all(folds(f)%train(2:)>folds(f)%train(:7)),'KFold train indices in sample order')
  end do
  y=[9,9,9,9,9,9,9,9,-3,-3,7,7];changed=merge(-50,merge(80,0,y==-3),y==9)
  strat%n_splits=3
  do i=0,1
    strat%shuffle=i==1;strat%random_state=7
    folds=strat%split(y,warning);relabelled=strat%split(changed)
    call require(warning.and.strat%get_n_splits()==3,'rare classes are permitted and flagged')
    do f=1,3
      call require(all(folds(f)%test==relabelled(f)%test),'class relabeling does not change stratification')
    end do
  end do
  call random_seed(get=after);call require(all(before==after),'seeded splitters preserve intrinsic RNG state')
  print *,'KFold/StratifiedKFold seeded ordering, rare classes and relabeling: PASS'
end program
