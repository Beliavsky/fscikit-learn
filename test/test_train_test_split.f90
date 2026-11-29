program test_train_test_split
  use sklearn_model_selection,only:train_test_split
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  integer,allocatable::train(:),test(:),copy(:),before(:),after(:)
  integer::nseed,y(20),i
  call random_seed();call random_seed(size=nseed);allocate(before(nseed),after(nseed))
  call random_seed(get=before)
  call train_test_split(5,train,test,test_size=.33_dp,random_state=42)
  call require(all(train==[3,1,4]).and.all(test==[2,5]),'source seeded train/test example')
  call train_test_split(10,train,test,train_size=3,test_size=2,shuffle=.false.)
  call require(all(train==[1,2,3]).and.all(test==[4,5]),'explicit counts leave an unused tail')
  call train_test_split(10,train,test,train_size=3_int64,test_size=2_int64,random_state=7)
  call require(size(train)==3.and.size(test)==2,'int64 count adapter')
  copy=train;train=0;call require(all(copy>0),'owned indices')
  y=[(merge(99,-3,i<=18),i=1,20)]
  call train_test_split(20,train,test,random_state=42,stratify=y)
  call require(size(train)==15.and.size(test)==5,'stratified default sizes')
  call require(count(y==-3)==2,'caller labels preserved')
  call random_seed(get=after);call require(all(before==after),'train_test_split preserves intrinsic RNG state')
  print *,'train_test_split source RNG, fractional/count controls and ownership: PASS'
end program
