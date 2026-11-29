program reference_train_test_driver
  use sklearn_model_selection,only:train_test_split
  use sklearn_common,only:dp
  implicit none
  integer::n,seed,shuf,has_y,test_kind,train_kind,i
  real(dp)::test_value,train_value
  integer,allocatable::y(:),train(:),test(:),copy_train(:),copy_test(:)
  class(*),allocatable::test_size,train_size
  read(*,*)n,seed,shuf,has_y,test_kind,train_kind,test_value,train_value
  if(has_y/=0)then
    allocate(y(n));read(*,*)y
  end if
  if(test_kind==1)allocate(test_size,source=test_value)
  if(test_kind==2)allocate(test_size,source=int(test_value))
  if(train_kind==1)allocate(train_size,source=train_value)
  if(train_kind==2)allocate(train_size,source=int(train_value))
  ! Unallocated allocatables passed to optional dummies are absent.
  call train_test_split(n,train,test,test_size,seed,shuf/=0,y,train_size)
  call train_test_split(n,copy_train,copy_test,test_size,seed,shuf/=0,y,train_size)
  if(any(train/=copy_train).or.any(test/=copy_test))error stop 'split repeatability'
  print *,size(train),size(test)
  print '(*(I0,1X))',train
  print '(*(I0,1X))',test
  if(has_y/=0)then
    print '(*(I0,1X))',y
  end if
end program
