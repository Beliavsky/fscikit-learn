program reference_feature_sets_driver
  use sklearn_feature_sets, only: feature_index_set
  implicit none
  type(feature_index_set), allocatable :: sets(:)
  integer, allocatable :: values(:)
  integer :: n,jobs,job,op,a,b,count,i,key
  read(*,*) n,jobs;allocate(sets(n))
  do job=1,jobs
    read(*,*) op,a,b,count
    select case(op)
    case(0)
      call sets(a)%clear()
      allocate(values(count))
      if(count>0) read(*,*) values
      do i=1,count
        call sets(a)%add(values(i))
      end do
      deallocate(values)
    case(1)
      if(a/=b) call sets(a)%update(sets(b))
    case(2)
      if(a/=b) then
        call sets(a)%clear();call sets(a)%update(sets(b))
      end if
    case(3)
      sets(a)=sets(a)%difference(sets(b))
    case(4)
      read(*,*) key;call sets(a)%add(key)
    case(5)
      read(*,*) key;print *,merge(1,0,sets(a)%contains(key));cycle
    end select
    print *,sets(a)%values()
  end do
end program
