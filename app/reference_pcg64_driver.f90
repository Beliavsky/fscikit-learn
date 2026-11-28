program reference_pcg64_driver
  use sklearn_pcg64_rng, only: pcg64_random_state
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  type(pcg64_random_state) :: rng
  integer(int64) :: seed
  integer :: jobs,action,n,k,i,j
  logical, allocatable :: mask(:)
  read(*,*) seed,jobs;call rng%seed(seed)
  do j=1,jobs
    read(*,*) action,n,k
    select case(action)
    case(0)
      do i=1,n
        print '(z16.16)',rng%raw_uint64()
      end do
    case(1)
      do i=1,n
        print *,rng%raw_uint32()
      end do
    case(2)
      allocate(mask(n));mask=.false.;mask(:k)=.true.;call rng%shuffle(mask)
      print *,merge(1,0,mask);deallocate(mask)
    case(3)
      do i=1,n
        print *,rng%integer_index(k)
      end do
    end select
  end do
end program
