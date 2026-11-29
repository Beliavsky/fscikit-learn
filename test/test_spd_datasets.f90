program test_spd_datasets
  use sklearn_common, only: dp,require
  use sklearn_datasets, only: make_spd_matrix
  use sklearn_legacy_rng, only: legacy_random_state
  implicit none
  type(legacy_random_state) :: rng,control
  real(dp), allocatable :: x(:,:),copy(:,:),factor(:,:)
  real(dp) :: expected,pivot,ignored
  integer :: n,i,j,k,seed_size
  integer, allocatable :: before(:),after(:)
  call rng%seed(42);ignored=rng%uniform();expected=1+rng%uniform()
  x=make_spd_matrix(1,42)
  call require(abs(x(1,1)-expected)<1.e-15_dp,'singleton Source construction')
  do n=2,32,5
    x=make_spd_matrix(n,42);copy=make_spd_matrix(n,42)
    call require(all(x==copy),'seeded matrix reproducibility')
    call require(maxval(abs(x-transpose(x)))<2.e-13_dp,'SPD symmetry')
    factor=x
    do j=1,n
      pivot=factor(j,j)-sum(factor(j,:j-1)**2)
      call require(pivot>0,'strict positive Cholesky pivots');factor(j,j)=sqrt(pivot)
      do i=j+1,n
        factor(i,j)=(factor(i,j)-sum(factor(i,:j-1)*factor(j,:j-1)))/factor(j,j)
      end do
    end do
  end do
  call rng%seed(7);call control%seed(7)
  x=make_spd_matrix(3,rng)
  do k=1,12
    ignored=control%uniform()
  end do
  call require(rng%uniform()==control%uniform(),'state consumes n*n+n uniform draws')
  copy=make_spd_matrix(3,rng)
  call require(any(x/=copy),'continued state produces a fresh matrix')
  call random_seed(size=seed_size);allocate(before(seed_size),after(seed_size));call random_seed(get=before)
  x=make_spd_matrix(4);copy=make_spd_matrix(4,0)
  call require(all(x==copy),'native default seed is zero')
  call random_seed(get=after);call require(all(before==after),'does not change intrinsic RNG')
  print *, 'Dense positive definite sample generator: PASS'
end program
