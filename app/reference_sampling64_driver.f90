program reference_sampling64_driver
  use sklearn_random,only:sample_without_replacement
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(legacy_random_state)::rng
  integer(int64)::seed,n,k,raw(3)
  integer::method,warm,j
  integer(int64),allocatable::sample(:),replay(:)
  real(dp)::prefix(2),continuation(2)
  character(18)::names(4)=[character(18)::'auto','tracking_selection','reservoir_sampling','pool']
  read(*,*)seed,n,k,method,warm
  sample=sample_without_replacement(n,k,trim(names(method)),seed)
  replay=sample_without_replacement(n,k,trim(names(method)),seed)
  if(any(sample/=replay))error stop 'seeded sample repeatability'
  call emit('seeded',sample)
  call seed_legacy_uint32(rng,seed);prefix=0
  if(warm/=0)then
    prefix(1)=rng%uniform();prefix(2)=rng%normal()
  end if
  print *,'prefix',2
  print '(*(ES26.17E3,1X))',prefix
  do j=1,2
    sample=sample_without_replacement(n,k,trim(names(method)),rng)
    call emit('stateful',sample)
    continuation(1)=rng%uniform();continuation(2)=rng%normal()
    print *,'continuation',2
    print '(*(ES26.17E3,1X))',continuation
    raw(1)=rng%raw_uint32();raw(2)=rng%raw_uint32();raw(3)=rng%raw_uint32()
    print *,'raw',3
    print '(*(I0,1X))',raw
  end do
contains
  subroutine emit(name,values)
    character(*),intent(in)::name
    integer(int64),intent(in)::values(:)
    print *,name,size(values)
    print '(*(I0,1X))',values
  end subroutine
end program
