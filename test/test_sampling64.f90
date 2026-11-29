program test_sampling64
  use sklearn_random,only:sample_without_replacement
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_common,only:require,dp
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(legacy_random_state)::rng,copy
  integer(int64),allocatable::wide(:),owned(:)
  integer,allocatable::narrow(:),before(:),after(:)
  integer::m,nseed,i
  real(dp)::normal,expected
  character(18)::methods(4)=[character(18)::'auto','tracking_selection','reservoir_sampling','pool']
  call random_seed();call random_seed(size=nseed);allocate(before(nseed),after(nseed))
  call random_seed(get=before)
  do m=1,4
    narrow=sample_without_replacement(100,31_int64,trim(methods(m)),42)
    wide=sample_without_replacement(100_int64,31_int64,trim(methods(m)),42)
    call require(all(wide==int(narrow,int64)),'population kinds share sampling order')
  end do
  wide=sample_without_replacement(huge(0_int64),32,random_state=4294967295_int64)
  call require(all(wide>=0).and.all(wide<huge(0_int64)),'int64 sampling bounds')
  call require(any(wide>huge(0)),'sampled values exceed int32 range')
  do i=1,size(wide)
    call require(count(wide==wide(i))==1,'int64 sample uniqueness')
  end do
  owned=wide;wide=0;call require(any(owned>0),'int64 outputs own storage')
  call rng%seed(42);normal=rng%normal();copy=rng;expected=copy%normal()
  wide=sample_without_replacement(4611686018427387905_int64,32,random_state=rng)
  normal=rng%normal();call require(normal==expected,'int64 sampling preserves cached Gaussian')
  wide=sample_without_replacement(0_int64,0)
  call require(size(wide)==0,'int64 empty population')
  call random_seed(get=after);call require(all(before==after),'int64 sampling preserves intrinsic RNG')
  print *,'Int64 sampling populations, overflow-safe storage and RNG continuation: PASS'
end program
