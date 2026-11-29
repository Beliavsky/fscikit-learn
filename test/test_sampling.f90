program test_sampling
  use sklearn_random,only:sample_without_replacement
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_common,only:require,dp
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(legacy_random_state)::rng,copy
  integer,allocatable::sample(:),owned(:),before(:),after(:)
  integer::i,j,nseed
  integer(int64)::raw
  character(18)::methods(4)=[character(18)::'auto','tracking_selection','reservoir_sampling','pool']
  call random_seed();call random_seed(size=nseed);allocate(before(nseed),after(nseed))
  call random_seed(get=before)
  sample=sample_without_replacement(10,5,random_state=42)
  call require(all(sample==[8,1,5,0,7]),'source zero-based sampling example')
  do j=1,4
    sample=sample_without_replacement(37,11,trim(methods(j)),random_state=7)
    call require(all(sample>=0).and.all(sample<37),'sampling bounds')
    do i=1,size(sample)
      call require(count(sample==sample(i))==1,'sampling without replacement')
    end do
    owned=sample;sample=-1;call require(all(owned>=0),'sampling owns output storage')
  end do
  call rng%seed(42);copy=rng
  sample=sample_without_replacement(17,0,'reservoir_sampling',rng)
  do i=1,17
    j=copy%integer_index(i)
  end do
  raw=rng%raw_uint32();call require(raw==copy%raw_uint32(),'empty reservoir advances RNG as source')
  call seed_legacy_uint32(rng,4294967295_int64)
  sample=sample_without_replacement(100,1,random_state=rng)
  call require(size(sample)==1,'mutable full-uint32 seed')
  sample=sample_without_replacement(0,0,random_state=4294967295_int64)
  call require(size(sample)==0,'empty population')
  sample=sample_without_replacement(huge(0),32,random_state=42)
  call require(size(sample)==32.and.all(sample>=0),'tracking avoids population allocation')
  call random_seed(get=after);call require(all(before==after),'sampling preserves intrinsic RNG state')
  print *,'Sampling without replacement methods, state continuation and sparse population: PASS'
end program
