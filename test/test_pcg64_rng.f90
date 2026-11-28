program test_pcg64_rng
  use sklearn_pcg64_rng, only: pcg64_random_state
  use sklearn_common, only: require
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  type(pcg64_random_state) :: rng,copy
  integer(int64), parameter :: expected(4)=[int(z'A30FEBCFD9C2825F',int64),int(z'4510BDF882D9D721',int64), &
    int(z'0A7D3DA94ECDE8B8',int64),int(z'043B27B61342F01D',int64)]
  integer(int64) :: a,b
  integer :: i
  logical :: mask(19),other(19)
  call rng%seed(0_int64)
  do i=1,4
    call require(rng%raw_uint64()==expected(i),'PCG64 seed-zero raw bits match NumPy')
  end do
  a=rng%raw_uint32();copy=rng
  do i=1,19
    a=rng%raw_uint32();b=copy%raw_uint32()
    call require(a==b,'copy preserves cached uint32 and state')
  end do
  mask=.false.;mask(:7)=.true.;other=mask
  call rng%shuffle(mask);call copy%shuffle(other)
  call require(all(mask.eqv.other).and.count(mask)==7,'copied shuffle and selected-count preservation')
  call rng%seed(4294967295_int64);copy=rng
  a=rng%raw_uint64();b=copy%raw_uint64()
  call require(a==b,'full uint32 seed range')
  call require(rng%integer_index(0)==0,'zero interval endpoint')
  a=rng%raw_uint64();b=copy%raw_uint64()
  call require(a==b,'zero interval consumes no bits')
  print *, 'PCG64 RNG: PASS'
end program
