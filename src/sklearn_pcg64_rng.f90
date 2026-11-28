! NumPy 2.2.6 scalar uint32 SeedSequence, PCG64 and boolean shuffle.
! MIT/BSD notices: LICENSES/numpy-PCG64-LICENSE.md,
! LICENSES/numpy-SEEDSEQUENCE-LICENSE.md, THIRD_PARTY_NOTICES.md.
module sklearn_pcg64_rng
  use sklearn_common, only: require
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  private
  public :: pcg64_random_state
  integer(int64), parameter :: mask16=65535_int64,mask32=int(z'FFFFFFFF',int64)
  type :: pcg64_random_state
    private
    integer(int64) :: state(8)=0,increment(8)=0,cached_uint32=0
    logical :: initialized=.false.,has_uint32=.false.
  contains
    procedure :: seed=>pcg_seed
    procedure :: raw_uint64=>pcg_uint64
    procedure :: raw_uint32=>pcg_uint32
    procedure :: integer_index=>pcg_index
    procedure :: shuffle=>pcg_shuffle
  end type
contains
  pure integer(int64) function multiply32(a,b) result(value)
    integer(int64), intent(in) :: a,b
    value=iand(iand(a,mask16)*iand(b,mask16)+ &
      ishft(iand(ishft(a,-16)*iand(b,mask16)+iand(a,mask16)*ishft(b,-16),mask16),16),mask32)
  end function
  integer(int64) function hashmix(value,constant) result(mixed)
    integer(int64), intent(in) :: value
    integer(int64), intent(inout) :: constant
    mixed=ieor(value,constant)
    constant=multiply32(constant,int(z'931E8875',int64))
    mixed=multiply32(mixed,constant);mixed=ieor(mixed,ishft(mixed,-16))
  end function
  pure integer(int64) function mix(a,b) result(value)
    integer(int64), intent(in) :: a,b
    value=iand(multiply32(int(z'CA01F9DD',int64),a)-multiply32(int(z'4973F715',int64),b),mask32)
    value=ieor(value,ishft(value,-16))
  end function
  function seed_words(seed) result(words)
    integer(int64), intent(in) :: seed
    integer(int64) :: words(8),pool(4),constant,value
    integer :: i,j
    constant=int(z'43B0D7E5',int64)
    pool(1)=hashmix(seed,constant)
    do i=2,4
      pool(i)=hashmix(0_int64,constant)
    end do
    do i=1,4
      do j=1,4
        if(i==j) cycle
        value=hashmix(pool(i),constant);pool(j)=mix(pool(j),value)
      end do
    end do
    constant=int(z'8B51F9DD',int64)
    do i=1,8
      value=ieor(pool(mod(i-1,4)+1),constant)
      constant=multiply32(constant,int(z'58F38DED',int64))
      value=multiply32(value,constant);words(i)=ieor(value,ishft(value,-16))
    end do
  end function
  pure function limbs(words) result(value)
    integer(int64), intent(in) :: words(4)
    integer(int64) :: value(8)
    ! NumPy passes two uint64 words in high,low order to the PCG seeder.
    value=[iand(words(3),mask16),ishft(words(3),-16),iand(words(4),mask16),ishft(words(4),-16), &
           iand(words(1),mask16),ishft(words(1),-16),iand(words(2),mask16),ishft(words(2),-16)]
  end function
  pure function add128(a,b) result(value)
    integer(int64), intent(in) :: a(8),b(8)
    integer(int64) :: value(8),carry,total
    integer :: i
    carry=0
    do i=1,8
      total=a(i)+b(i)+carry;value(i)=iand(total,mask16);carry=ishft(total,-16)
    end do
  end function
  subroutine step(self)
    class(pcg64_random_state), intent(inout) :: self
    integer(int64), parameter :: multiplier(8)=[int(z'F645',int64),int(z'9FCC',int64), &
      int(z'DF64',int64),int(z'4385',int64),int(z'5DA4',int64),int(z'1FC6',int64), &
      int(z'ED05',int64),int(z'2360',int64)]
    integer(int64) :: product(8),total,carry
    integer :: i,j
    carry=0
    do i=1,8
      total=carry
      do j=1,i
        total=total+self%state(j)*multiplier(i-j+1)
      end do
      product(i)=iand(total,mask16);carry=ishft(total,-16)
    end do
    self%state=add128(product,self%increment)
  end subroutine
  subroutine pcg_seed(self,seed)
    class(pcg64_random_state), intent(inout) :: self
    integer(int64), intent(in) :: seed
    integer(int64) :: words(8),initial(8),carry,total
    integer :: i
    call require(seed>=0.and.seed<=mask32,'PCG64 seed must fit uint32')
    words=seed_words(seed);initial=limbs(words(:4));self%increment=limbs(words(5:))
    carry=1
    do i=1,8
      total=2*self%increment(i)+carry
      self%increment(i)=iand(total,mask16);carry=ishft(total,-16)
    end do
    self%state=0;call step(self);self%state=add128(self%state,initial);call step(self)
    self%initialized=.true.;self%has_uint32=.false.;self%cached_uint32=0
  end subroutine
  integer(int64) function pcg_uint64(self) result(value)
    class(pcg64_random_state), intent(inout) :: self
    integer(int64) :: low,high
    integer :: i,rotation
    call require(self%initialized,'PCG64 RNG is not seeded')
    call step(self);low=0;high=0
    do i=1,4
      low=ior(low,ishft(self%state(i),16*(i-1)))
      high=ior(high,ishft(self%state(i+4),16*(i-1)))
    end do
    rotation=int(ishft(self%state(8),-10));value=ishftc(ieor(high,low),-rotation,64)
  end function
  integer(int64) function pcg_uint32(self) result(value)
    class(pcg64_random_state), intent(inout) :: self
    integer(int64) :: bits
    call require(self%initialized,'PCG64 RNG is not seeded')
    if(self%has_uint32) then
      self%has_uint32=.false.;value=self%cached_uint32;return
    end if
    bits=self%raw_uint64();value=iand(bits,mask32)
    self%cached_uint32=ishft(bits,-32);self%has_uint32=.true.
  end function
  integer function pcg_index(self,maximum) result(value)
    class(pcg64_random_state), intent(inout) :: self
    integer, intent(in) :: maximum
    integer(int64) :: mask,bits
    integer :: shift
    call require(self%initialized,'PCG64 RNG is not seeded')
    call require(maximum>=0,'PCG64 maximum must be nonnegative')
    value=0;if(maximum==0) return
    mask=int(maximum,int64)
    do shift=0,4
      mask=ior(mask,ishft(mask,-2**shift))
    end do
    do
      bits=iand(self%raw_uint32(),mask)
      if(bits<=maximum) exit
    end do
    value=int(bits)
  end function
  subroutine pcg_shuffle(self,values)
    class(pcg64_random_state), intent(inout) :: self
    logical, intent(inout) :: values(:)
    integer :: i,j
    logical :: temporary
    call require(self%initialized,'PCG64 RNG is not seeded')
    do i=size(values),2,-1
      j=1+self%integer_index(i-1)
      temporary=values(j);values(j)=values(i);values(i)=temporary
    end do
  end subroutine
end module
