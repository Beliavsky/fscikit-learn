! MurmurHash3 x86_32 (Austin Appleby, public domain), with sklearn signed output.
! Native uint32 arithmetic avoids undefined signed overflow; see THIRD_PARTY_NOTICES.md.
module sklearn_murmurhash
  use sklearn_common, only: require
  use, intrinsic :: iso_fortran_env, only: int8,int16,int32,int64
  implicit none
  private
  integer(int64), parameter :: mask32=4294967295_int64,mask16=65535_int64
  public :: murmurhash3_32
  interface murmurhash3_32
    module procedure hash_text,hash_i32,hash_i64,hash_logical
    module procedure hash_rank1
    module procedure hash_rank2
    module procedure hash_rank3
    module procedure hash_rank4
    module procedure hash_rank5
    module procedure hash_rank6
    module procedure hash_rank7
    module procedure hash_rank8
    module procedure hash_rank9
    module procedure hash_rank10
    module procedure hash_rank11
    module procedure hash_rank12
    module procedure hash_rank13
    module procedure hash_rank14
    module procedure hash_rank15
  end interface
contains
  integer(int64) function multiply32(a,b) result(c)
    integer(int64), intent(in) :: a,b
    c=iand(iand(a,mask16)*iand(b,mask16)+ishft(iand(ishft(a,-16)*iand(b,mask16)+ &
      iand(a,mask16)*ishft(b,-16),mask16),16),mask32)
  end function
  integer(int64) function rotate32(a,b) result(c)
    integer(int64), intent(in) :: a
    integer, intent(in) :: b
    c=iand(ior(ishft(a,b),ishft(a,b-32)),mask32)
  end function
  integer(int64) function hash_text_signed(key,seed) result(hash)
    character(*), intent(in) :: key
    integer(int64), optional, intent(in) :: seed
    integer(int64) :: h,k
    integer :: i,j,n,last
    h=0
    if(present(seed)) then
      call require(seed>=0.and.seed<=mask32,'MurmurHash seed must fit uint32')
      h=seed
    end if
    n=len(key);last=n-mod(n,4)
    do i=1,last,4
      k=0
      do j=0,3
        k=ior(k,ishft(int(iachar(key(i+j:i+j)),int64),8*j))
      end do
      k=multiply32(k,3432918353_int64);k=rotate32(k,15);k=multiply32(k,461845907_int64)
      h=ieor(h,k);h=rotate32(h,13);h=iand(5*h+3864292196_int64,mask32)
    end do
    k=0
    do j=0,n-last-1
      k=ior(k,ishft(int(iachar(key(last+j+1:last+j+1)),int64),8*j))
    end do
    if(n>last) then
      k=multiply32(k,3432918353_int64);k=rotate32(k,15);k=multiply32(k,461845907_int64);h=ieor(h,k)
    end if
    h=ieor(h,int(n,int64));h=ieor(h,ishft(h,-16));h=multiply32(h,2246822507_int64)
    h=ieor(h,ishft(h,-13));h=multiply32(h,3266489909_int64);h=ieor(h,ishft(h,-16))
    hash=h
    if(h>=2147483648_int64) hash=h-4294967296_int64
  end function
  integer(int64) function hash_seed(seed)result(value)
    class(*),optional,intent(in)::seed
    value=0
    if(.not.present(seed))return
    select type(seed)
    type is(integer(int8));value=int(seed,int64)
    type is(integer(int16));value=int(seed,int64)
    type is(integer(int32));value=int(seed,int64)
    type is(integer(int64));value=seed
    type is(logical);value=merge(1_int64,0_int64,seed)
    class default;call require(.false.,'MurmurHash seed must be an integer')
    end select
    call require(value>=0.and.value<=mask32,'MurmurHash seed must fit uint32')
  end function
  integer(int64) function hash_result(signed,positive)result(value)
    integer(int64),intent(in)::signed
    logical,optional,intent(in)::positive
    value=signed
    if(present(positive))then
      if(positive.and.value<0)value=value+4294967296_int64
    end if
  end function
  integer(int64) function hash_text(key,seed,positive)result(hash)
    character(*),intent(in)::key
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    hash=hash_result(hash_text_signed(key,hash_seed(seed)),positive)
  end function
  integer(int64) function hash_word(key,seed,positive)result(hash)
    integer(int32),intent(in)::key
    integer(int64),intent(in)::seed
    logical,optional,intent(in)::positive
    character(4)::bytes
    integer(int64)::word
    integer::j
    word=iand(int(key,int64),mask32)
    do j=0,3
      bytes(j+1:j+1)=achar(int(ibits(word,8*j,8)))
    end do
    hash=hash_result(hash_text_signed(bytes,seed),positive)
  end function
  integer(int64) function hash_i32(key,seed,positive)result(hash)
    integer(int32),intent(in)::key
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    hash=hash_word(key,hash_seed(seed),positive)
  end function
  integer(int64) function hash_i64(key,seed,positive)result(hash)
    integer(int64),intent(in)::key
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64)::state
    state=hash_seed(seed)
    call require(key>=-2147483648_int64.and.key<=2147483647_int64,'MurmurHash integer key must fit int32')
    hash=hash_word(int(key,int32),state,positive)
  end function
  integer(int64) function hash_logical(key,seed,positive)result(hash)
    logical,intent(in)::key
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    hash=hash_word(merge(1_int32,0_int32,key),hash_seed(seed),positive)
  end function
  function hash_rank1(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:)
    integer(int64)::state
    integer::i
    state=hash_seed(seed);allocate(hash(size(key)))
    do i=1,size(key)
      hash(i)=hash_word(key(i),state,positive)
    end do
  end function
  function hash_rank2(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank3(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank4(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank5(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank6(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank7(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank8(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank9(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank10(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank11(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank12(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:,:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:,:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank13(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:,:,:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:,:,:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank14(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
  function hash_rank15(key,seed,positive)result(hash)
    integer(int32),intent(in)::key(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    class(*),optional,intent(in)::seed
    logical,optional,intent(in)::positive
    integer(int64),allocatable::hash(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    hash=reshape(hash_rank1(reshape(key,[size(key)]),seed,positive),shape(key))
  end function
end module
