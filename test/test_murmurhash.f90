program test_murmurhash
 use sklearn,only:murmurhash3_32
 use sklearn_common,only:require
 use,intrinsic::iso_fortran_env,only:int8,int16,int32,int64
 use,intrinsic::ieee_exceptions
 implicit none
 integer(int32)::keys(2,3),empty(0)
 integer(int64),allocatable::hashes(:,:),wide(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
 integer(int32)::high_rank(2,1,1,1,1,1,1,1,1,1,1,1,1,1,1)
 integer(int64)::value
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 character(40)::guard
 call get_command_argument(1,guard)
 if(len_trim(guard)>0)then
  select case(trim(guard))
  case('negative_seed');value=murmurhash3_32('a',seed=-1)
  case('large_seed');value=murmurhash3_32('a',seed=4294967296_int64)
  case('real_seed');value=murmurhash3_32('a',seed=1.5)
  case('key_low');value=murmurhash3_32(-2147483649_int64)
  case('key_high');value=murmurhash3_32(2147483648_int64)
  case('empty_bad_seed');value=sum(murmurhash3_32(empty,seed=-1))
  end select
  error stop 'MurmurHash guard did not reject input'
 end if
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 call require(murmurhash3_32('Hello World!',seed=42)==3565178_int64,'Source text and default-integer seed')
 call require(murmurhash3_32('foo',positive=.true.)==4138058784_int64,'unsigned hash retains high bit')
 call require(murmurhash3_32(2009592756_int64,positive=.true.)==4294967295_int64,'full unsigned output maximum')
 call require(murmurhash3_32(0_int32)==593689054_int64,'Source zero integer key')
 call require(murmurhash3_32(1_int32)==-68075478_int64,'Source one integer key')
 call require(murmurhash3_32(-1_int64)==1982413648_int64,'bounded int64 scalar represents Python int')
 call require(murmurhash3_32(.true.)==murmurhash3_32(1),'Source bool key is integer one')
 call require(murmurhash3_32('x',seed=.true.)==murmurhash3_32('x',seed=1_int8),'boolean and small integer seeds')
 call require(murmurhash3_32('x',seed=42_int16)==murmurhash3_32('x',seed=42_int64),'seed kinds agree')
 keys=reshape([0_int32,1_int32,-1_int32,-2147483647_int32-1_int32,2147483647_int32,42_int32],[2,3])
 hashes=murmurhash3_32(keys)
 call require(all(shape(hashes)==shape(keys)),'hash preserves matrix shape')
 call require(all(hashes(:,1)==[593689054_int64,-68075478_int64]),'matrix elements match scalar hashes')
 call require(all(murmurhash3_32(keys(::2,:),positive=.true.)>=0),'strided integer matrix supports unsigned output')
 call require(size(murmurhash3_32(empty))==0,'empty integer arrays are accepted')
 high_rank=0;high_rank(2,1,1,1,1,1,1,1,1,1,1,1,1,1,1)=-1
 wide=murmurhash3_32(high_rank)
 call require(all(reshape(wide,[2])==[593689054_int64,1982413648_int64]),'rank-fifteen integer arrays')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'hashing preserves IEEE state')
 print *,'MurmurHash text, integer/bool keys, seed kinds, unsigned results and ranked arrays: PASS'
end program
