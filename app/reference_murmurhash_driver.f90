program reference_murmurhash_driver
 use sklearn,only:murmurhash3_32
 use sklearn_common,only:require
 use,intrinsic::iso_fortran_env,only:int32,int64
 use,intrinsic::ieee_exceptions
 implicit none
 integer(int32),allocatable::keys(:)
 integer(int64),allocatable::values(:),before(:)
 integer(int64)::seed,key,word
 integer::mode,positive,r,nd(15),n,i,u,v,byte,ncases,c
 character(2048)::input,output
 character(:),allocatable::text
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 integer(int32),allocatable::a1(:)
 integer(int64),allocatable::h1(:)
 integer(int32),allocatable::a2(:,:)
 integer(int64),allocatable::h2(:,:)
 integer(int32),allocatable::a3(:,:,:)
 integer(int64),allocatable::h3(:,:,:)
 integer(int32),allocatable::a4(:,:,:,:)
 integer(int64),allocatable::h4(:,:,:,:)
 integer(int32),allocatable::a5(:,:,:,:,:)
 integer(int64),allocatable::h5(:,:,:,:,:)
 integer(int32),allocatable::a6(:,:,:,:,:,:)
 integer(int64),allocatable::h6(:,:,:,:,:,:)
 integer(int32),allocatable::a7(:,:,:,:,:,:,:)
 integer(int64),allocatable::h7(:,:,:,:,:,:,:)
 integer(int32),allocatable::a8(:,:,:,:,:,:,:,:)
 integer(int64),allocatable::h8(:,:,:,:,:,:,:,:)
 integer(int32),allocatable::a9(:,:,:,:,:,:,:,:,:)
 integer(int64),allocatable::h9(:,:,:,:,:,:,:,:,:)
 integer(int32),allocatable::a10(:,:,:,:,:,:,:,:,:,:)
 integer(int64),allocatable::h10(:,:,:,:,:,:,:,:,:,:)
 integer(int32),allocatable::a11(:,:,:,:,:,:,:,:,:,:,:)
 integer(int64),allocatable::h11(:,:,:,:,:,:,:,:,:,:,:)
 integer(int32),allocatable::a12(:,:,:,:,:,:,:,:,:,:,:,:)
 integer(int64),allocatable::h12(:,:,:,:,:,:,:,:,:,:,:,:)
 integer(int32),allocatable::a13(:,:,:,:,:,:,:,:,:,:,:,:,:)
 integer(int64),allocatable::h13(:,:,:,:,:,:,:,:,:,:,:,:,:)
 integer(int32),allocatable::a14(:,:,:,:,:,:,:,:,:,:,:,:,:,:)
 integer(int64),allocatable::h14(:,:,:,:,:,:,:,:,:,:,:,:,:,:)
 integer(int32),allocatable::a15(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
 integer(int64),allocatable::h15(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  allocate(keys(1000000))
  do i=1,size(keys)
   keys(i)=int(i-500001,int32)
  end do
  values=murmurhash3_32(keys)
  write(*,*)'signed_sum',sum(values)
  a2=reshape(keys,[1000,1000]);h2=murmurhash3_32(a2,positive=.true.)
  write(*,*)'unsigned_sum',sum(h2)
  call require(all(h2>=0.and.h2<=4294967295_int64),'unsigned matrix hash range')
  print *,'Million-key vector and matrix MurmurHash workspace: PASS'
  stop
 end if
 call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');read(u,*)ncases
 open(newunit=v,file=trim(output),status='replace')
 do c=1,ncases
 read(u,*)mode,seed,positive,r
 call ieee_set_flag(ieee_all,.false.)
 if(mod(c,2)==1)call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 select case(mode)
 case(0)
  read(u,*)n;allocate(character(n)::text)
  do i=1,n
   read(u,*)byte;text(i:i)=achar(byte)
  end do
  values=[murmurhash3_32(text,seed,positive==1)];r=0
 case(1,3,4)
  read(u,*)key
  if(mode==1)then
   values=[murmurhash3_32(key,seed,positive==1)]
  else if(mode==3)then
   values=[murmurhash3_32(key/=0,seed,positive==1)]
  else
   call require(key>=-2147483648_int64.and.key<=2147483647_int64,'MurmurHash integer key must fit int32')
   values=[murmurhash3_32(int(key,int32),seed,positive==1)]
  end if
  r=0
 case(2,5)
  call require(r>=1.and.r<=15,'hash array rank must be in 1..15')
  read(u,*)nd(:r);call require(all(nd(:r)>=0),'negative hash array extent')
  word=product(int(nd(:r),int64));call require(word<=1000000,'reference hash array is too large')
  n=int(word);allocate(keys(n));if(n>0)read(u,*)keys
  select case(r)
  case(1)
   if(mode==5)then
    allocate(a1(2*nd(1)));a1=-999
    a1(::2)=reshape(keys,[nd(1)])
    before=int(reshape(a1,[size(a1)]),int64)
    h1=murmurhash3_32(a1(::2),seed,positive==1)
   else
    a1=reshape(keys,[nd(1)]);before=int(reshape(a1,[size(a1)]),int64)
    h1=murmurhash3_32(a1,seed,positive==1)
   end if
   call require(all(int(reshape(a1,[size(a1)]),int64)==before),'hash array input changed')
   call require(all(shape(h1)==nd(:r)),'hash array result shape changed')
   values=reshape(h1,[size(h1)])
  case(2)
   if(mode==5)then
    allocate(a2(2*nd(1),nd(2)));a2=-999
    a2(::2,:)=reshape(keys,[nd(1),nd(2)])
    before=int(reshape(a2,[size(a2)]),int64)
    h2=murmurhash3_32(a2(::2,:),seed,positive==1)
   else
    a2=reshape(keys,[nd(1),nd(2)]);before=int(reshape(a2,[size(a2)]),int64)
    h2=murmurhash3_32(a2,seed,positive==1)
   end if
   call require(all(int(reshape(a2,[size(a2)]),int64)==before),'hash array input changed')
   call require(all(shape(h2)==nd(:r)),'hash array result shape changed')
   values=reshape(h2,[size(h2)])
  case(3)
   if(mode==5)then
    allocate(a3(2*nd(1),nd(2),nd(3)));a3=-999
    a3(::2,:,:)=reshape(keys,[nd(1),nd(2),nd(3)])
    before=int(reshape(a3,[size(a3)]),int64)
    h3=murmurhash3_32(a3(::2,:,:),seed,positive==1)
   else
    a3=reshape(keys,[nd(1),nd(2),nd(3)]);before=int(reshape(a3,[size(a3)]),int64)
    h3=murmurhash3_32(a3,seed,positive==1)
   end if
   call require(all(int(reshape(a3,[size(a3)]),int64)==before),'hash array input changed')
   call require(all(shape(h3)==nd(:r)),'hash array result shape changed')
   values=reshape(h3,[size(h3)])
  case(4)
   if(mode==5)then
    allocate(a4(2*nd(1),nd(2),nd(3),nd(4)));a4=-999
    a4(::2,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4)])
    before=int(reshape(a4,[size(a4)]),int64)
    h4=murmurhash3_32(a4(::2,:,:,:),seed,positive==1)
   else
    a4=reshape(keys,[nd(1),nd(2),nd(3),nd(4)]);before=int(reshape(a4,[size(a4)]),int64)
    h4=murmurhash3_32(a4,seed,positive==1)
   end if
   call require(all(int(reshape(a4,[size(a4)]),int64)==before),'hash array input changed')
   call require(all(shape(h4)==nd(:r)),'hash array result shape changed')
   values=reshape(h4,[size(h4)])
  case(5)
   if(mode==5)then
    allocate(a5(2*nd(1),nd(2),nd(3),nd(4),nd(5)));a5=-999
    a5(::2,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5)])
    before=int(reshape(a5,[size(a5)]),int64)
    h5=murmurhash3_32(a5(::2,:,:,:,:),seed,positive==1)
   else
    a5=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5)]);before=int(reshape(a5,[size(a5)]),int64)
    h5=murmurhash3_32(a5,seed,positive==1)
   end if
   call require(all(int(reshape(a5,[size(a5)]),int64)==before),'hash array input changed')
   call require(all(shape(h5)==nd(:r)),'hash array result shape changed')
   values=reshape(h5,[size(h5)])
  case(6)
   if(mode==5)then
    allocate(a6(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6)));a6=-999
    a6(::2,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6)])
    before=int(reshape(a6,[size(a6)]),int64)
    h6=murmurhash3_32(a6(::2,:,:,:,:,:),seed,positive==1)
   else
    a6=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6)]);before=int(reshape(a6,[size(a6)]),int64)
    h6=murmurhash3_32(a6,seed,positive==1)
   end if
   call require(all(int(reshape(a6,[size(a6)]),int64)==before),'hash array input changed')
   call require(all(shape(h6)==nd(:r)),'hash array result shape changed')
   values=reshape(h6,[size(h6)])
  case(7)
   if(mode==5)then
    allocate(a7(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7)));a7=-999
    a7(::2,:,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7)])
    before=int(reshape(a7,[size(a7)]),int64)
    h7=murmurhash3_32(a7(::2,:,:,:,:,:,:),seed,positive==1)
   else
    a7=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7)]);before=int(reshape(a7,[size(a7)]),int64)
    h7=murmurhash3_32(a7,seed,positive==1)
   end if
   call require(all(int(reshape(a7,[size(a7)]),int64)==before),'hash array input changed')
   call require(all(shape(h7)==nd(:r)),'hash array result shape changed')
   values=reshape(h7,[size(h7)])
  case(8)
   if(mode==5)then
    allocate(a8(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8)));a8=-999
    a8(::2,:,:,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8)])
    before=int(reshape(a8,[size(a8)]),int64)
    h8=murmurhash3_32(a8(::2,:,:,:,:,:,:,:),seed,positive==1)
   else
    a8=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8)]);before=int(reshape(a8,[size(a8)]),int64)
    h8=murmurhash3_32(a8,seed,positive==1)
   end if
   call require(all(int(reshape(a8,[size(a8)]),int64)==before),'hash array input changed')
   call require(all(shape(h8)==nd(:r)),'hash array result shape changed')
   values=reshape(h8,[size(h8)])
  case(9)
   if(mode==5)then
    allocate(a9(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9)));a9=-999
    a9(::2,:,:,:,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9)])
    before=int(reshape(a9,[size(a9)]),int64)
    h9=murmurhash3_32(a9(::2,:,:,:,:,:,:,:,:),seed,positive==1)
   else
    a9=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9)]);before=int(reshape(a9,[size(a9)]),int64)
    h9=murmurhash3_32(a9,seed,positive==1)
   end if
   call require(all(int(reshape(a9,[size(a9)]),int64)==before),'hash array input changed')
   call require(all(shape(h9)==nd(:r)),'hash array result shape changed')
   values=reshape(h9,[size(h9)])
  case(10)
   if(mode==5)then
    allocate(a10(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10)));a10=-999
    a10(::2,:,:,:,:,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10)])
    before=int(reshape(a10,[size(a10)]),int64)
    h10=murmurhash3_32(a10(::2,:,:,:,:,:,:,:,:,:),seed,positive==1)
   else
    a10=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10)]);before=int(reshape(a10,[size(a10)]),int64)
    h10=murmurhash3_32(a10,seed,positive==1)
   end if
   call require(all(int(reshape(a10,[size(a10)]),int64)==before),'hash array input changed')
   call require(all(shape(h10)==nd(:r)),'hash array result shape changed')
   values=reshape(h10,[size(h10)])
  case(11)
   if(mode==5)then
    allocate(a11(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11)));a11=-999
    a11(::2,:,:,:,:,:,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11)])
    before=int(reshape(a11,[size(a11)]),int64)
    h11=murmurhash3_32(a11(::2,:,:,:,:,:,:,:,:,:,:),seed,positive==1)
   else
    a11=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11)]);before=int(reshape(a11,[size(a11)]),int64)
    h11=murmurhash3_32(a11,seed,positive==1)
   end if
   call require(all(int(reshape(a11,[size(a11)]),int64)==before),'hash array input changed')
   call require(all(shape(h11)==nd(:r)),'hash array result shape changed')
   values=reshape(h11,[size(h11)])
  case(12)
   if(mode==5)then
    allocate(a12(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12)));a12=-999
    a12(::2,:,:,:,:,:,:,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12)])
    before=int(reshape(a12,[size(a12)]),int64)
    h12=murmurhash3_32(a12(::2,:,:,:,:,:,:,:,:,:,:,:),seed,positive==1)
   else
    a12=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12)]);before=int(reshape(a12,[size(a12)]),int64)
    h12=murmurhash3_32(a12,seed,positive==1)
   end if
   call require(all(int(reshape(a12,[size(a12)]),int64)==before),'hash array input changed')
   call require(all(shape(h12)==nd(:r)),'hash array result shape changed')
   values=reshape(h12,[size(h12)])
  case(13)
   if(mode==5)then
    allocate(a13(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12),nd(13)));a13=-999
    a13(::2,:,:,:,:,:,:,:,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12),nd(13)])
    before=int(reshape(a13,[size(a13)]),int64)
    h13=murmurhash3_32(a13(::2,:,:,:,:,:,:,:,:,:,:,:,:),seed,positive==1)
   else
    a13=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12),nd(13)]);before=int(reshape(a13,[size(a13)]),int64)
    h13=murmurhash3_32(a13,seed,positive==1)
   end if
   call require(all(int(reshape(a13,[size(a13)]),int64)==before),'hash array input changed')
   call require(all(shape(h13)==nd(:r)),'hash array result shape changed')
   values=reshape(h13,[size(h13)])
  case(14)
   if(mode==5)then
    allocate(a14(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12),nd(13),nd(14)));a14=-999
    a14(::2,:,:,:,:,:,:,:,:,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12),nd(13),nd(14)])
    before=int(reshape(a14,[size(a14)]),int64)
    h14=murmurhash3_32(a14(::2,:,:,:,:,:,:,:,:,:,:,:,:,:),seed,positive==1)
   else
    a14=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12),nd(13),nd(14)]);before=int(reshape(a14,[size(a14)]),int64)
    h14=murmurhash3_32(a14,seed,positive==1)
   end if
   call require(all(int(reshape(a14,[size(a14)]),int64)==before),'hash array input changed')
   call require(all(shape(h14)==nd(:r)),'hash array result shape changed')
   values=reshape(h14,[size(h14)])
  case(15)
   if(mode==5)then
    allocate(a15(2*nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12),nd(13),nd(14),nd(15)));a15=-999
    a15(::2,:,:,:,:,:,:,:,:,:,:,:,:,:,:)=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12),nd(13),nd(14),nd(15)])
    before=int(reshape(a15,[size(a15)]),int64)
    h15=murmurhash3_32(a15(::2,:,:,:,:,:,:,:,:,:,:,:,:,:,:),seed,positive==1)
   else
    a15=reshape(keys,[nd(1),nd(2),nd(3),nd(4),nd(5),nd(6),nd(7),nd(8),nd(9),nd(10),nd(11),nd(12),nd(13),nd(14),nd(15)]);before=int(reshape(a15,[size(a15)]),int64)
    h15=murmurhash3_32(a15,seed,positive==1)
   end if
   call require(all(int(reshape(a15,[size(a15)]),int64)==before),'hash array input changed')
   call require(all(shape(h15)==nd(:r)),'hash array result shape changed')
   values=reshape(h15,[size(h15)])
  end select
 end select
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'MurmurHash IEEE state')
 write(v,*)'BEGIN',c
 write(v,*)r
 if(r>0)write(v,*)nd(:r)
 write(v,*)values
 write(v,*)'END'
 if(allocated(keys))deallocate(keys)
 if(allocated(values))deallocate(values)
 if(allocated(before))deallocate(before)
 if(allocated(text))deallocate(text)
 if(allocated(a1))deallocate(a1)
 if(allocated(a2))deallocate(a2)
 if(allocated(a3))deallocate(a3)
 if(allocated(a4))deallocate(a4)
 if(allocated(a5))deallocate(a5)
 if(allocated(a6))deallocate(a6)
 if(allocated(a7))deallocate(a7)
 if(allocated(a8))deallocate(a8)
 if(allocated(a9))deallocate(a9)
 if(allocated(a10))deallocate(a10)
 if(allocated(a11))deallocate(a11)
 if(allocated(a12))deallocate(a12)
 if(allocated(a13))deallocate(a13)
 if(allocated(a14))deallocate(a14)
 if(allocated(a15))deallocate(a15)
 if(allocated(h1))deallocate(h1)
 if(allocated(h2))deallocate(h2)
 if(allocated(h3))deallocate(h3)
 if(allocated(h4))deallocate(h4)
 if(allocated(h5))deallocate(h5)
 if(allocated(h6))deallocate(h6)
 if(allocated(h7))deallocate(h7)
 if(allocated(h8))deallocate(h8)
 if(allocated(h9))deallocate(h9)
 if(allocated(h10))deallocate(h10)
 if(allocated(h11))deallocate(h11)
 if(allocated(h12))deallocate(h12)
 if(allocated(h13))deallocate(h13)
 if(allocated(h14))deallocate(h14)
 if(allocated(h15))deallocate(h15)
 end do
 close(u);close(v)
end program
