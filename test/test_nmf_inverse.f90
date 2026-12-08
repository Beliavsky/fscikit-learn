program test_nmf_inverse
 use sklearn_common,only:dp,require
 use sklearn_decomposition,only:nmf,mini_batch_nmf
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp),allocatable::h(:,:),expected(:),got(:)
 integer::u,c,cases,family,rank,scenario,k,p,n,i,groups=0,nans=0,infs=0
 integer,allocatable::dims(:)
 class(*),allocatable::model
 type(ieee_status_type)::saved
 logical::flags_before(size(ieee_all)),flags_after(size(ieee_all)),halt_before(size(ieee_all)),halt_after(size(ieee_all))
 character(512)::arg
 character(32)::second
 call get_command_argument(1,arg);call get_command_argument(2,second)
 if(len_trim(arg)==0)then
  call smoke();print *,'NMF inverse native passed';stop
 end if
 if(index(trim(arg),'memory')==1)then
  call memory(trim(arg),trim(second));stop
 end if
 if(index(trim(arg),'width')==1.or.trim(arg)=='unfitted')then
  call guard(trim(arg),trim(second));error stop 'NMF inverse guard accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
  read(u,*)family,rank,scenario,k,p
  if(allocated(dims))deallocate(dims)
  allocate(dims(merge(rank,2,rank<=15)));read(u,*)dims
  if(allocated(h))deallocate(h)
  allocate(h(k,p));read(u,*)h
  if(allocated(model))deallocate(model)
  if(family==0)then
   allocate(nmf::model)
  else
   allocate(mini_batch_nmf::model)
  end if
  select type(m=>model)
  type is(nmf);m%components_=h
  type is(mini_batch_nmf);m%components_=h
  end select
  call ieee_get_status(saved);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,halt_before)
  select type(m=>model)
  type is(nmf)
   select case(rank)
   case(1)
    block
     real(dp),allocatable::codes(:),result(:),before(:)
     allocate(codes(dims(1)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:0),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(2)
    block
     real(dp),allocatable::codes(:,:),result(:,:),before(:,:)
     allocate(codes(dims(1),dims(2)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:1),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(3)
    block
     real(dp),allocatable::codes(:,:,:),result(:,:,:),before(:,:,:)
     allocate(codes(dims(1),dims(2),dims(3)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:2),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(4)
    block
     real(dp),allocatable::codes(:,:,:,:),result(:,:,:,:),before(:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:3),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(5)
    block
     real(dp),allocatable::codes(:,:,:,:,:),result(:,:,:,:,:),before(:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:4),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(6)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:),result(:,:,:,:,:,:),before(:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:5),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(7)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:),result(:,:,:,:,:,:,:),before(:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:6),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(8)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:7),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(9)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:8),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(10)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:9),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(11)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:10),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(12)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11),dims(12)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:11),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(13)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11),dims(12),dims(13)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:12),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(14)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11),dims(12),dims(13),dims(14)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:13),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(15)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11),dims(12),dims(13),dims(14),dims(15)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:14),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(16)
    block
     type(csr_matrix)::codes,before
     real(dp),allocatable::result(:,:)
     read(u,*)n;codes%n_rows=dims(1);codes%n_cols=dims(2)
     allocate(codes%indptr(dims(1)+1),codes%indices(n),codes%data(n))
     read(u,*)codes%indptr;read(u,*)codes%indices;read(u,*)codes%data;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(1),p]),'sparse inverse output shape')
     call require(all(codes%indices==before%indices).and.all(codes%indptr==before%indptr),'sparse indices preserved')
     call require(all(transfer(codes%data,[0_int64],size(codes%data))==transfer(before%data,[0_int64],size(before%data))), &
       'sparse inverse values preserved')
    end block
   case(17)
    block
     type(csc_matrix)::codes,before
     real(dp),allocatable::result(:,:)
     read(u,*)n;codes%n_rows=dims(1);codes%n_cols=dims(2)
     allocate(codes%indptr(dims(2)+1),codes%indices(n),codes%data(n))
     read(u,*)codes%indptr;read(u,*)codes%indices;read(u,*)codes%data;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(1),p]),'sparse inverse output shape')
     call require(all(codes%indices==before%indices).and.all(codes%indptr==before%indptr),'sparse indices preserved')
     call require(all(transfer(codes%data,[0_int64],size(codes%data))==transfer(before%data,[0_int64],size(before%data))), &
       'sparse inverse values preserved')
    end block
   end select
  type is(mini_batch_nmf)
   select case(rank)
   case(1)
    block
     real(dp),allocatable::codes(:),result(:),before(:)
     allocate(codes(dims(1)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:0),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(2)
    block
     real(dp),allocatable::codes(:,:),result(:,:),before(:,:)
     allocate(codes(dims(1),dims(2)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:1),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(3)
    block
     real(dp),allocatable::codes(:,:,:),result(:,:,:),before(:,:,:)
     allocate(codes(dims(1),dims(2),dims(3)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:2),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(4)
    block
     real(dp),allocatable::codes(:,:,:,:),result(:,:,:,:),before(:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:3),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(5)
    block
     real(dp),allocatable::codes(:,:,:,:,:),result(:,:,:,:,:),before(:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:4),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(6)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:),result(:,:,:,:,:,:),before(:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:5),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(7)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:),result(:,:,:,:,:,:,:),before(:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:6),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(8)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:7),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(9)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:8),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(10)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:9),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(11)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:10),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(12)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11),dims(12)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:11),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(13)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11),dims(12),dims(13)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:12),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(14)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11),dims(12),dims(13),dims(14)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:13),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(15)
    block
     real(dp),allocatable::codes(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:),result(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:),before(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
     allocate(codes(dims(1),dims(2),dims(3),dims(4),dims(5),dims(6),dims(7),dims(8),dims(9),dims(10),dims(11),dims(12),dims(13),dims(14),dims(15)));read(u,*)codes;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(:14),p]),'inverse output shape')
     call require(all(transfer(codes,[0_int64],size(codes))==transfer(before,[0_int64],size(before))),'inverse input preserved')
    end block
   case(16)
    block
     type(csr_matrix)::codes,before
     real(dp),allocatable::result(:,:)
     read(u,*)n;codes%n_rows=dims(1);codes%n_cols=dims(2)
     allocate(codes%indptr(dims(1)+1),codes%indices(n),codes%data(n))
     read(u,*)codes%indptr;read(u,*)codes%indices;read(u,*)codes%data;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(1),p]),'sparse inverse output shape')
     call require(all(codes%indices==before%indices).and.all(codes%indptr==before%indptr),'sparse indices preserved')
     call require(all(transfer(codes%data,[0_int64],size(codes%data))==transfer(before%data,[0_int64],size(before%data))), &
       'sparse inverse values preserved')
    end block
   case(17)
    block
     type(csc_matrix)::codes,before
     real(dp),allocatable::result(:,:)
     read(u,*)n;codes%n_rows=dims(1);codes%n_cols=dims(2)
     allocate(codes%indptr(dims(2)+1),codes%indices(n),codes%data(n))
     read(u,*)codes%indptr;read(u,*)codes%indices;read(u,*)codes%data;before=codes
     result=m%inverse_transform(codes);got=reshape(result,[size(result)])
     call require(all(shape(result)==[dims(1),p]),'sparse inverse output shape')
     call require(all(codes%indices==before%indices).and.all(codes%indptr==before%indptr),'sparse indices preserved')
     call require(all(transfer(codes%data,[0_int64],size(codes%data))==transfer(before%data,[0_int64],size(before%data))), &
       'sparse inverse values preserved')
    end block
   end select
  end select
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,halt_after)
  call require(all(flags_before.eqv.flags_after).and.all(halt_before.eqv.halt_after),'inverse IEEE state restored')
  call ieee_set_status(saved)
  if(allocated(expected))deallocate(expected)
  allocate(expected(size(got)));read(u,*)expected
  call compare();groups=groups+1
 end do
 close(u);print *,'NMF inverse Source passed',cases,groups,nans,infs
contains
 subroutine compare()
  integer::j
  call require(all(ieee_is_nan(got).eqv.ieee_is_nan(expected)),'inverse NaN masks')
  do j=1,size(got)
   if(ieee_is_nan(expected(j)))then
    nans=nans+1;cycle
   end if
   if(.not.ieee_is_finite(expected(j)))then
    call require(.not.ieee_is_finite(got(j)).and..not.ieee_is_nan(got(j)),'inverse infinity mask')
    call require(ieee_is_negative(got(j)).eqv.ieee_is_negative(expected(j)),'inverse infinity sign');infs=infs+1
   else
    call require(ieee_is_finite(got(j)),'inverse finite mask')
    call require(abs(got(j)-expected(j))<=3e-12_dp*max(1._dp,abs(expected(j))),'inverse Source values')
   end if
  end do
 end subroutine
 subroutine smoke()
  type(nmf)::a
  type(mini_batch_nmf)::b
  real(dp),allocatable::x(:)
  a%components_=reshape([1._dp,2._dp,3._dp,4._dp],[2,2]);b%components_=a%components_
  x=a%inverse_transform([2._dp,3._dp]);call require(all(x==[8._dp,18._dp]),'NMF vector inverse')
  x=b%inverse_transform([2._dp,3._dp]);call require(all(x==[8._dp,18._dp]),'MiniBatchNMF vector inverse')
 end subroutine
 subroutine memory(action,family_arg)
  character(*),intent(in)::action,family_arg
  type(nmf)::a
  type(mini_batch_nmf)::b
  type(csr_matrix)::csr
  type(csc_matrix)::csc
  real(dp),allocatable::result(:,:)
  integer::f
  read(family_arg,*)f
  csr%n_rows=100000;csr%n_cols=1000;allocate(csr%indptr(100001));csr%indptr=3
  csr%indptr(1)=1;csr%indptr(2)=2;csr%indices=[1,1000];csr%data=[3._dp,7._dp]
  csc%n_rows=100000;csc%n_cols=1000;allocate(csc%indptr(1001));csc%indptr=2
  csc%indptr(1)=1;csc%indptr(1001)=3;csc%indices=[1,2];csc%data=csr%data
  if(f==0)then
   allocate(a%components_(1000,2));a%components_=1
   if(action=='memory_csr')then
    result=a%inverse_transform(csr)
   else
    result=a%inverse_transform(csc)
   end if
  else
   allocate(b%components_(1000,2));b%components_=1
   if(action=='memory_csr')then
    result=b%inverse_transform(csr)
   else
    result=b%inverse_transform(csc)
   end if
  end if
  call require(all(shape(result)==[100000,2]),'wide inverse shape')
  call require(all(result(1,:)==3).and.all(result(2,:)==7).and.all(result(3:,:)==0),'wide inverse values')
  print *,'NMF inverse sparse memory passed',sum(result)
 end subroutine
 subroutine guard(action,family_arg)
  character(*),intent(in)::action,family_arg
  integer::f
  type(nmf)::a
  type(mini_batch_nmf)::b
  type(csr_matrix)::csr
  type(csc_matrix)::csc
  real(dp),allocatable::result(:,:)
  real(dp)::codes(2,2)
  read(family_arg,*)f;codes=1
  csr%n_rows=2;csr%n_cols=2;csr%indptr=[1,2,3];csr%indices=[1,2];csr%data=[1._dp,1._dp]
  csc%n_rows=2;csc%n_cols=2;csc%indptr=csr%indptr;csc%indices=csr%indices;csc%data=csr%data
  if(action/='unfitted')then
   allocate(a%components_(3,5),b%components_(3,5));a%components_=1;b%components_=1
  end if
  if(f==0)then
   select case(action)
   case('width_csr');result=a%inverse_transform(csr)
   case('width_csc');result=a%inverse_transform(csc)
   case default;result=a%inverse_transform(codes)
   end select
  else
   select case(action)
   case('width_csr');result=b%inverse_transform(csr)
   case('width_csc');result=b%inverse_transform(csc)
   case default;result=b%inverse_transform(codes)
   end select
  end if
 end subroutine
end program
