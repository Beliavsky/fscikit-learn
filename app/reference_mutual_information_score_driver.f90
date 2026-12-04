program reference_mutual_information_score_driver
 use sklearn_common,only:dp,require
 use sklearn_mutual_information_score,only:mutual_info_score
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 character(2048)::input,output
 integer::u,v,mode,n,m,ka,kb,i,j,k
 integer,allocatable::y(:),p(:),pointers(:),indices(:)
 integer(int64),allocatable::counts(:,:)
 real(dp),allocatable::dense(:,:),data(:)
 class(*),allocatable::a(:),b(:),table(:,:)
 type(csr_matrix)::sparse,before
 real(dp)::score
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  n=1000000;allocate(y(n));y=[(i,i=1,n)]
  call require(abs(mutual_info_score(y,y)-log(real(n,dp)))<3.e-12_dp,'million-row singleton MI')
  sparse=csr_from_arrays(2,1000000000,[1,2,3],[1,1000000000],[2._dp,2._dp])
  call require(abs(mutual_info_score(contingency=sparse)-log(2._dp))<1.e-15_dp,'billion-column compact MI')
  print *,'Million-row/billion-column MI; eight-terabyte contingency avoided: PASS'
  stop
 end if
 call get_command_argument(2,output);open(newunit=u,file=trim(input),status='old')
 read(u,*)mode,n,m,ka,kb
 if(mode==0)then
  allocate(y(n),p(m));read(u,*)y;read(u,*)p
  call typed(y,ka,a);call typed(p,kb,b)
 else if(mode==1)then
  if(ka==1)then
   allocate(counts(n,m))
   do i=1,n
    read(u,*)counts(i,:)
   end do
   allocate(integer(int64)::table(n,m));table=counts
  else
   allocate(dense(n,m))
   do i=1,n
    read(u,*)dense(i,:)
   end do
   select case(ka)
   case(2);allocate(real(real32)::table(n,m));table=real(dense,real32)
   case(3);allocate(logical::table(n,m));table=dense/=0
   case(4);allocate(integer::table(n,m));table=int(dense)
   case(5);allocate(complex(dp)::table(n,m));table=cmplx(dense,0,dp)
   case default;allocate(real(dp)::table(n,m));table=dense
   end select
  end if
 else if(mode==2)then
  allocate(pointers(n+1),indices(kb),data(kb));read(u,*)pointers;read(u,*)indices;read(u,*)data
  sparse=csr_from_arrays(n,m,pointers,indices,data);before=sparse
 end if
 close(u)
 call ieee_set_flag(ieee_all,.false.)
 if(mod(mode+ka,2)==1)call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 select case(mode)
 case(0)
  if(ka==20)then
   score=mutual_info_score(reshape(y,[n,1]),p)
  else if(ka==21)then
   score=mutual_info_score(y,reshape(p,[m,1]))
  else if(ka==22)then
   score=mutual_info_score(1,p)
  else
   score=mutual_info_score(a(:n),b(:m))
  end if
 case(1)
  ! Invalid/unequal labels are ignored when contingency is supplied.
  score=mutual_info_score([1,2,3],reshape([7,8],[1,2]),contingency=table)
 case(2);score=mutual_info_score(contingency=sparse)
 case(3);score=mutual_info_score()
 case(4);score=mutual_info_score(contingency=[1,2])
 case(5);score=mutual_info_score(contingency=1)
 case(6);score=mutual_info_score(1,[1],contingency=reshape([1,0,0,1],[2,2]))
 end select
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'MI score IEEE state')
 if(mode==2)then
  call require(all(sparse%indptr==before%indptr).and.all(sparse%indices==before%indices),'MI CSR structure preserved')
  call require(all(transfer(sparse%data,[0_int64],size(data))==transfer(before%data,[0_int64],size(data))), &
   'MI CSR values preserved')
 end if
 open(newunit=v,file=trim(output),status='replace');write(v,'(es26.17e3)')score;close(v)
contains
 subroutine typed(values,kind_,labels)
  integer,intent(in)::values(:),kind_
  class(*),allocatable,intent(out)::labels(:)
  type(feature_string),allocatable::strings(:)
  character(40),allocatable::chars(:)
  real(dp),allocatable::bad(:)
  integer::i
  if(size(values)==0)then
   ! Explicit type allocation avoids GCC's empty polymorphic SOURCE descriptor.
   select case(kind_)
   case(1);allocate(integer(int64)::labels(0))
   case(2,7:9);allocate(real(dp)::labels(0))
   case(3);allocate(real(real32)::labels(0))
   case(4);allocate(logical::labels(0))
   case(5);allocate(character(40)::labels(0))
   case(6);allocate(feature_string::labels(1))
   case(10);allocate(complex(dp)::labels(0))
   case default;allocate(integer::labels(0))
   end select
   return
  end if
  select case(kind_)
  case(1);allocate(labels,source=huge(1_int64)-1000000000_int64+int(values,int64))
  case(2);allocate(labels,source=real(values,dp)*.5_dp+3.25_dp)
  case(3);allocate(labels,source=real(values,real32)*.5_real32)
  case(4);allocate(labels,source=values/=0)
  case(5)
   allocate(chars(size(values)))
   do i=1,size(values)
    write(chars(i),'(a,i0)')'cluster',values(i)
   end do
   allocate(labels,source=chars)
  case(6)
   allocate(strings(size(values)))
   do i=1,size(values)
    strings(i)%text=repeat('a',1+mod(abs(values(i)),4))
   end do
   allocate(labels,source=strings)
  case(7:9)
   bad=real(values,dp)
   if(size(bad)>0)then
    select case(kind_)
    case(7);bad(1)=ieee_value(0._dp,ieee_quiet_nan)
    case(8);bad(1)=ieee_value(0._dp,ieee_positive_inf)
    case(9);bad(1)=ieee_value(0._dp,ieee_negative_inf)
    end select
   end if
   allocate(labels,source=bad)
  case(10);allocate(labels,source=cmplx(values,0,dp))
  case default;allocate(labels,source=values)
  end select
 end subroutine
end program
