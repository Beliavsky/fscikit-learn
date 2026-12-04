program reference_rand_scores_driver
 use sklearn_common,only:dp,require
 use sklearn_rand_scores,only:rand_score,adjusted_rand_score
 use sklearn_cluster_metrics_core,only:encode_labels
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 character(2048)::input,output
 integer::u,v,n,m,ka,kb,i
 integer,allocatable::y(:),p(:),ca(:),cb(:)
 class(*),allocatable::a(:),b(:)
 real(dp)::scores(2)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  n=1000000;allocate(y(n),p(n))
  y=[(i,i=1,n)];p=-y
  call require(rand_score(y,p)==1.and.adjusted_rand_score(y,p)==1,'large singleton partitions')
  do i=1,n
   y(i)=mod(i,2);p(i)=mod(i/2,2)
  end do
  call require(abs(adjusted_rand_score(y,p)+1._dp/(n-2))<1.e-20_dp,'million-row wide pair products')
  print *,'Million-row Rand indices; eight-terabyte contingency avoided: PASS'
  stop
 end if
 call get_command_argument(2,output);open(newunit=u,file=trim(input),status='old')
 read(u,*)n,m,ka,kb;allocate(y(n),p(m));read(u,*)y;read(u,*)p;close(u)
 call typed(y,ka,a);call typed(p,kb,b)
 if(ka==20)then
  scores(1)=rand_score(reshape(y,[n,1]),p)
 else if(ka==21)then
  scores(1)=adjusted_rand_score(y,reshape(p,[m,1]))
 else if(ka==22)then
  scores(1)=rand_score(1,p)
 end if
 if(ka<=6.and.kb<=6)then
  allocate(ca(n),cb(m))
  if(n>0)ca=encode_labels(a(:n),n)
  if(m>0)cb=encode_labels(b(:m),m)
 end if
 call ieee_set_flag(ieee_all,.false.)
 if(mod(ka+kb,2)==1)call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 scores=[rand_score(a(:n),b(:m)),adjusted_rand_score(a(:n),b(:m))]
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'Rand scores IEEE state')
 if(allocated(ca))then
  if(n>0)call require(all(ca==encode_labels(a(:n),n)),'Rand true labels preserved')
  if(m>0)call require(all(cb==encode_labels(b(:m),m)),'Rand predicted labels preserved')
 end if
 open(newunit=v,file=trim(output),status='replace');write(v,'(2es26.17e3)')scores;close(v)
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
