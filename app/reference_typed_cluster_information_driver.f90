program reference_typed_cluster_information_driver
 use sklearn_common,only:dp,require
 use sklearn_metrics,only:normalized_mutual_info_score,adjusted_mutual_info_score, &
  homogeneity_completeness_v_measure,homogeneity_score,completeness_score,v_measure_score
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 character(2048)::input,output
 character(12),parameter::methods(6)=[character(12)::'min','geometric','arithmetic','max','invalid','MIN']
 integer::u,v,n,m,ka,kb,mode,method,i,count_
 integer,allocatable::y(:),p(:)
 class(*),allocatable::a(:),b(:)
 real(dp)::beta,values(8)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  n=1000000;allocate(y(n),p(n));y=[(i,i=1,n)];p=-y
  call require(abs(normalized_mutual_info_score(y,p)-1)<3.e-12_dp,'million-row NMI')
  call homogeneity_completeness_v_measure(y,p,values(1),values(2),values(3),beta=2._dp)
  call require(maxval(abs(values(:3)-1))<3.e-12_dp,'million-row HCV')
  print *,'Million-row NMI/HCV; eight-terabyte contingency avoided: PASS'
  stop
 end if
 call get_command_argument(2,output);open(newunit=u,file=trim(input),status='old')
 read(u,*)n,m,ka,kb,mode,method,beta;allocate(y(n),p(m));read(u,*)y;read(u,*)p;close(u)
 call typed(y,ka,a);call typed(p,kb,b)
 call ieee_set_flag(ieee_all,.false.)
 if(mod(mode+ka+kb,2)==1)call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 if(ka==20)then
  call evaluate(reshape(y,[n,1]),p)
 else if(ka==21)then
  call evaluate(y,reshape(p,[m,1]))
 else if(ka==22)then
  call evaluate(1,p)
 else
  call evaluate(a(:n),b(:m))
 end if
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'typed NMI/AMI/HCV IEEE state')
 open(newunit=v,file=trim(output),status='replace');write(v,'(*(es26.17e3))')values(:count_);close(v)
contains
 subroutine evaluate(a,b)
  class(*),intent(in)::a(..),b(..)
  count_=1
  select case(mode)
  case(0)
   count_=8
   do i=1,4
    values(i)=normalized_mutual_info_score(a,b,average_method=methods(i))
    values(i+4)=adjusted_mutual_info_score(a,b,average_method=methods(i))
   end do
  case(1)
   count_=6
   call homogeneity_completeness_v_measure(a,b,values(1),values(2),values(3),beta=beta)
   values(4)=homogeneity_score(a,b);values(5)=completeness_score(a,b);values(6)=v_measure_score(a,b,beta=beta)
  case(2)
   if(method==0)then
    values(1)=adjusted_mutual_info_score(a,b)
   else
    values(1)=adjusted_mutual_info_score(a,b,average_method=methods(method))
   end if
  case(3)
   if(method==0)then
    values(1)=normalized_mutual_info_score(a,b)
   else
    values(1)=normalized_mutual_info_score(a,b,average_method=methods(method))
   end if
  case(4);values(1)=homogeneity_score(a,b)
  case(5);values(1)=completeness_score(a,b)
  case(6);values(1)=v_measure_score(a,b,beta=beta)
  end select
 end subroutine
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
