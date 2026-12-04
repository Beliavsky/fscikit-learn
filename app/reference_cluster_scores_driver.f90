program reference_cluster_scores_driver
 use sklearn_common,only:dp,require
 use sklearn_cluster_scores,only:calinski_harabasz_score,davies_bouldin_score
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp),allocatable::x(:,:),before_x(:,:)
 integer,allocatable::labels(:),column(:,:)
 integer(int64),allocatable::long_labels(:)
 type(feature_string),allocatable::strings(:)
 character(32),allocatable::characters(:)
 real(dp)::value
 integer::n,p,nlabels,label_kind,metric,input,output,i
 character(1024)::path
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 read(input,*)n,p,nlabels,label_kind,metric;allocate(x(n,p),labels(nlabels))
 do i=1,n
  read(input,*)x(i,:)
 end do
 read(input,*)labels;close(input);before_x=x
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,mod(label_kind+metric,2)==0)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 select case(label_kind)
 case(0);call execute(labels)
 case(1);long_labels=9007199254740991_int64+int(labels,int64);call execute(long_labels)
 case(2);call execute(real(labels,dp)*.5_dp+3.25_dp)
 case(3);call execute(real(labels,real32)*.5_real32)
 case(4);call execute(labels/=0)
 case(5)
  allocate(characters(nlabels))
  do i=1,nlabels
   write(characters(i),'(a,i0)')'cluster',labels(i)
  end do
  call execute(characters)
 case(6)
  allocate(strings(nlabels))
  do i=1,nlabels
   strings(i)%text=repeat('a',1+mod(abs(labels(i)),4))
  end do
  call execute(strings)
 case(7);allocate(column(nlabels,1));column(:,1)=labels;call execute(column)
 case(8)
  block
   real(dp)::bad(nlabels)
   bad=labels
   if(nlabels>0)bad(1)=ieee_value(0._dp,ieee_quiet_nan)
   call execute(bad)
  end block
 case(9);call execute(cmplx(labels,0))
 case(10);allocate(column(nlabels,2));column(:,1)=labels;column(:,2)=labels;call execute(column)
 end select
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'cluster score changed IEEE state')
 call require(all(transfer(x,[0_int64],size(x))==transfer(before_x,[0_int64],size(x))), &
  'cluster score changed input values')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 write(output,'(es26.17e3)')value;close(output)
contains
 subroutine execute(y)
  class(*),intent(in)::y(..)
  if(metric==0)then
   value=calinski_harabasz_score(x,y)
  else
   value=davies_bouldin_score(x,y)
  end if
 end subroutine
end program
