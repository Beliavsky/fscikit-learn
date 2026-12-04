program reference_feature_pooling_driver
 use sklearn_cluster,only:feature_agglomeration
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type captured_group
  real(dp),allocatable::values(:,:)
 end type
 type(feature_agglomeration)::model,copy
 type(captured_group),allocatable::history(:)
 integer::n,p,m,k,link,pool,mode,i,j,u,v,calls=0,extra
 character(2048)::input,output
 character(8),parameter::links(4)=[character(8)::'ward','single','complete','average']
 character(8),parameter::pools(3)=[character(8)::'mean','median','max']
 real(dp),allocatable::x(:,:),q(:,:),z(:,:),back(:,:),vector(:),wide(:,:),before(:,:)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  p=128;m=50000;allocate(x(2,p))
  do j=1,p
   x(:,j)=[real(j,dp),real(mod(j,13),dp)]
  end do
  model%n_clusters=1;model%pooling_func='callable';model%pooling_function=>memory_mean
  call model%fit(x);allocate(q(m,p));q=1;z=model%transform(q)
  call require(calls==1.and.all(z==1),'batched large feature pooling callback')
  print *,'Batched 50000-row feature pooling callback; bounded group workspace: PASS'
  stop
 end if
 call get_command_argument(2,output);open(newunit=u,file=trim(input),status='old')
 read(u,*)n,p,m,k,link,pool,mode,extra
 allocate(x(n,p),q(m,p),history(p))
 do i=1,n
  read(u,*)x(i,:)
 end do
 do i=1,m
  read(u,*)q(i,:)
 end do
 close(u);before=q;model%n_clusters=k;model%linkage=links(link)
 if(pool<3)then
  model%pooling_func=pools(pool+1)
 else
  model%pooling_func='callable';model%pooling_function=>callback
 end if
 if(mode==4)model%pooling_func='mean'
 call model%fit(x);call require(calls==0,'FeatureAgglomeration fit never pools')
 if(mode==2)then
  copy=model;model=copy
 else if(mode==3)then
  call model%fit(x)
 else if(mode==4)then
  model%pooling_func='callable';model%pooling_function=>callback
 end if
 call ieee_set_flag(ieee_all,.false.)
 if(mod(pool+mode,2)==1)call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 if(mode==1)then
  z=model%fit_transform(x)
 else
  z=model%transform(q)
 end if
 if(extra>0)then
  allocate(wide(size(z,1),size(z,2)+extra));wide=17;wide(:,:size(z,2))=z
  back=model%inverse_transform(wide);vector=model%inverse_transform(wide(1,:))
 else
  back=model%inverse_transform(z);vector=model%inverse_transform(z(1,:))
 end if
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'feature pooling IEEE state')
 call require(all(transfer(q,[0_int64],size(q))==transfer(before,[0_int64],size(q))),'feature pooling input unchanged')
 open(newunit=v,file=trim(output),status='replace')
 write(v,*)'labels',model%labels_;write(v,*)'shape',shape(z);write(v,*)'pooled',z
 write(v,*)'inverse',back;write(v,*)'vector',vector;write(v,*)'calls',calls
 do i=1,calls
  write(v,'(a,i0,*(1x,es26.17e3))')'group',i,history(i)%values
 end do
 close(v)
contains
 function callback(group)result(values)
  real(dp),intent(in)::group(:,:)
  real(dp),allocatable::values(:)
  integer::j
  calls=calls+1;history(calls)%values=group;allocate(values(size(group,1)))
  select case(pool)
  case(3)
   values=0
   do j=1,size(group,2)
    values=values+real(j,dp)*group(:,j)
   end do
  case(4);values=maxval(group,dim=2)-minval(group,dim=2)
  case(5);values=group(:,1)+real(calls,dp)*.001_dp+real(size(group,2),dp)
  case(6)
   select case(mod(calls,3))
   case(1);values=ieee_value(0._dp,ieee_quiet_nan)
   case(2);values=ieee_value(0._dp,ieee_positive_inf)
   case(0);values=ieee_value(0._dp,ieee_negative_inf)
   end select
  end select
 end function
 function memory_mean(group)result(values)
  real(dp),intent(in)::group(:,:)
  real(dp),allocatable::values(:)
  calls=calls+1;values=sum(group,dim=2)/real(size(group,2),dp)
 end function
end program
