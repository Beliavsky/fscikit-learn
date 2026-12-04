program reference_robust_postprocess_driver
 use sklearn_robust_covariance,only:min_cov_det,elliptic_envelope
 use sklearn_common,only:dp,require
 use,intrinsic::ieee_exceptions
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(min_cov_det)::m
 type(elliptic_envelope)::e
 integer::mode,n,p,rp,nd,ns,centered,store,kind,u,v,i
 integer,allocatable::bits(:)
 real(dp),allocatable::data(:,:),raw(:,:),dist(:),before(:,:)
 logical,allocatable::mask(:)
 character(2048)::input,output
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old')
 read(u,*)mode,n,p,rp,nd,ns,centered,store,kind
 allocate(data(n,p),raw(rp,rp),dist(nd),bits(ns))
 do i=1,n
  read(u,*)data(i,:)
 end do
 do i=1,rp
  read(u,*)raw(i,:)
 end do
 if(nd>0)read(u,*)dist
 if(ns>0)read(u,*)bits
 close(u);mask=bits/=0;before=data
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 open(newunit=v,file=trim(output),status='replace')
 if(mod(kind,2)==0)then
  call initialize_mcd(m)
  if(kind==2)then
   if(p==1)m%support_fraction=1
   call m%fit(data)
  end if
  call run_mcd(m)
 else
  call initialize_envelope(e);e%offset_=17
  if(kind==3)then
   if(p==1)e%support_fraction=1
   call e%fit(data)
  end if
  call run_envelope(e)
  write(v,*)'offset',e%offset_
 end if
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'robust postprocess IEEE state')
 call require(all(transfer(data,[0_int64],size(data))==transfer(before,[0_int64],size(data))),'robust postprocess data changed')
 close(v)
contains
 subroutine initialize_mcd(model)
  type(min_cov_det),intent(out)::model
  integer::j
  model%raw_covariance_=raw;model%raw_location_=spread(0._dp,1,rp)
  model%raw_support_=mask;model%support_=mask;model%dist_=dist
  model%location_=spread(3._dp,1,rp);model%covariance_=3*raw
  model%store_precision=store==1;model%assume_centered=centered==1;model%n_features_in_=rp
  if(model%store_precision)then
   allocate(model%precision_(rp,rp));model%precision_=0
   do j=1,rp
    model%precision_(j,j)=2
   end do
  end if
 end subroutine
 subroutine run_mcd(model)
  type(min_cov_det),intent(inout)::model
  real(dp),allocatable::corrected(:,:),location(:),covariance(:,:)
  logical,allocatable::support(:)
  if(any(mode==[0,2,3,5]))then
   corrected=model%correct_covariance(data);write(v,*)'corrected',corrected
  end if
  if(mode==3)then
   corrected=model%correct_covariance(data);write(v,*)'corrected_second',corrected
  end if
  if(any(mode==[1,2,4,5]))then
   call model%reweight_covariance(data,location,covariance,support)
   write(v,*)'returned_location',location;write(v,*)'returned_covariance',covariance
   write(v,*)'returned_support',merge(1,0,support)
  end if
  if(mode==4)then
   call model%reweight_covariance(data)
  else if(mode==5)then
   corrected=model%correct_covariance(data);write(v,*)'corrected_after_reweight',corrected
  end if
  write(v,*)'location',model%location_;write(v,*)'covariance',model%covariance_
  write(v,*)'support',merge(1,0,model%support_);write(v,*)'dist',model%dist_
  write(v,*)'raw_covariance',model%raw_covariance_;write(v,*)'raw_location',model%raw_location_
  write(v,*)'raw_support',merge(1,0,model%raw_support_)
  write(v,*)'state',model%n_features_in_,merge(1,0,allocated(model%precision_))
  if(allocated(model%precision_))write(v,*)'precision',model%precision_
 end subroutine
 subroutine initialize_envelope(model)
  type(elliptic_envelope),intent(out)::model
  integer::j
  model%raw_covariance_=raw;model%raw_location_=spread(0._dp,1,rp)
  model%raw_support_=mask;model%support_=mask;model%dist_=dist
  model%location_=spread(3._dp,1,rp);model%covariance_=3*raw
  model%store_precision=store==1;model%assume_centered=centered==1;model%n_features_in_=rp
  if(model%store_precision)then
   allocate(model%precision_(rp,rp));model%precision_=0
   do j=1,rp
    model%precision_(j,j)=2
   end do
  end if
 end subroutine
 subroutine run_envelope(model)
  type(elliptic_envelope),intent(inout)::model
  real(dp),allocatable::corrected(:,:),location(:),covariance(:,:)
  logical,allocatable::support(:)
  if(any(mode==[0,2,3,5]))then
   corrected=model%correct_covariance(data);write(v,*)'corrected',corrected
  end if
  if(mode==3)then
   corrected=model%correct_covariance(data);write(v,*)'corrected_second',corrected
  end if
  if(any(mode==[1,2,4,5]))then
   call model%reweight_covariance(data,location,covariance,support)
   write(v,*)'returned_location',location;write(v,*)'returned_covariance',covariance
   write(v,*)'returned_support',merge(1,0,support)
  end if
  if(mode==4)then
   call model%reweight_covariance(data)
  else if(mode==5)then
   corrected=model%correct_covariance(data);write(v,*)'corrected_after_reweight',corrected
  end if
  write(v,*)'location',model%location_;write(v,*)'covariance',model%covariance_
  write(v,*)'support',merge(1,0,model%support_);write(v,*)'dist',model%dist_
  write(v,*)'raw_covariance',model%raw_covariance_;write(v,*)'raw_location',model%raw_location_
  write(v,*)'raw_support',merge(1,0,model%raw_support_)
  write(v,*)'state',model%n_features_in_,merge(1,0,allocated(model%precision_))
  if(allocated(model%precision_))write(v,*)'precision',model%precision_
 end subroutine
end program
