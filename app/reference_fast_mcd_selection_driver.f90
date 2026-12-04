program reference_fast_mcd_selection_driver
 use sklearn_robust_covariance,only:fast_mcd
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp),allocatable::x(:,:),before(:,:),location(:),covariance(:,:),dist(:)
 logical,allocatable::support(:)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 integer::n,p,seed,u,v,i
 real(dp)::fraction
 character(2048)::input,output
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  n=1000000;p=1;seed=7;fraction=0
  allocate(x(n,p))
  do i=1,n
   x(i,1)=mod(i,1000)
  end do
 else
  call get_command_argument(2,output)
  open(newunit=u,file=trim(input),status='old')
  read(u,*)n,p,seed,fraction
  allocate(x(n,p))
  do i=1,n
   read(u,*)x(i,:)
  end do
  close(u)
 end if
 before=x
 call ieee_set_flag(ieee_all,.false.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 call fast_mcd(x,location,covariance,support,dist,fraction,seed)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'FastMCD IEEE state')
 call require(all(transfer(x,[0_int64],size(x))==transfer(before,[0_int64],size(x))),'FastMCD modified data')
 if(trim(input)=='--memory')then
  write(*,*)'location',location
  write(*,*)'covariance',covariance
  write(*,*)'support_count',count(support)
  write(*,*)'index_sum',sum(pack([(int(i,int64),i=1,n)],support))
  write(*,*)'square_sum',sum(pack([(int(i,int64)**2,i=1,n)],support))
  write(*,*)'distance_sum',sum(dist)
  print *,'Million-row FastMCD selection workspace: PASS'
 else
  open(newunit=v,file=trim(output),status='replace')
  write(v,*)'location',location
  write(v,*)'covariance',covariance
  write(v,*)'support',merge(1,0,support)
  write(v,*)'dist',dist
  close(v)
 end if
end program
