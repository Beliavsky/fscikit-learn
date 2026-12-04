program reference_bandwidth_batches_driver
 use sklearn_cluster,only:estimate_bandwidth
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp),allocatable::x(:,:),original(:,:)
 real(dp)::q,value
 integer::n,p,ns,seed,i,u,v
 character(2048)::input,output
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  allocate(x(20000,1))
  do i=1,size(x,1)
   x(i,1)=real(i,dp)
  end do
  value=estimate_bandwidth(x,0._dp)
  call require(value==0,'large self-neighbor bandwidth')
  print *,'Batched 20000-row bandwidth without quadratic distance storage: PASS'
  stop
 end if
 call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');read(u,*)n,p,ns,seed,q
 allocate(x(n,p))
 do i=1,n
  read(u,*)x(i,:)
 end do
 close(u);original=x
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 if(ns==0)then
  value=estimate_bandwidth(x,q,random_state=seed)
 else
  value=estimate_bandwidth(x,q,ns,seed)
 end if
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'bandwidth IEEE state')
 call require(all(transfer(x,[0_int64],size(x))==transfer(original,[0_int64],size(x))),'bandwidth input unchanged')
 open(newunit=v,file=trim(output),status='replace');write(v,*)value;close(v)
end program
