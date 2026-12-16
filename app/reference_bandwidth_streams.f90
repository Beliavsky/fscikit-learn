program reference_bandwidth_streams
 use sklearn,only:dp,estimate_bandwidth
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type(legacy_random_state),target::rng,other
 type(legacy_random_state),pointer::chosen
 real(dp),allocatable::x(:,:),original(:,:)
 integer::input,output,n,p,steps,cache,step,ns,selected,i,j
 integer(int64)::seed64
 real(dp)::q,value,discard
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 character(512)::path
 character(32)::stage,key
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 read(input,*)n,p,steps,seed64,cache
 allocate(x(n,p))
 do i=1,n
  read(input,*)x(i,:)
 end do
 original=x;call seed_legacy_uint32(rng,seed64);call other%seed(123)
 if(cache==1)discard=rng%normal()
 do step=1,steps
  read(input,*)ns,selected,q
  write(stage,'(i0,a)')step,'_'
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  if(selected==0)then
   if(ns==0)then
    value=estimate_bandwidth(x,q,random_state=7)
   else
    value=estimate_bandwidth(x,q,n_samples=ns,random_state=7)
   end if
  else
   chosen=>rng;if(selected==2)chosen=>other
   if(ns==0)then
    value=estimate_bandwidth(x,q,random_state=-1,random_state_stream=chosen)
   else
    value=estimate_bandwidth(x,q,n_samples=ns,random_state=-1,random_state_stream=chosen)
   end if
  end if
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'bandwidth borrowed stream preserves IEEE state')
  call require(all(transfer(x,[0_int64],size(x))==transfer(original,[0_int64],size(x))),'bandwidth preserves caller data')
  call vector('bandwidth',[value])
  do j=1,3
   write(key,'(a,i0)')'tail',j
   call vector(trim(key),[rng%normal(),rng%uniform(),real(rng%raw_uint32(),dp)])
   write(key,'(a,i0)')'other',j
   call vector(trim(key),[other%normal(),other%uniform(),real(other%raw_uint32(),dp)])
  end do
 end do
 close(input);close(output)
contains
 subroutine vector(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(output,'(a,1x,*(es25.17e3,1x))')trim(stage)//name,a
 end subroutine
end program
