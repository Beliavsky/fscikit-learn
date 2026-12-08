program test_fastica_state
 use sklearn_common,only:dp,require
 use sklearn_fast_ica,only:fast_ica,fastica,fastica_result
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::ieee_exceptions
 implicit none
 type(fast_ica)::model,reference
 type(fastica_result)::fit
 type(legacy_random_state)::rng,expected,saved
 real(dp)::x(31,3),w(3,3),discard
 real(dp),allocatable::z(:,:)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),now_flags(size(ieee_all)),now_modes(size(ieee_all))
 integer::i,j,entry,repeat
 do j=1,3
  do i=1,31
   x(i,j)=sin(real(i*j,dp))+.15_dp*cos(real(i*(j+2),dp))+j
  end do
 end do
 do entry=1,3
  call rng%seed(42);call expected%seed(42)
  discard=rng%normal();discard=expected%normal() ! Leave a cached Gaussian.
  do repeat=1,3
   do i=1,3
    do j=1,3
     w(i,j)=expected%normal()
    end do
   end do
   reference=fast_ica();reference%max_iter=1;reference%w_init=w
   call reference%fit(x)
   model=fast_ica();model%max_iter=1;model%random_state=171
   call ieee_set_flag(ieee_all,.false.)
   if(repeat==2)call ieee_set_flag(ieee_inexact,.true.)
   call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
   select case(entry)
   case(1);call model%fit(x,random_state=rng)
   case(2);z=model%fit_transform(x,random_state=rng)
   case(3);fit=fastica(x,max_iter=1,random_state=rng)
   end select
   call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_modes)
   call require(all(flags.eqv.now_flags).and.all(modes.eqv.now_modes),'mutable ICA preserves IEEE state')
   if(entry<3)then
    call require(all(model%unmixing_==reference%unmixing_),'ICA uses next row-major Gaussian starts')
    call require(model%random_state==171,'ICA state argument preserves constructor seed')
   else
    call require(all(fit%unmixing==reference%unmixing_),'functional ICA shares mutable starts')
   end if
  end do
  do i=1,8
   call require(rng%normal()==expected%normal(),'ICA preserves Gaussian cache and draw count')
  end do
  model%w_init=w;saved=rng;call model%fit(x,random_state=rng)
  do i=1,8
   call require(rng%raw_uint32()==saved%raw_uint32(),'explicit ICA start consumes no RNG draws')
  end do
 end do
 print *,'fastica mutable state native passed'
end program
