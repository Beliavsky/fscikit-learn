program test_factor_state
 use sklearn_common,only:dp,require
 use sklearn_factor_analysis,only:factor_analysis
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::ieee_exceptions
 implicit none
 type(factor_analysis)::model,integer_model
 type(legacy_random_state)::rng,expected
 real(dp)::x(19,3),discard
 real(dp),allocatable::z(:,:)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),now_flags(size(ieee_all)),now_modes(size(ieee_all))
 integer::i,j,solver,entry,requested,repeat,draws,k
 integer,parameter::requests(3)=[0,1,6]
 do j=1,3
  do i=1,19
   x(i,j)=sin(real(i*j,dp))+.2_dp*cos(real(i*(j+2),dp))+j
  end do
 end do
 do solver=0,1
  do entry=0,1
   do k=1,3
    requested=requests(k)
    call rng%seed(42);call expected%seed(42)
    discard=rng%normal();discard=expected%normal()
    model=factor_analysis();model%max_iter=1;model%n_components=requested;model%random_state=173
    if(solver==1)model%svd_method='randomized'
    do repeat=1,2
     call ieee_set_flag(ieee_all,.false.)
     if(repeat==2)call ieee_set_flag(ieee_inexact,.true.)
     call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
     if(entry==0)then
      call model%fit(x,random_state=rng)
     else
      z=model%fit_transform(x,random_state=rng)
     end if
     call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_modes)
     call require(all(flags.eqv.now_flags).and.all(modes.eqv.now_modes),'FA shared state preserves IEEE status')
     call require(model%random_state==173,'FA shared state preserves constructor seed')
     draws=0;if(solver==1)draws=3*(requested+10)
     do i=1,draws
      discard=expected%normal()
     end do
    end do
    do i=1,8
     call require(rng%normal()==expected%normal(),'FA shared state has exact Gaussian draw budget')
    end do
    do i=1,8
     call require(rng%raw_uint32()==expected%raw_uint32(),'FA shared state has exact raw continuation')
    end do
   end do
  end do
 end do
 model=factor_analysis();model%n_components=1;model%max_iter=1;model%svd_method='randomized';model%random_state=42
 integer_model=model;call rng%seed(42);call model%fit(x,random_state=rng);call integer_model%fit(x)
 call require(all(model%components_==integer_model%components_),'FA fresh shared and integer starts agree')
 print *,'factor mutable state native passed'
end program
