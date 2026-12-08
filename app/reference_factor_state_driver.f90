program reference_factor_state_driver
 use sklearn_common,only:dp,require
 use sklearn_factor_analysis,only:factor_analysis
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type result
  real(dp),allocatable::components(:,:),mean(:),noise(:),history(:),covariance(:,:),train(:,:),query(:,:)
  integer::iterations,count
  logical::converged
 end type
 type(result)::results(2)
 type(factor_analysis)::model
 type(legacy_random_state)::rng
 real(dp),allocatable::x(:,:),q(:,:),z(:,:)
 real(dp)::normal(8),discard
 integer(int64)::seed,raw(8)
 integer::n,p,k,prefix,entry,solver,rotation,limit,power,ios,number,i,r
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after_flags(size(ieee_all)),after_modes(size(ieee_all))
 number=0
 do
  read(*,*,iostat=ios)n,p,k,seed,prefix,entry,solver,rotation,limit,power
  if(ios<0)exit
  call require(ios==0,'invalid FactorAnalysis state request')
  allocate(x(n,p),q(3,p));read(*,*)x;read(*,*)q
  call seed_legacy_uint32(rng,seed)
  do i=1,prefix
   discard=rng%normal()
  end do
  model=factor_analysis();model%n_components=k;model%max_iter=limit;model%random_state=173
  model%iterated_power=power
  if(solver==1)model%svd_method='randomized'
  if(rotation==1)model%rotation='varimax'
  if(rotation==2)model%rotation='quartimax'
  do r=1,2
   call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
   if(entry==0)then
    call model%fit(x,random_state=rng)
   else
    z=model%fit_transform(x,random_state=rng)
   end if
   call ieee_get_flag(ieee_all,after_flags);call ieee_get_halting_mode(ieee_all,after_modes)
   call require(all(flags.eqv.after_flags).and.all(modes.eqv.after_modes),'FactorAnalysis state changed IEEE status')
   call require(model%random_state==173,'FactorAnalysis state changed constructor seed')
   results(r)%iterations=model%n_iter_;results(r)%converged=model%converged_
   results(r)%count=size(model%components_,1);results(r)%components=model%components_
   results(r)%mean=model%mean_;results(r)%noise=model%noise_variance_;results(r)%history=model%loglike_
   results(r)%covariance=model%get_covariance()
   if(entry==0)z=model%transform(x)
   results(r)%train=z;results(r)%query=model%transform(q)
  end do
  do i=1,8
   normal(i)=rng%normal()
  end do
  do i=1,8
   raw(i)=rng%raw_uint32()
  end do
  number=number+1;print '(a,i0)','CASE ',number
  do r=1,2
   print *,results(r)%iterations,merge(1,0,results(r)%converged),results(r)%count
   print *,results(r)%components;print *,results(r)%mean;print *,results(r)%noise
   print *,results(r)%history;print *,results(r)%covariance;print *,results(r)%train;print *,results(r)%query
  end do
  print *,normal;print *,raw
  deallocate(x,q)
 end do
end program
