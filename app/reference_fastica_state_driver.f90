program reference_fastica_state_driver
 use sklearn_common,only:dp,require
 use sklearn_fast_ica,only:fast_ica,fastica,fastica_result
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type(fast_ica)::model
 type(fastica_result),allocatable::fits(:)
 type(legacy_random_state)::rng
 real(dp),allocatable::x(:,:),w(:,:),z(:,:)
 real(dp)::discard,normal(8)
 integer(int64)::seed,raw(8)
 integer::n,p,k,prefix,entry,solver,algorithm,whiten,initial,repeats,limit,fun,compute,ios,number,r,i,count
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after_flags(size(ieee_all)),after_modes(size(ieee_all))
 character(24)::solver_name,algorithm_name,whiten_name,fun_name
 number=0
 do
  read(*,*,iostat=ios)n,p,k,seed,prefix,entry,solver,algorithm,whiten,initial,repeats,limit,fun,compute
  if(ios<0)exit
  call require(ios==0,'invalid mutable ICA request')
  allocate(x(n,p),fits(repeats));read(*,*)x
  count=k;if(k==0)count=min(n,p)
  count=min(count,n,p);if(whiten==2)count=p
  if(initial==1)then
   allocate(w(count,count));read(*,*)w
  end if
  solver_name='svd';if(solver==1)solver_name='eigh'
  algorithm_name='parallel';if(algorithm==1)algorithm_name='deflation'
  select case(whiten)
  case(0);whiten_name='unit-variance'
  case(1);whiten_name='arbitrary-variance'
  case(2);whiten_name='none'
  end select
  select case(fun)
  case(0);fun_name='logcosh'
  case(1);fun_name='exp'
  case default;fun_name='cube'
  end select
  model=fast_ica();model%n_components=k;model%max_iter=limit;model%random_state=173
  model%whiten_solver=solver_name;model%algorithm=algorithm_name;model%whiten=whiten_name;model%fun=fun_name
  if(initial==1)model%w_init=w
  if(fun==3)model%contrast_proc=>cube
  call seed_legacy_uint32(rng,seed)
  do i=1,prefix
   discard=rng%normal()
  end do
  do r=1,repeats
   call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
   select case(entry)
   case(0);call model%fit(x,random_state=rng)
   case(1);z=model%fit_transform(x,random_state=rng)
   case(2)
    if(fun==3)then
     if(initial==1)then
      fits(r)=fastica(x,n_components=k,max_iter=limit,random_state=rng,whiten_solver=solver_name, &
       algorithm=algorithm_name,whiten=whiten_name,w_init=w,compute_sources=compute==1,contrast_proc=cube)
     else
      fits(r)=fastica(x,n_components=k,max_iter=limit,random_state=rng,whiten_solver=solver_name, &
       algorithm=algorithm_name,whiten=whiten_name,compute_sources=compute==1,contrast_proc=cube)
     end if
    else
     if(initial==1)then
      fits(r)=fastica(x,n_components=k,max_iter=limit,random_state=rng,whiten_solver=solver_name, &
       algorithm=algorithm_name,whiten=whiten_name,fun=fun_name,w_init=w,compute_sources=compute==1)
     else
      fits(r)=fastica(x,n_components=k,max_iter=limit,random_state=rng,whiten_solver=solver_name, &
       algorithm=algorithm_name,whiten=whiten_name,fun=fun_name,compute_sources=compute==1)
     end if
    end if
   end select
   call ieee_get_flag(ieee_all,after_flags);call ieee_get_halting_mode(ieee_all,after_modes)
   call require(all(flags.eqv.after_flags).and.all(modes.eqv.after_modes),'mutable ICA changed IEEE state')
   if(entry/=2)then
    call require(model%random_state==173,'mutable ICA changed constructor seed')
    fits(r)%unmixing=model%unmixing_;fits(r)%n_iter=model%n_iter_
    if(allocated(model%whitening_))then
     fits(r)%whitening=model%whitening_;fits(r)%mean=model%mean_
    end if
    if(entry==0)z=model%transform(x)
    fits(r)%sources=z
   end if
  end do
  do i=1,8
   normal(i)=rng%normal()
  end do
  do i=1,8
   raw(i)=rng%raw_uint32()
  end do
  number=number+1;print '(a,i0)','CASE ',number
  do r=1,repeats
   print *,fits(r)%n_iter,merge(1,0,allocated(fits(r)%whitening)), &
    merge(1,0,allocated(fits(r)%mean)),merge(1,0,allocated(fits(r)%sources))
   if(allocated(fits(r)%whitening))then
    print *,fits(r)%whitening
   else
    print *
   end if
   print *,fits(r)%unmixing
   if(allocated(fits(r)%sources))then
    print *,fits(r)%sources
   else
    print *
   end if
   if(allocated(fits(r)%mean))then
    print *,fits(r)%mean
   else
    print *
   end if
  end do
  print *,normal;print *,raw
  deallocate(x,fits);if(allocated(w))deallocate(w)
 end do
contains
 subroutine cube(a,g,gprime)
  real(dp),intent(in)::a(:,:)
  real(dp),intent(out)::g(:,:),gprime(:)
  integer::j
  g=a**3
  do j=1,size(a,1)
   gprime(j)=sum(3*a(j,:)**2)/size(a,2)
  end do
 end subroutine
end program
