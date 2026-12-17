program reference_theil_stream
 use sklearn_common,only:dp
 use sklearn_linear_model,only:theil_sen_regressor
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(theil_sen_regressor)::model
 type(legacy_random_state)::state,probe
 real(dp),allocatable::x(:,:),y(:),q(:,:),pred(:)
 real(dp)::tol,discard,normals(2),raw(16)
 integer::u,v,n,p,subsamples,cap,intercept,maxiter,mode,i,stage
 integer(int64)::seed
 character(512)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,subsamples,cap,intercept,maxiter,tol,seed,mode
 allocate(x(n,p),y(n),q(7,p))
 do i=1,n
  read(u,*)x(i,:),y(i)
 end do
 do i=1,7
  read(u,*)q(i,:)
 end do
 close(u)
 call seed_legacy_uint32(state,seed);discard=state%normal()
 do i=1,3
  discard=state%uniform()
 end do
 model%fit_intercept=intercept==1;model%max_iter=maxiter;model%tol=tol;model%random_state=0
 if(seed<=int(huge(1),int64))model%random_state=int(seed)
 do stage=1,3
  model%n_subsamples=subsamples;model%max_subpopulation=cap
  if(stage==2)then
   model%n_subsamples=n;model%max_subpopulation=1
  end if
  if(mode==1)then
   call model%fit(x,y,random_state=state)
  else
   call model%fit(x,y)
  end if
  write(v,*)model%n_subpopulation_,model%n_subsamples_,model%n_iter_,model%n_features_in_,model%n_targets_, &
   merge(1,0,model%exhaustive_),merge(1,0,model%converged_)
  write(v,*)model%intercept_,model%breakdown_,model%coef_
  write(v,*)model%predict(x)
  write(v,*)model%predict(q)
  write(v,*)model%score(x,y)
  write(v,*)model%subsets_
  probe=state
  do i=1,16
   raw(i)=real(probe%raw_uint32(),dp)
  end do
  do i=1,2
   normals(i)=probe%normal()
  end do
  write(v,*)raw;write(v,*)normals
 end do
 close(v)
end program
