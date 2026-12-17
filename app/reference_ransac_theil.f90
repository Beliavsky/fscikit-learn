program reference_ransac_theil
 use sklearn_common,only:dp
 use sklearn_linear_model,only:ransac_regressor,theil_sen_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_dense
 implicit none
 type(ransac_regressor)::model
 type(theil_sen_regressor)::base
 real(dp),allocatable::x(:,:),y(:,:),q(:,:),before(:),after(:),pred(:),w(:)
 real(dp)::threshold,probability,stopscore,minimum
 integer::u,v,trace,n,p,rank,seed,intercept,profile,prefit,loss,sub,pop,iterations, &
  trials,skips,storage,weighted,missing,stage,i,data_count,model_count
 logical::keep
 character(512)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 call get_command_argument(3,file);open(newunit=trace,file=trim(file),status='replace')
 read(u,*)n,p,rank,seed,intercept,profile,prefit,loss,sub,pop,iterations,minimum,threshold,trials,skips,probability,stopscore,storage,weighted,missing
 allocate(x(n,p),y(n,max(1,rank)),q(7,p),w(n))
 do i=1,n
  read(u,*)x(i,:),y(i,:),w(i)
 enddo
 do i=1,7
  read(u,*)q(i,:)
 enddo
 close(u)
 base%fit_intercept=intercept==1;base%n_subsamples=sub;base%max_subpopulation=pop
 base%max_iter=iterations;base%tol=1.e-6_dp;base%random_state=999
 if(iterations==1)base%tol=1.e-14_dp
 if(prefit==1)call base%fit(x,2*y(:,1))
 if(prefit==1)before=base%predict(x)
 base%random_state=-17
 allocate(model%base_estimator,source=base)
 if(missing==0)then
  if(profile==2)then
   call model%set_min_samples(minimum)
  else
   call model%set_min_samples(nint(minimum))
  endif
 endif
 model%random_state=seed;model%residual_threshold=threshold;model%max_trials=trials;model%max_skips=skips
 model%stop_probability=probability;model%stop_score=stopscore
 if(loss==1)model%loss='squared_error'
 if(loss==2)model%loss_callback=>custom_loss
 model%is_data_valid=>valid_data;model%is_estimator_valid=>valid_model
 do stage=1,2
  data_count=0;model_count=0
  write(trace,*)'STAGE',stage;flush(trace)
  if(weighted==1)then
   call model%fit(x,y(:,1),w)
  else if(storage==1)then
   call model%fit(csr_from_dense(x),y(:,1))
  else if(storage==2)then
   call model%fit(csc_from_dense(x),y(:,1))
  else if(rank==0)then
   call model%fit(x,y(:,1))
  else
   call model%fit(x,y)
  endif
  write(v,*)merge(1,0,model%inlier_mask_)
  write(v,*)model%n_trials_,model%n_skips_no_inliers_,model%n_skips_invalid_data_,model%n_skips_invalid_model_, &
   model%min_samples_,model%n_features_in_,model%n_targets_
  write(v,*)model%predict(x)
  write(v,*)model%predict(csr_from_dense(q))
  write(v,*)model%predict(csc_from_dense(q))
  write(v,*)model%predict_matrix(x)
  write(v,*)model%score(x,y),model%score(csr_from_dense(x),y,w),model%score(csc_from_dense(x),y,w)
  select type(fitted=>model%base_estimator_)
  type is(theil_sen_regressor)
   write(v,*)fitted%n_subpopulation_,fitted%n_subsamples_,fitted%n_iter_,fitted%n_features_in_, &
    merge(1,0,fitted%exhaustive_),merge(1,0,fitted%matrix_target_)
   write(v,*)fitted%coef_,fitted%intercept_,fitted%breakdown_
   write(v,*)fitted%subsets_
  end select
  if(prefit==1)then
   select type(prototype=>model%base_estimator)
   type is(theil_sen_regressor);after=prototype%predict(x)
   end select
   keep=all(before==after)
  else
   select type(prototype=>model%base_estimator)
   type is(theil_sen_regressor);keep=.not.allocated(prototype%coef_).and..not.allocated(prototype%subsets_)
   end select
  endif
  write(v,*)merge(1,0,keep)
  flush(v)
 enddo
 close(v);close(trace)
contains
 logical function valid_data(values,target)result(ok)
  real(dp),intent(in)::values(:,:),target(:,:)
  data_count=data_count+1
  write(trace,*)'D',size(values,1)
  write(trace,*)nint(values(:,1))+1
  flush(trace)
  ok=.true.;if(profile==2)ok=mod(data_count,3)/=0
 end function
 logical function valid_model(candidate,values,target)result(ok)
  class(*),intent(in)::candidate
  real(dp),intent(in)::values(:,:),target(:,:)
  model_count=model_count+1
  select type(candidate)
  type is(theil_sen_regressor)
   write(trace,*)'M',candidate%n_subpopulation_,candidate%n_subsamples_,candidate%n_iter_
   write(trace,*)candidate%subsets_
   write(trace,*)candidate%coef_,candidate%intercept_,candidate%breakdown_
  end select
  flush(trace)
  ok=.true.;if(profile==2)ok=mod(model_count,4)/=0
 end function
 function custom_loss(truth,prediction)result(value)
  real(dp),intent(in)::truth(:,:),prediction(:,:)
  real(dp)::value(size(truth,1))
  value=1.3_dp*abs(truth(:,1)-prediction(:,1))
 end function
end program
