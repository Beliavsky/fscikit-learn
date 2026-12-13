program reference_ransac_ridge_stream_driver
 use sklearn,only:dp,ransac_regressor,ridge,csr_from_dense,csc_from_csr
 use sklearn_common,only:require
 implicit none
 type(ransac_regressor)::model
 class(ridge),allocatable::prototype
 real(dp),allocatable::data_trace(:)
 real(dp),allocatable::x(:,:),y(:,:),clean(:,:),w(:),weight(:),prediction(:,:),before(:,:),after(:,:),coef(:),vector(:),bias(:)
 real(dp)::score,weighted_score
 integer::n,p,kind,rank,outputs,storage,seed,weighted,profile,i,u,trace_unit
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,kind,rank,outputs,storage,seed,weighted,profile
 allocate(x(n,p),y(n,outputs),clean(n,outputs),w(n))
 do i=1,n;read(u,*)x(i,:),y(i,:),clean(i,:),w(i);enddo;close(u)
 allocate(prototype,source=ridge())
 prototype%solver=merge('saga','sag ',kind==1);prototype%alpha=.025_dp;prototype%random_state=123
 prototype%fit_intercept=profile/=1
 if(profile==0)then
 prototype%tol=2.e-4_dp;prototype%max_iter=-1
 else
 prototype%tol=0;prototype%max_iter=3
 if(outputs==2.and.profile==1)prototype%alpha_per_target=[.025_dp,.04_dp]
 call prototype%fit(x(:14,:),1.3_dp*clean(:14,:));before=prototype%predict_matrix(x)
 model%is_estimator_valid=>valid_model
 endif
 if(profile/=0)then
 call model%set_min_samples(.3_dp)
 else
 call model%set_min_samples(8)
 endif
 allocate(data_trace(0));model%is_data_valid=>valid_data
 allocate(model%base_estimator,source=prototype)
 if(weighted==1)weight=w
 model%residual_threshold=.35_dp;model%max_trials=60;model%random_state=seed
 select case(storage)
 case(0)
 if(rank==0)then
 if(allocated(weight))then
 call model%fit(x,y(:,1),weight)
 else
 call model%fit(x,y(:,1))
 endif
 else
 call model%fit(x,y,weight)
 endif
 prediction=model%predict_matrix(x)
 if(rank==0)then
 score=model%score(x,y(:,1));weighted_score=model%score(x,y(:,1),w)
 else
 score=model%score(x,y);weighted_score=model%score(x,y,w)
 endif
 case(1)
 if(rank==0)then
 call model%fit(csr_from_dense(x),y(:,1),weight)
 else
 call model%fit(csr_from_dense(x),y,weight)
 endif
 prediction=model%predict_matrix(csr_from_dense(x))
 if(rank==0)then
 score=model%score(csr_from_dense(x),y(:,1));weighted_score=model%score(csr_from_dense(x),y(:,1),w)
 else
 score=model%score(csr_from_dense(x),y);weighted_score=model%score(csr_from_dense(x),y,w)
 endif
 case(2)
 if(rank==0)then
 call model%fit(csc_from_csr(csr_from_dense(x)),y(:,1),weight)
 else
 call model%fit(csc_from_csr(csr_from_dense(x)),y,weight)
 endif
 prediction=model%predict_matrix(csc_from_csr(csr_from_dense(x)))
 if(rank==0)then
 score=model%score(csc_from_csr(csr_from_dense(x)),y(:,1));weighted_score=model%score(csc_from_csr(csr_from_dense(x)),y(:,1),w)
 else
 score=model%score(csc_from_csr(csr_from_dense(x)),y);weighted_score=model%score(csc_from_csr(csr_from_dense(x)),y,w)
 endif
 end select
 if(outputs==1)then
 select case(storage)
 case(0);vector=model%predict(x)
 case(1);vector=model%predict(csr_from_dense(x))
 case(2);vector=model%predict(csc_from_csr(csr_from_dense(x)))
 end select
 endif
 select type(fitted=>model%base_estimator_)
 class is(ridge)
 coef=reshape(fitted%coef_matrix_,[outputs*p]);bias=fitted%intercepts_
 end select
 write(*,'(*(i0,1x))')merge(1,0,model%inlier_mask_)
 write(*,'(*(i0,1x))')model%n_trials_,model%n_skips_no_inliers_,model%n_skips_invalid_data_,model%n_skips_invalid_model_,model%min_samples_,model%n_features_in_,model%n_targets_
 if(profile==1)then
 write(*,'(*(es25.16e3,1x))')prediction,score,weighted_score,coef,bias(1)
 else
 write(*,'(*(es25.16e3,1x))')prediction,score,weighted_score,coef,bias
 endif
 if(profile/=0)then
 after=prototype%predict_matrix(x);call require(all(before==after),'RANSAC refitted its direct prototype')
 write(*,'(*(es25.16e3,1x))')before,after
 endif
 if(outputs==1)write(*,'(*(es25.16e3,1x))')vector
contains
 logical function valid_data(values,target)result(ok)
 real(dp),intent(in)::values(:,:),target(:,:)
 data_trace=[data_trace,values(:,1)]
 open(newunit=trace_unit,file=trim(path)//'.trace',status='replace')
 write(trace_unit,'(*(es25.16e3,1x))')data_trace;close(trace_unit)
 ok=.true.;if(profile/=0)ok=sum(values(:,1))/size(values,1)<.4_dp
 end function
 logical function valid_model(candidate,values,target)result(ok)
 class(*),intent(in)::candidate
 real(dp),intent(in)::values(:,:),target(:,:)
 ok=.false.
 select type(candidate)
 class is(ridge);ok=allocated(candidate%coef_matrix_)
 end select
 ok=ok.and.sum(values(:,2))/size(values,1)<.15_dp
 end function
end program
