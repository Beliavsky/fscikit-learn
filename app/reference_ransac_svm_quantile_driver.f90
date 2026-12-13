program reference_ransac_svm_quantile_driver
 use sklearn,only:dp,ransac_regressor,svr,nu_svr,linear_svr,quantile_regressor,csr_from_dense,csc_from_csr
 use sklearn_common,only:require
 implicit none
 type(ransac_regressor)::model
 class(*),allocatable::prototype
 type(svr)::epsilon_model
 type(nu_svr)::nu_model
 type(linear_svr)::linear_model
 type(quantile_regressor)::quantile
 real(dp),allocatable::data_trace(:)
 real(dp),allocatable::x(:,:),y(:,:),clean(:,:),w(:),weight(:),prediction(:,:),before(:),after(:),coef(:),vector(:),bias(:)
 real(dp)::score,weighted_score
 integer::n,p,kind,rank,outputs,storage,seed,weighted,profile,i,u,trace_unit
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,kind,rank,outputs,storage,seed,weighted,profile
 allocate(x(n,p),y(n,outputs),clean(n,outputs),w(n))
 do i=1,n;read(u,*)x(i,:),y(i,:),clean(i,:),w(i);enddo;close(u)
 epsilon_model%c=2;epsilon_model%epsilon=.05_dp;epsilon_model%tol=1.e-8_dp
 nu_model%c=2;nu_model%nu=.5_dp;nu_model%tol=1.e-8_dp
 epsilon_model%gamma=.7_dp;nu_model%gamma=.7_dp
 if(profile==1)then
 epsilon_model%kernel='linear';nu_model%kernel='linear'
 epsilon_model%shrinking=.false.;nu_model%shrinking=.false.
 else if(profile==2)then
 epsilon_model%kernel='poly';nu_model%kernel='poly'
 epsilon_model%degree=2;nu_model%degree=2
 epsilon_model%coef0=.2_dp;nu_model%coef0=.2_dp
 endif
 linear_model%c=2;linear_model%epsilon=.05_dp;linear_model%random_state=123
 linear_model%tol=1.e-8_dp;linear_model%max_iter=2000
 if(profile==0)then
 linear_model%dual='true';linear_model%loss='epsilon_insensitive'
 else
 linear_model%dual='auto';linear_model%loss='squared_epsilon_insensitive'
 linear_model%fit_intercept=profile/=1;linear_model%max_iter=3
 if(profile==2)linear_model%dual='true'
 endif
 quantile%alpha=.02_dp;quantile%quantile=.5_dp;quantile%fit_intercept=profile/=1
 if(profile==1)quantile%quantile=.37_dp
 if(profile==2)quantile%quantile=.7_dp
 select case(kind)
 case(0);allocate(prototype,source=epsilon_model)
 case(1);allocate(prototype,source=nu_model)
 case(2);allocate(prototype,source=linear_model)
 case(3);allocate(prototype,source=quantile)
 end select
 if(profile/=0)then
 select type(prototype)
 type is(svr);call prototype%fit(x(:14,:),1.3_dp*clean(:14,1));before=prototype%predict(x)
 type is(nu_svr);call prototype%fit(x(:14,:),1.3_dp*clean(:14,1));before=prototype%predict(x)
 type is(linear_svr);call prototype%fit(x(:14,:),1.3_dp*clean(:14,1));before=prototype%predict(x)
 type is(quantile_regressor);call prototype%fit(x(:14,:),1.3_dp*clean(:14,1));before=prototype%predict(x)
 end select
 model%is_estimator_valid=>valid_model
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
 write(*,'(*(i0,1x))')merge(1,0,model%inlier_mask_)
 write(*,'(*(i0,1x))')model%n_trials_,model%n_skips_no_inliers_,model%n_skips_invalid_data_,model%n_skips_invalid_model_,model%min_samples_,model%n_features_in_,model%n_targets_
 write(*,'(*(es25.16e3,1x))')prediction,score,weighted_score
 if(profile/=0)then
 select type(prototype)
 type is(svr);after=prototype%predict(x)
 type is(nu_svr);after=prototype%predict(x)
 type is(linear_svr);after=prototype%predict(x)
 type is(quantile_regressor);after=prototype%predict(x)
 end select
 call require(all(before==after),'RANSAC refitted its direct prototype')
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
 type is(svr);ok=candidate%n_features_in_>0
 type is(nu_svr);ok=candidate%n_features_in_>0
 type is(linear_svr);ok=allocated(candidate%coef_)
 type is(quantile_regressor);ok=allocated(candidate%coef_)
 end select
 ok=ok.and.sum(values(:,2))/size(values,1)<.15_dp
 end function
end program
