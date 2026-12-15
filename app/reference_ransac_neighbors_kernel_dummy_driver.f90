program reference_ransac_neighbors_kernel_dummy_driver
 use sklearn,only:dp,ransac_regressor,kneighbors_regressor,radius_neighbors_regressor,kernel_ridge,dummy_regressor,csr_from_dense,csc_from_csr
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 implicit none
 type(ransac_regressor)::model
 class(*),allocatable::prototype
 type(kneighbors_regressor)::knn
 type(radius_neighbors_regressor)::radius
 type(kernel_ridge)::kernel_model
 type(dummy_regressor)::dummy
 real(dp),allocatable::data_trace(:)
 real(dp),allocatable::x(:,:),y(:,:),clean(:,:),w(:),weight(:),prediction(:,:),before(:,:),after(:,:),coef(:),vector(:),bias(:)
 real(dp)::score,weighted_score
 integer::n,p,kind,rank,outputs,storage,seed,weighted,profile,i,u,trace_unit,row,col
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,kind,rank,outputs,storage,seed,weighted,profile
 allocate(x(n,p),y(n,outputs),clean(n,outputs),w(n))
 do i=1,n;read(u,*)x(i,:),y(i,:),clean(i,:),w(i);enddo;close(u)
 knn%algorithm='brute';knn%n_neighbors=3;radius%radius=4
 if(profile==1)then
 knn%weights='distance';radius%weights='distance';knn%p=1;radius%p=1;radius%radius=2.5_dp
 else if(profile==2)then
 radius%radius=1
 endif
 kernel_model%alpha=.05_dp;kernel_model%gamma=.7_dp
 if(profile==1)then
 kernel_model%kernel='rbf'
 if(outputs==2)kernel_model%alpha_values=[.05_dp,.1_dp]
 else if(profile==2)then
 kernel_model%kernel='polynomial';kernel_model%degree=2;kernel_model%coef0=.2_dp
 endif
 if(profile==1)dummy%strategy='median'
 if(profile==2)then
 dummy%strategy='quantile';dummy%quantile=.37_dp
 endif
 select case(kind)
 case(0);allocate(prototype,source=knn)
 case(1);allocate(prototype,source=radius)
 case(2);allocate(prototype,source=kernel_model)
 case(3);allocate(prototype,source=dummy)
 end select
 if(profile/=0)then
 select type(prototype)
 type is(kneighbors_regressor);call prototype%fit(x(:14,:),1.3_dp*clean(:14,:));before=prototype%predict_matrix(x)
 type is(radius_neighbors_regressor);call prototype%fit(x(:14,:),1.3_dp*clean(:14,:));before=prototype%predict_matrix(x)
 type is(kernel_ridge);call prototype%fit(x(:14,:),1.3_dp*clean(:14,:));before=prototype%predict_multi(x)
 type is(dummy_regressor);call prototype%fit(x(:14,:),1.3_dp*clean(:14,:));before=prototype%predict_multi(x)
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
 type is(kneighbors_regressor);after=prototype%predict_matrix(x)
 type is(radius_neighbors_regressor);after=prototype%predict_matrix(x)
 type is(kernel_ridge);after=prototype%predict_multi(x)
 type is(dummy_regressor);after=prototype%predict_multi(x)
 end select
 do col=1,size(before,2)
 do row=1,size(before,1)
 if(ieee_is_nan(before(row,col)))then
 call require(ieee_is_nan(after(row,col)),'RANSAC changed prototype NaN predictions')
 else
 call require(before(row,col)==after(row,col),'RANSAC refitted its direct prototype')
 endif
 enddo
 enddo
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
 type is(kneighbors_regressor);ok=candidate%n_samples_fit_>0
 type is(radius_neighbors_regressor);ok=candidate%n_samples_fit_>0
 type is(kernel_ridge);ok=candidate%n_samples_fit_>0
 type is(dummy_regressor);ok=candidate%fitted_
 end select
 ok=ok.and.sum(values(:,2))/size(values,1)<.15_dp
 end function
end program
