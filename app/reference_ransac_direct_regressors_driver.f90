program reference_ransac_direct_regressors_driver
 use sklearn,only:dp,ransac_regressor,bayesian_ridge,ard_regression,huber_regressor, &
 tweedie_regressor,poisson_regressor,gamma_regressor,linear_regression,csr_from_dense,csc_from_csr
 use sklearn_common,only:require
 implicit none
 type(ransac_regressor)::model
 type(bayesian_ridge)::bayes
 type(ard_regression)::ard
 type(huber_regressor)::huber
 type(tweedie_regressor)::tweedie
 type(poisson_regressor)::poisson
 type(gamma_regressor)::gamma
 class(linear_regression),allocatable::prototype
 real(dp),allocatable::x(:,:),y(:,:),clean(:,:),w(:),weight(:),prediction(:,:),before(:),after(:),coef(:),vector(:)
 real(dp)::score,weighted_score,bias
 integer::n,p,kind,rank,outputs,storage,seed,weighted,profile,variant,i,u
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,kind,rank,outputs,storage,seed,weighted,profile
 allocate(x(n,p),y(n,outputs),clean(n,outputs),w(n))
 do i=1,n;read(u,*)x(i,:),y(i,:),clean(i,:),w(i);enddo;close(u)
 bayes%tol=1.e-8_dp;ard%tol=1.e-8_dp
 huber%tol=1.e-9_dp;huber%max_iter=300;huber%epsilon=1.5_dp;huber%alpha=.03_dp
 tweedie%power=1.5_dp;tweedie%link='log'
 select case(kind)
 case(0);allocate(prototype,source=bayes)
 case(1);allocate(prototype,source=ard)
 case(2);allocate(prototype,source=huber)
 case(3);allocate(prototype,source=tweedie)
 case(4);allocate(prototype,source=poisson)
 case(5);allocate(prototype,source=gamma)
 end select
 variant=mod(profile,2)
 prototype%fit_intercept=variant==0
 select type(prototype)
 type is(bayesian_ridge)
 if(variant==1)then
 prototype%alpha_1=.003_dp;prototype%alpha_2=.002_dp
 prototype%lambda_1=.004_dp;prototype%lambda_2=.001_dp
 prototype%alpha_init=.7_dp;prototype%lambda_init=.3_dp;prototype%compute_score=.true.
 endif
 type is(ard_regression)
 if(variant==1)then
 prototype%alpha_1=.003_dp;prototype%alpha_2=.002_dp
 prototype%lambda_1=.004_dp;prototype%lambda_2=.001_dp
 prototype%threshold_lambda=1000;prototype%compute_score=.true.
 endif
 type is(huber_regressor);prototype%warm_start=variant==1
 class is(tweedie_regressor)
 prototype%alpha=.03_dp;prototype%tol=1.e-10_dp;prototype%max_iter=400
 prototype%warm_start=variant==1
 if(profile>=2)prototype%solver='newton-cholesky'
 end select
 if(variant==1)then
 call prototype%fit(x(:14,:),1.3_dp*clean(:14,1));before=prototype%predict(x)
 model%is_data_valid=>valid_data;model%is_estimator_valid=>valid_model
 call model%set_min_samples(.3_dp)
 else
 call model%set_min_samples(8)
 endif
 allocate(model%base_estimator,source=prototype)
 if(weighted==1)weight=w
 model%residual_threshold=.18_dp;model%max_trials=60;model%random_state=seed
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
 select case(storage)
 case(0);vector=model%predict(x)
 case(1);vector=model%predict(csr_from_dense(x))
 case(2);vector=model%predict(csc_from_csr(csr_from_dense(x)))
 end select
 select type(fitted=>model%base_estimator_)
 class is(linear_regression)
 coef=fitted%coef_;bias=fitted%intercept_
 end select
 write(*,'(*(i0,1x))')merge(1,0,model%inlier_mask_)
 write(*,'(*(i0,1x))')model%n_trials_,model%n_skips_no_inliers_,model%n_skips_invalid_data_,model%n_skips_invalid_model_,model%min_samples_,model%n_features_in_,model%n_targets_
 write(*,'(*(es25.16e3,1x))')prediction,score,weighted_score,coef,bias,vector
 if(variant==1)then
 after=prototype%predict(x);call require(all(before==after),'RANSAC refitted its direct prototype')
 write(*,'(*(es25.16e3,1x))')before,after
 endif
contains
 logical function valid_data(values,target)result(ok)
 real(dp),intent(in)::values(:,:),target(:,:)
 ok=sum(values(:,1))/size(values,1)<.4_dp
 end function
 logical function valid_model(candidate,values,target)result(ok)
 class(*),intent(in)::candidate
 real(dp),intent(in)::values(:,:),target(:,:)
 ok=.false.
 select type(candidate)
 class is(linear_regression);ok=allocated(candidate%coef_)
 end select
 ok=ok.and.sum(values(:,2))/size(values,1)<.15_dp
 end function
end program
