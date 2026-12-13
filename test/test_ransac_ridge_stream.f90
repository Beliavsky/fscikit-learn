program test_ransac_ridge_stream
 use sklearn,only:dp,ransac_regressor,ridge,csr_from_dense
 use sklearn_ridge_solver,only:ridge_regression,ridge_solver_options,ridge_solution
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_common,only:require
 implicit none
 type(ridge)::base
 type(ransac_regressor)::model
 type(ridge_solver_options)::options
 type(ridge_solution)::fit
 type(legacy_random_state)::rng,expected
 real(dp)::x(36,3),y(36,2)
 real(dp),allocatable::before(:,:),after(:,:),prediction(:,:)
 integer::i,j,k,unused
 do j=1,3
 do i=1,36;x(i,j)=sin(.31_dp*i*j);enddo
 enddo
 y(:,1)=.7_dp*x(:,1)-.2_dp*x(:,3);y(:,2)=.4_dp*x(:,2)+.3_dp*x(:,3)
 do k=1,2
 options%solver=merge('saga','sag ',k==1);options%max_iter=3;options%tol=0
 call rng%seed(19);call expected%seed(19)
 fit=ridge_regression(x,y,[.025_dp,.04_dp],options,rng_state=rng)
 unused=expected%integer_index(2147483646);unused=expected%integer_index(2147483646)
 call require(rng%raw_uint32()==expected%raw_uint32(),'dense Ridge did not advance the shared stream per target')
 fit=ridge_regression(csr_from_dense(x),y,[.025_dp,.04_dp],options,rng_state=rng)
 unused=expected%integer_index(2147483646);unused=expected%integer_index(2147483646)
 call require(rng%raw_uint32()==expected%raw_uint32(),'sparse Ridge did not continue its shared stream')
 base%solver=options%solver;base%max_iter=30;base%tol=1.e-5_dp;base%fit_intercept=.false.
 base%alpha_per_target=[.025_dp,.04_dp]
 call base%fit(x,2*y);before=base%predict_matrix(x)
 allocate(model%base_estimator,source=base);call model%set_min_samples(8)
 model%residual_threshold=10;model%max_trials=2
 call model%fit(csr_from_dense(x),y);prediction=model%predict_matrix(csr_from_dense(x))
 after=base%predict_matrix(x)
 call require(all(before==after),'RANSAC changed its stochastic Ridge prototype')
 call require(count(model%inlier_mask_)==36.and.maxval(abs(prediction-before))>.1_dp,'invalid stochastic Ridge RANSAC fit')
 deallocate(model%base_estimator)
 enddo
 print *,'Shared Ridge SAG/SAGA streams and RANSAC bases passed'
end program
