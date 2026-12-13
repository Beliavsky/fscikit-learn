program test_ransac_svm_quantile
 use sklearn,only:dp,ransac_regressor,svr,nu_svr,linear_svr,quantile_regressor,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_common,only:require
 implicit none
 type(svr)::epsilon_model
 type(nu_svr)::nu_model
 type(linear_svr)::linear_model
 type(quantile_regressor)::quantile
 type(legacy_random_state)::rng,expected
 real(dp)::x(25,3),y(25)
 integer::i,j,unused
 do j=1,3
 do i=1,25;x(i,j)=sin(.31_dp*i*j);enddo
 enddo
 y=.7_dp*x(:,1)-.2_dp*x(:,3)+.5_dp+.003_dp*cos([(real(i,dp),i=1,25)])
 do i=1,2
 linear_model%loss='squared_epsilon_insensitive';linear_model%dual=merge('true ','false',i==1)
 call rng%seed(19);call expected%seed(19)
 call linear_model%fit(x,y,rng_state=rng);unused=expected%integer_index(huge(1))
 call require(rng%raw_uint32()==expected%raw_uint32(),'LinearSVR did not consume its shared LIBLINEAR seed')
 call linear_model%fit(csr_from_dense(x),y,rng_state=rng);unused=expected%integer_index(huge(1))
 call require(rng%raw_uint32()==expected%raw_uint32(),'LinearSVR CSR did not continue its shared stream')
 enddo
 quantile%alpha=.02_dp;quantile%quantile=.37_dp
 call exercise(epsilon_model);call exercise(nu_model);call exercise(linear_model);call exercise(quantile)
 print *,'Direct RANSAC SVM/quantile bases and shared LinearSVR seeds passed'
contains
 subroutine exercise(base)
 class(*),intent(inout)::base
 type(ransac_regressor)::model
 real(dp),allocatable::before(:),after(:),prediction(:,:)
 select type(base)
 type is(svr);call base%fit(x,2*y);before=base%predict(x)
 type is(nu_svr);call base%fit(x,2*y);before=base%predict(x)
 type is(linear_svr);call base%fit(x,2*y);before=base%predict(x)
 type is(quantile_regressor);call base%fit(x,2*y);before=base%predict(x)
 end select
 allocate(model%base_estimator,source=base);call model%set_min_samples(8)
 model%max_trials=2;model%residual_threshold=10
 call model%fit(csr_from_dense(x),y);prediction=model%predict_matrix(csr_from_dense(x))
 select type(base)
 type is(svr);after=base%predict(x)
 type is(nu_svr);after=base%predict(x)
 type is(linear_svr);after=base%predict(x)
 type is(quantile_regressor);after=base%predict(x)
 end select
 call require(all(before==after),'RANSAC changed its SVM/quantile prototype')
 call require(count(model%inlier_mask_)==25.and.maxval(abs(prediction(:,1)-before))>.1_dp,'invalid SVM/quantile RANSAC fit')
 end subroutine
end program
