program test_ransac_bases
 use sklearn,only:dp,ransac_regressor,ridge,pipeline,standard_scaler,frozen_estimator
 use sklearn_common,only:require
 use sklearn_linear_model,only:reset_ransac_fit
 implicit none
 type(ransac_regressor),target::model
 type(ridge)::reg
 type(pipeline)::base
 type(standard_scaler)::scale
 type(frozen_estimator)::frozen
 real(dp)::x(36,3),y(36)
 real(dp),allocatable::prediction(:)
 integer::i,j
 do j=1,3
 do i=1,36
 x(i,j)=sin(i*j*.31_dp)+cos(i*(j+1)*.17_dp)
 enddo
 enddo
 y=2*x(:,1)-3*x(:,3);y(5::5)=y(5::5)+8
 reg%alpha=.1_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 allocate(base%steps(2));base%steps(1)%name='scale';allocate(base%steps(1)%model,source=scale)
 base%steps(2)%name='reg';allocate(base%steps(2)%model,source=reg)
 allocate(model%base_estimator,source=base);call model%set_min_samples(8)
 model%residual_threshold=.3_dp;model%max_trials=40;call model%fit(x,y)
 prediction=model%predict(x)
 call require(count(model%inlier_mask_)>=28,'configured RANSAC lost separated inliers')
 select type(fitted=>model%base_estimator_)
 type is(pipeline)
 call require(fitted%is_fitted(),'configured RANSAC lost fitted Pipeline')
 class default
 error stop 'configured RANSAC lost actual fitted estimator type'
 end select
 call frozen%set_params(model);call require(frozen%is_fitted().and.frozen%bridge_features()==3,'frozen RANSAC fitted metadata')
 call reset_ransac_fit(model)
 call require(.not.allocated(model%base_estimator_).and..not.allocated(model%inlier_mask_),'RANSAC constructor reset retained fit')
 call require(allocated(model%base_estimator),'RANSAC constructor reset lost base estimator')
 print *,'configured RANSAC smoke passed'
end program
