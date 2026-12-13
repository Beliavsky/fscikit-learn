program test_ransac_nonfinite
 use sklearn,only:dp,ransac_regressor,pipeline,function_transformer,dummy_regressor,csr_from_dense,csc_from_csr
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_finite
 implicit none
 type(ransac_regressor)::model
 type(pipeline)::base
 type(function_transformer)::identity
 type(dummy_regressor)::dummy
 real(dp)::x(24,3),y(24)
 real(dp),allocatable::prediction(:,:)
 integer::i,j
 do j=1,3
 do i=1,24
 x(i,j)=sin(.31_dp*i*j)
 enddo
 enddo
 y=1+.05_dp*x(:,1)
 x(2,1)=ieee_value(0._dp,ieee_quiet_nan);x(3,2)=ieee_value(0._dp,ieee_positive_inf)
 identity%accept_sparse=.true.
 allocate(base%steps(2));base%steps(1)%name='identity';allocate(base%steps(1)%model,source=identity)
 base%steps(2)%name='reg';allocate(base%steps(2)%model,source=dummy)
 allocate(model%base_estimator,source=base);call model%set_min_samples(8)
 model%residual_threshold=.2_dp;model%max_trials=20
 call model%fit(csc_from_csr(csr_from_dense(x)),y)
 prediction=model%predict_matrix(csc_from_csr(csr_from_dense(x)))
 call require(all(ieee_is_finite(prediction)).and.count(model%inlier_mask_)==24,'RANSAC blocked feature-ignoring estimator data')
 print *,'RANSAC delegated nonfinite validation smoke passed'
end program
