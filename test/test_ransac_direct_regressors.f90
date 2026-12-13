program test_ransac_direct_regressors
 use sklearn,only:dp,ransac_regressor,bayesian_ridge,ard_regression,huber_regressor, &
 tweedie_regressor,poisson_regressor,gamma_regressor,linear_regression,csr_from_dense
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(bayesian_ridge)::bayes
 type(ard_regression)::ard
 type(huber_regressor)::huber
 type(tweedie_regressor)::tweedie
 type(poisson_regressor)::poisson
 type(gamma_regressor)::gamma
 real(dp)::x(36,3),y(36)
 integer::i,j
 do j=1,3
 do i=1,36;x(i,j)=sin(.31_dp*i*j);enddo
 enddo
 y=exp(.15_dp*x(:,1)-.1_dp*x(:,3))+1
 huber%warm_start=.true.;huber%max_iter=300
 tweedie%power=1.5_dp;tweedie%link='log';tweedie%warm_start=.true.
 poisson%warm_start=.true.;gamma%warm_start=.true.
 call exercise(bayes,.false.);call exercise(ard,.false.);call exercise(huber,.true.)
 call exercise(tweedie,.true.);call exercise(poisson,.true.);call exercise(gamma,.true.)
 print *,'Direct Bayesian, ARD, Huber and GLM RANSAC bases passed'
contains
 subroutine exercise(base,sparse)
 class(linear_regression),intent(inout)::base
 logical,intent(in)::sparse
 type(ransac_regressor)::model
 real(dp)::before(36),after(36)
 real(dp),allocatable::prediction(:,:)
 call base%fit(x,2*y);before=base%predict(x)
 allocate(model%base_estimator,source=base)
 call model%set_min_samples(12);model%residual_threshold=10;model%max_trials=1
 if(sparse)then
 call model%fit(csr_from_dense(x),y)
 prediction=model%predict_matrix(csr_from_dense(x))
 else
 call model%fit(x,y);prediction=model%predict_matrix(x)
 endif
 after=base%predict(x)
 call require(all(before==after),'RANSAC changed its fitted direct prototype')
 call require(all(ieee_is_finite(prediction)).and.size(prediction,2)==1,'invalid direct RANSAC prediction')
 call require(count(model%inlier_mask_)==36,'direct RANSAC base lost clear inliers')
 call require(maxval(abs(prediction(:,1)-before))>.1_dp,'RANSAC reused old prototype fit')
 end subroutine
end program
