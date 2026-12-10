program test_ridge_thin_svd
  use sklearn,only:dp,ridge_regression,ridge_solver_options,ridge_solution,ridge,ridge_classifier
  use sklearn_common,only:require
  use,intrinsic::ieee_exceptions,only:ieee_overflow,ieee_get_halting_mode
  implicit none
  type(ridge_solver_options)::options
  type(ridge_solution)::fit
  type(ridge)::regressor
  type(ridge_classifier)::classifier
  real(dp),allocatable::x(:,:),targets(:,:),expected(:,:)
  real(dp)::means(2),weights(8),scalar_x(1,1),scalar_y(1)
  integer::i,labels(8)
  logical::halting_before,halting_after
  allocate(x(8,100000),targets(8,2),expected(2,100000));x=0;expected=0;weights=2
  do i=1,8
    x(i,i)=1;labels(i)=mod(i,2)
    targets(i,:)=[sin(real(i,dp)),-2*sin(real(i,dp))]
    expected(1,i)=targets(i,1);expected(2,i)=targets(i,2)*2/2.5_dp
  enddo
  options%solver='svd'
  fit=ridge_regression(x,targets,[0._dp,.5_dp],options,weights)
  call require(maxval(abs(fit%coefficients-expected))<1.e-11_dp,'wide weighted multi-target SVD coefficient identity')
  call require(fit%solver=='svd'.and.all(fit%n_iter==-1),'SVD solver and absent iteration metadata')
  regressor%solver='svd';regressor%alpha_per_target=[.7_dp,1.1_dp]
  means=sum(targets,dim=1)/8;expected=0
  do i=1,8
    expected(:,i)=(targets(i,:)-means)/(1+regressor%alpha_per_target/2)
  enddo
  call regressor%fit(x,targets,sample_weight=2._dp)
  call require(maxval(abs(regressor%coef_matrix_-expected))<1.e-11_dp,'wide centered estimator with per-target penalties')
  call require(maxval(abs(regressor%intercepts_-means))<1.e-12_dp,'wide centered estimator intercept identity')
  expected=0
  do i=1,8
    expected(1,i)=real(2*labels(i)-1,dp)/(1+.7_dp/2)
  enddo
  classifier%solver='svd';classifier%alpha=.7_dp;call classifier%fit(x,labels,2._dp)
  call require(maxval(abs(classifier%coef_(1,:)-expected(1,:)))<1.e-11_dp,'wide weighted classifier coefficient identity')
  call require(classifier%score(x,labels)==1,'wide SVD classifier predicts training labels')
  ! The Source cutoff is absolute, even when the feature count is large.
  x(8,8)=1.e-12_dp
  fit=ridge_regression(x,targets(:,1),0._dp,options)
  call require(abs(fit%coefficients(1,8)*1.e-12_dp-targets(8,1))<1.e-12_dp,'small nonzero singular value survives absolute cutoff')
  scalar_x=1.e200_dp;scalar_y=1
  call ieee_get_halting_mode(ieee_overflow,halting_before)
  fit=ridge_regression(scalar_x,scalar_y,0._dp,options)
  call ieee_get_halting_mode(ieee_overflow,halting_after)
  call require(all(fit%coefficients==0),'Source scalar extreme-scale spectral division')
  call require(halting_before.eqv.halting_after,'SVD restores caller IEEE halting mode')
  scalar_x=1.e-16_dp
  fit=ridge_regression(scalar_x,scalar_y,0._dp,options)
  call require(all(fit%coefficients==0),'Source absolute cutoff discards subthreshold scalar')
  print *,'Thin Ridge SVD fits 100000 features with weighted multi-target and classifier identities, absolute cutoff and scalar guards'
end program
