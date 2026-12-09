program test_bayesian_covariance
  use sklearn_common,only:dp,require
  use sklearn_bayesian_moments,only:bayesian_wishart_covariances
  implicit none
  real(dp)::identity(2,2),sk(2,2,2),xk(2,2),cov(2,2,2),other(2,2,2),degrees(2)
  identity=0;identity(1,1)=1;identity(2,2)=1;sk=spread(identity,3,2);xk=identity
  call bayesian_wishart_covariances(identity,sk,[2._dp,4._dp],[3._dp,5._dp], &
    1._dp,3._dp,xk,[0._dp,0._dp],'full',cov,degrees)
  call require(all(degrees==[5._dp,7._dp]),'full Wishart degrees are per component')
  call require(abs(cov(1,1,1)-11._dp/15)<2.e-15_dp.and.abs(cov(2,2,1)-.6_dp)<2.e-15_dp, &
    'full Wishart independent first-component identity')
  call require(abs(cov(1,1,2)-5._dp/7)<2.e-15_dp.and.abs(cov(2,2,2)-29._dp/35)<2.e-15_dp, &
    'full Wishart independent second-component identity')
  call bayesian_wishart_covariances(identity,sk,[2._dp,4._dp],[3._dp,5._dp], &
    1._dp,3._dp,xk,[0._dp,0._dp],'diag',other,degrees)
  call require(maxval(abs(cov-other))<2.e-15_dp,'diagonal Wishart matches orthogonal full case')
  call bayesian_wishart_covariances(identity,sk,[2._dp,4._dp],[3._dp,5._dp], &
    1._dp,3._dp,xk,[0._dp,0._dp],'spherical',other,degrees)
  call require(abs(other(1,1,1)-2._dp/3)<2.e-15_dp.and.abs(other(2,2,2)-27._dp/35)<2.e-15_dp, &
    'spherical Wishart independent identities')
  call require(all(other(1,2,:)==0).and.all(other(2,1,:)==0),'spherical covariance keeps off-diagonal zeros')
  print *,'Bayesian covariance native passed'
end program
