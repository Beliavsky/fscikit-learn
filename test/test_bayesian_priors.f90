program test_bayesian_priors
  use sklearn_common,only:dp,require
  use sklearn_bayesian_moments,only:bayesian_data_priors
  implicit none
  real(dp)::x(3,2),mean(2),cov(2,2),only_mean(2)
  x=reshape([1._dp,3._dp,5._dp,2._dp,4._dp,6._dp],[3,2])
  call bayesian_data_priors(x,'full',mean,cov)
  call require(all(mean==[3._dp,4._dp]),'data prior means')
  call require(all(cov==4),'data covariance sample normalization')
  call bayesian_data_priors(x,'tied',only_mean)
  call require(all(only_mean==mean),'optional covariance preserves mean-only calculation')
  call bayesian_data_priors(x,'diag',mean,cov)
  call require(cov(1,1)==4.and.cov(2,2)==4.and.cov(1,2)==0.and.cov(2,1)==0,'diagonal prior')
  call bayesian_data_priors(x,'spherical',mean,cov)
  call require(cov(1,1)==4.and.cov(2,2)==4,'spherical prior averages sample variances')
  x=2
  call bayesian_data_priors(x,'full',mean,cov)
  call require(all(mean==2).and.all(cov==0),'constant features yield zero default covariance prior')
  print *,'Bayesian data priors native passed'
end program
