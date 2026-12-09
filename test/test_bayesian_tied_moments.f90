program test_bayesian_tied_moments
  use sklearn_common,only:dp,require
  use sklearn_bayesian_moments,only:bayesian_tied_covariance,bayesian_gaussian_statistics
  implicit none
  real(dp)::identity(2,2),xk(2,2),cov(2,2),other(2,2),degrees
  real(dp)::x(3,2),resp(3,2),nk(2),means(2,2),sk(2,2,2)
  x=reshape([1._dp,3._dp,5._dp,2._dp,4._dp,6._dp],[3,2])
  resp=reshape([1._dp,1._dp,0._dp,0._dp,0._dp,1._dp],[3,2])
  call bayesian_gaussian_statistics(x,resp,.1_dp,'full',nk,means,sk)
  call require(maxval(abs(nk-[2._dp,1._dp]))<3.e-15_dp,'Gaussian counts retain epsilon floor')
  call require(maxval(abs(means(1,:)-[2._dp,3._dp]))<1.e-13_dp,'Gaussian weighted means')
  call require(abs(sk(1,1,1)-1.1_dp)<1.e-13_dp.and.abs(sk(1,2,1)-1)<1.e-13_dp, &
    'Gaussian weighted full covariance identity')
  call require(maxval(abs(sk(:,:,2)-reshape([.1_dp,0._dp,0._dp,.1_dp],[2,2])))<1.e-13_dp, &
    'Gaussian single-observation regularization')
  identity=0;identity(1,1)=1;identity(2,2)=1;xk=identity
  call bayesian_tied_covariance(identity,identity,[2._dp,4._dp],[3._dp,5._dp], &
    1._dp,3._dp,xk,[0._dp,0._dp],cov,degrees)
  call require(degrees==6,'tied Wishart degrees use component mean count')
  call require(abs(cov(1,1)-13._dp/18)<2.e-15_dp.and.abs(cov(2,2)-11._dp/15)<2.e-15_dp, &
    'tied Wishart independent diagonal calculation')
  call require(cov(1,2)==0.and.cov(2,1)==0,'tied Wishart orthogonal means')
  call bayesian_tied_covariance(identity,identity,[4._dp,2._dp],[5._dp,3._dp], &
    1._dp,3._dp,xk(2:1:-1,:),[0._dp,0._dp],other,degrees)
  call require(maxval(abs(cov-other))<2.e-15_dp,'tied Wishart component permutation identity')
  print *,'Bayesian tied moments native passed'
end program
