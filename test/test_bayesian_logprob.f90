program test_bayesian_logprob
  use sklearn_common,only:dp,require
  use sklearn_bayesian_moments,only:bayesian_gaussian_log_prob
  implicit none
  real(dp)::x(3,2),means(1,2),chol(2,2,1),want(3),values(3,1)
  real(dp),allocatable::empty(:,:)
  integer::kind
  character(9),parameter::types(4)=[character(9)::'full','tied','diag','spherical']
  x=reshape([0._dp,1._dp,0._dp,0._dp,0._dp,2._dp],[3,2]);means=0;chol=0
  chol(1,1,1)=1;chol(2,2,1)=1
  want=-log(2*acos(-1._dp))-.5_dp*[0._dp,1._dp,4._dp]
  do kind=1,4
    values=bayesian_gaussian_log_prob(x,means,chol,trim(types(kind)))
    call require(maxval(abs(values(:,1)-want))<2.e-14_dp,'Gaussian identity-covariance density')
    empty=bayesian_gaussian_log_prob(x(:0,:),means,chol,trim(types(kind)))
    call require(all(shape(empty)==[0,1]),'internal Gaussian probability empty-query shape')
  enddo
  call require(all(x(:,1)==[0._dp,1._dp,0._dp]),'Gaussian probability preserves query data')
  print *,'Bayesian Gaussian probability native passed'
end program
