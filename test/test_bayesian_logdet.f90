program test_bayesian_logdet
  use sklearn_common,only:dp,require
  use sklearn_bayesian_moments,only:bayesian_precision_logdet
  implicit none
  real(dp)::a(3,3,2),values(2)
  integer::c,j
  a=0
  do c=1,2
    do j=1,3
      a(j,j,c)=2._dp**j
    enddo
  enddo
  call bayesian_precision_logdet(a,'full',values)
  call require(all(abs(values-6*log(2._dp))<2.e-15_dp),'full precision diagonal log determinant')
  call bayesian_precision_logdet(a,'diag',values)
  call require(all(abs(values-6*log(2._dp))<2.e-15_dp),'diagonal precision log determinant')
  do c=1,2
    do j=1,3
      a(j,j,c)=2
    enddo
  enddo
  call bayesian_precision_logdet(a,'spherical',values)
  call require(all(values==3*log(2._dp)),'spherical precision determinant is scaled scalar logarithm')
  print *,'Bayesian precision logdet native passed'
end program
