program test_ridge_eigen_diagonal
  use sklearn_common,only:dp,require
  use sklearn_ridge_eigen_diagonal,only:ridge_eigen_diagonal
  implicit none
  real(dp)::q(8,8),single(1,8),empty(3,0)
  real(dp)::weights(8)=[1.e16_dp,1._dp,-1.e16_dp,1._dp,1._dp,1._dp,1._dp,1._dp]
  real(dp),allocatable::diagonal(:)
  q=1;single=1
  diagonal=ridge_eigen_diagonal(q,weights)
  call require(all(diagonal==5),'F-factor rows use strided sequential summation')
  diagonal=ridge_eigen_diagonal(single,weights)
  call require(diagonal(1)==4,'singleton row uses contiguous pairwise summation')
  diagonal=ridge_eigen_diagonal(empty,[real(dp)::])
  call require(size(diagonal)==3.and.all(diagonal==0),'empty eigen contraction is zero')
  call require(all(q==1).and.all(single==1),'eigen diagonal preserves caller factors')
  print *,'Ridge eigen diagonal F/contiguous reduction, cancellation, empty input and preservation: PASS'
end program
