program test_ridge_preprocess
  use sklearn_common,only:dp,require
  use sklearn_ridge_preprocess,only:ridge_target_mean,ridge_dense_means
  implicit none
  real(dp)::y(8)=[1.e16_dp,1._dp,-1.e16_dp,1._dp,1._dp,1._dp,1._dp,1._dp]
  real(dp)::w(8)=[1._dp,2._dp,1._dp,2._dp,1._dp,2._dp,1._dp,2._dp]
  real(dp)::x(8,2),before(8,2)
  real(dp),allocatable::mean(:)
  call require(ridge_target_mean(y)==.5_dp,'contiguous target uses NumPy pairwise cancellation order')
  call require(ridge_target_mean(y,w)==5._dp/6,'weighted target uses pairwise products and weight sum')
  x(:,1)=y;x(:,2)=1;before=x
  mean=ridge_dense_means(x)
  call require(all(mean==[.625_dp,1._dp]),'multi-column dense axis-zero uses sequential sample order')
  mean=ridge_dense_means(x(:,:1))
  call require(mean(1)==.5_dp,'single dense column uses contiguous pairwise reduction')
  call require(all(x==before),'dense means preserve caller storage')
  print *,'Ridge preprocessing contiguous targets, weighted reductions and dense layout: PASS'
end program
