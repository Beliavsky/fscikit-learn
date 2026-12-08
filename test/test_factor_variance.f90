program test_factor_variance
  use sklearn_common,only:dp,require
  use sklearn_factor_analysis,only:factor_analysis
  implicit none
  type(factor_analysis)::model
  real(dp)::x(3,2)
  integer::method
  x(:,1)=[0._dp,2._dp,4._dp]+1.e16_dp
  x(:,2)=[0._dp,6._dp,2._dp]+1.e16_dp
  do method=1,2
    model=factor_analysis();model%n_components=0;model%max_iter=1
    if(method==2)model%svd_method='randomized'
    call model%fit(x)
    call require(maxval(abs(model%noise_variance_-[8._dp/3,56._dp/9]))<1.e-12_dp, &
      'FA variance recenters residual mean at large offsets')
  end do
  print *,'factor variance native passed'
end program
