program test_gaussian_shared_numerics
  use sklearn_common,only:dp,require
  use sklearn_mixture,only:gaussian_mixture
  implicit none
  type(gaussian_mixture)::model
  real(dp)::x(6,2),query(1,2),delta(2),density,quadratic,precision(2,2)
  real(dp),allocatable::scores(:)
  integer::i,c
  do i=1,6
    x(i,:)=[real(i,dp),real(mod(i,3),dp)]
  enddo
  query(1,:)=[.2_dp,.7_dp];precision=reshape([4._dp,1._dp,1._dp,2._dp],[2,2])
  model%n_components=2;model%max_iter=1;model%covariance_type='full'
  call model%fit(x)
  model%max_iter=0
  model%weights_init=[.25_dp,.75_dp]
  model%means_init=reshape([0._dp,1._dp,0._dp,1._dp],[2,2])
  model%precisions_init=spread(precision,3,2)
  call model%fit(x)
  do c=1,2
    call require(maxval(abs(model%precisions_(:,:,c)-precision))<2.e-14_dp,'explicit SPD precision initialization')
  enddo
  density=0
  do c=1,2
    delta=query(1,:)-model%means_init(c,:)
    quadratic=dot_product(delta,matmul(precision,delta))
    density=density+model%weights_init(c)*sqrt(7._dp)/(2*acos(-1._dp))*exp(-.5_dp*quadratic)
  enddo
  scores=model%score_samples(query)
  call require(abs(scores(1)-log(density))<2.e-14_dp,'Gaussian score agrees with independent density')
  print *,'Gaussian shared numerics native passed'
end program
