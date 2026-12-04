program successive_halving_example
  use sklearn,only:dp,ridge,halving_grid_search_cv,param
  implicit none
  type(halving_grid_search_cv)::search
  type(ridge)::base
  real(dp)::x(72,2),y(72)
  real(dp),allocatable::prediction(:)
  integer::i
  do i=1,72
    x(i,:)=[real(i,dp)/20,sin(real(i,dp))]
  end do
  y=1+2*x(:,1)-.5_dp*x(:,2)
  allocate(search%estimator,source=base)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='alpha'
  search%param_grid(1)%axes(1)%values=[param(.0001_dp),param(.01_dp),param(.1_dp), &
    param(.5_dp),param(1._dp),param(3._dp),param(10._dp),param(30._dp),param(100._dp)]
  search%cv=3;search%factor=3;search%min_resources=8;search%random_state=7
  search%scoring='neg_mean_squared_error'
  call search%fit(x,y)
  prediction=search%predict(x)
  print *,search%n_candidates_ ! 9, 3, 1
  print *,search%n_resources_  ! 8, 24, 72
  print *,size(prediction)    ! 72
end program
