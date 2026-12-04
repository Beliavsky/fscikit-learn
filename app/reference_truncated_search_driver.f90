program reference_truncated_search_driver
  use sklearn,only:dp,truncated_svd,ridge,pipeline,grid_search_cv,param
  implicit none
  type(truncated_svd)::reducer
  type(ridge)::regressor
  type(pipeline)::chain
  type(grid_search_cv)::search
  real(dp)::x(72,6),y(72)
  real(dp),allocatable::prediction(:)
  integer::i,j
  do j=1,6
    do i=1,72
      x(i,j)=j*(sin(.13_dp*i*j)+.1_dp*j*cos(.07_dp*i)+.001_dp*i*j)
    end do
  end do
  do i=1,72
    y(i)=2*x(i,1)-x(i,2)+.3_dp*x(i,3)+.01_dp*sin(real(i,dp))
  end do
  reducer%algorithm='arpack';reducer%n_components=2;reducer%random_state=7;reducer%tol=.001_dp
  call reducer%fit(x);regressor%alpha=.3_dp
  allocate(chain%steps(2));chain%steps(1)%name='reduce';chain%steps(2)%name='model'
  allocate(chain%steps(1)%model,source=reducer);allocate(chain%steps(2)%model,source=regressor)
  allocate(search%estimator,source=chain);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(3))
  search%param_grid(1)%axes(1)%name='reduce__n_components'
  search%param_grid(1)%axes(1)%values=[param(1),param(2),param(3)]
  search%param_grid(1)%axes(2)%name='model__alpha'
  search%param_grid(1)%axes(2)%values=[param(.3_dp),param(2._dp)]
  search%param_grid(1)%axes(3)%name='reduce__algorithm'
  search%param_grid(1)%axes(3)%values=[param('arpack')]
  search%cv=3;search%scoring='neg_mean_squared_error';search%return_train_score=.true.
  call search%fit(x,y);prediction=search%predict(x)
  write(*,*)search%best_index_,search%best_score_
  write(*,*)search%cv_results_%split_test_score
  write(*,*)search%cv_results_%split_train_score
  write(*,*)search%cv_results_%mean_test_score
  write(*,*)search%cv_results_%rank_test_score
  write(*,*)prediction
end program
