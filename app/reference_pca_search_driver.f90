program reference_pca_search_driver
  use sklearn,only:dp,pca,ridge,pipeline,grid_search_cv,param
  use sklearn_common,only:require
  implicit none
  type(pca)::reducer
  type(ridge)::regressor
  type(pipeline)::chain
  type(grid_search_cv)::search
  type::fit_trace
    real(dp),allocatable::mean(:),components(:,:),variance(:),coef(:)
    real(dp)::intercept=0
    integer::samples=0
  end type
  type(fit_trace)::trace(19)
  character(64)::option
  real(dp)::x(72,6),y(72)
  real(dp),allocatable::predicted(:)
  integer::i,j,fit_calls=0
  call get_command_argument(1,option)
  do j=1,6
    do i=1,72
      x(i,j)=sin(.13_dp*i*j)+.1_dp*j*cos(.07_dp*i)+.001_dp*i*j
      if(trim(option)=='--well-separated')x(i,j)=x(i,j)*real(j,dp)
    end do
  end do
  do i=1,72
    y(i)=2*x(i,1)-x(i,2)+.3_dp*x(i,3)+.01_dp*sin(real(i,dp))
  end do
  reducer%svd_solver='arpack';reducer%n_components=2;reducer%random_state=7
  call reducer%fit(x);regressor%alpha=.3_dp
  allocate(chain%steps(2));chain%steps(1)%name='reduce';chain%steps(2)%name='model'
  allocate(chain%steps(1)%model,source=reducer);allocate(chain%steps(2)%model,source=regressor)
  allocate(search%estimator,source=chain);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(3))
  search%param_grid(1)%axes(1)%name='reduce__n_components'
  search%param_grid(1)%axes(1)%values=[param(1),param(2),param(3)]
  search%param_grid(1)%axes(2)%name='reduce__tol'
  search%param_grid(1)%axes(2)%values=[param(0._dp),param(1.e-8_dp)]
  search%param_grid(1)%axes(3)%name='reduce__svd_solver'
  search%param_grid(1)%axes(3)%values=[param('arpack')]
  search%cv=3;search%scoring='neg_mean_squared_error';search%return_train_score=.true.
  search%fit_func=>fit_pipeline
  call search%fit(x,y);predicted=search%predict(x)
  write(*,*)search%best_index_,search%best_score_
  write(*,*)search%cv_results_%split_test_score
  write(*,*)search%cv_results_%split_train_score
  write(*,*)search%cv_results_%mean_test_score
  write(*,*)search%cv_results_%rank_test_score
  write(*,*)predicted
  write(*,*)fit_calls
  do i=1,fit_calls
    write(*,*)trace(i)%samples,size(trace(i)%coef)
    write(*,*)trace(i)%mean
    write(*,*)trace(i)%components
    write(*,*)trace(i)%variance
    write(*,*)trace(i)%coef
    write(*,*)trace(i)%intercept
  end do
contains
  subroutine fit_pipeline(estimator,features,yr,yi,sample_weight)
    class(*),intent(inout)::estimator
    real(dp),intent(in)::features(:,:)
    real(dp),optional,intent(in)::yr(:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    call require(present(yr),'PCA search trace requires regression targets')
    fit_calls=fit_calls+1;call require(fit_calls<=size(trace),'unexpected PCA search fit count')
    select type(estimator)
    type is(pipeline)
      call estimator%fit(features,yr,sample_weight)
      select type(reducer=>estimator%steps(1)%model)
      type is(pca)
        trace(fit_calls)%mean=reducer%mean_;trace(fit_calls)%components=reducer%components_
        trace(fit_calls)%variance=reducer%explained_variance_;trace(fit_calls)%samples=size(features,1)
      end select
      select type(regressor=>estimator%steps(2)%model)
      type is(ridge)
        trace(fit_calls)%coef=regressor%coef_;trace(fit_calls)%intercept=regressor%intercept_
      end select
    class default
      call require(.false.,'PCA search trace requires Pipeline')
    end select
  end subroutine
end program
