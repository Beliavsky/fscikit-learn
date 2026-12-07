program test_composition_linear_controls
  use sklearn_common,only:dp,require
  use sklearn_compose,only:transformed_target_regressor
  use sklearn_linear_model,only:ridge,linear_regression,elastic_net
  use sklearn_preprocessing,only:standard_scaler
  use sklearn_pipeline,only:pipeline
  implicit none
  type(transformed_target_regressor)::model
  type(ridge)::base,direct
  type(linear_regression)::positive,direct_positive
  type(elastic_net)::coordinate,direct_coordinate
  type(standard_scaler)::scale,target_scale
  type(pipeline)::workflow
  real(dp)::x(24,4),y(24,2),weights(24)
  real(dp),allocatable::z(:,:),expected(:,:),prediction(:,:),v(:)
  integer::i
  character(32)::mode
  call get_command_argument(1,mode)
  do i=1,24
    x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),real(mod(i,7),dp)/7,cos(.7_dp*i)]
  end do
  y(:,1)=2*x(:,1)-x(:,2)+.7_dp*x(:,3)+.1_dp*x(:,4)
  y(:,2)=-x(:,1)+3*x(:,2)-.3_dp*x(:,3)+2
  weights=[(real(mod(i,5)+1,dp),i=1,24)];weights(:3)=0
  base%solver='lsqr';base%max_iter=1;base%tol=1.e-14_dp;base%alpha=.3_dp
  if(trim(mode)=='invalid_solver')then
    base%positive=.true.;base%solver='svd'
  else if(trim(mode)=='invalid_lbfgs')then
    base%positive=.false.;base%solver='lbfgs'
  end if
  allocate(model%regressor,source=base);allocate(model%transformer,source=scale)
  call model%fit(x,y,weights)
  if(len_trim(mode)>0)error stop 'expected linear-control guard did not run'
  call target_scale%fit(y);z=target_scale%transform(y)
  direct=base;call direct%fit(x,z,weights)
  select type(fitted=>model%regressor_)
  type is(ridge)
    call require(fitted%solver_=='lsqr'.and.all(fitted%n_iter_==1),'target Ridge solver/iteration controls')
    call require(maxval(abs(fitted%coef_matrix_-direct%coef_matrix_))<1.e-13_dp,'joint target Ridge coefficient controls')
  class default
    error stop 'joint target Ridge must retain one fitted model'
  end select
  expected=target_scale%inverse_transform(direct%predict_matrix(x));prediction=model%predict_matrix(x)
  call require(maxval(abs(prediction-expected))<1.e-12_dp,'target Ridge inverse prediction')
  deallocate(model%regressor);base%solver='svd';base%max_iter=-1;base%alpha_per_target=[.01_dp,20._dp]
  allocate(model%regressor,source=base);call model%fit(x,y,weights)
  direct=base;call direct%fit(x,z,weights)
  expected=target_scale%inverse_transform(direct%predict_matrix(x))
  call require(maxval(abs(model%predict_matrix(x)-expected))<1.e-12_dp,'per-target Ridge penalties survive target transformation')
  deallocate(model%regressor);positive%positive=.true.;direct_positive=positive
  allocate(model%regressor,source=positive);call model%fit(x,y,weights)
  call direct_positive%fit(x,z,weights)
  expected=target_scale%inverse_transform(direct_positive%predict_matrix(x))
  call require(maxval(abs(model%predict_matrix(x)-expected))<1.e-11_dp,'target OLS positivity')
  select type(fitted=>model%regressor_)
  type is(linear_regression)
    call require(all(fitted%coef_matrix_>=0),'positive target OLS coefficients')
  end select
  if(allocated(base%alpha_per_target))deallocate(base%alpha_per_target)
  base%solver='lsqr';base%max_iter=1;base%positive=.false.
  allocate(workflow%steps(1));workflow%steps(1)%name='regression';allocate(workflow%steps(1)%model,source=base)
  call workflow%fit(x,y(:,1),weights);direct=base;call direct%fit(x,y(:,1),weights)
  v=workflow%predict(x)
  call require(maxval(abs(v-direct%predict(x)))<1.e-13_dp,'Pipeline honors scalar Ridge solver controls')
  select type(fitted=>workflow%steps(1)%model)
  type is(ridge)
    call require(fitted%solver_=='lsqr'.and.all(fitted%n_iter_==1),'Pipeline exposes actual Ridge solver state')
  end select
  deallocate(workflow%steps(1)%model);coordinate%alpha=.03_dp;coordinate%l1_ratio=.4_dp
  coordinate%warm_start=.true.;coordinate%max_iter=1;coordinate%tol=1.e-14_dp;direct_coordinate=coordinate
  allocate(workflow%steps(1)%model,source=coordinate)
  do i=1,2
    call workflow%fit(x,y(:,1),weights);call direct_coordinate%fit(x,y(:,1),weights)
    call require(maxval(abs(workflow%predict(x)-direct_coordinate%predict(x)))<1.e-13_dp,'weighted Pipeline coordinate warm start')
  end do
  print *,'composition linear controls PASS'
end program
