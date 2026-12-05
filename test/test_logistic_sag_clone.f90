program test_logistic_sag_clone
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:logistic_regression
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_search_adapters,only:set_search_params,reset_search_clone
  use sklearn_parameter_space,only:parameter_set,parameter_item,param
  use sklearn_search,only:grid_search_cv
  implicit none
  type(logistic_regression)::model,copy
  type(parameter_set)::parameters
  type(grid_search_cv)::search
  real(dp)::x(48,3)
  real(dp),allocatable::before(:,:)
  integer::y(48),i
  do i=1,48
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5];y(i)=mod(i,2)
  end do
  parameters%items=[parameter_item('solver',param('saga')),parameter_item('penalty',param('elasticnet')), &
    parameter_item('l1_ratio',param(.37_dp)),parameter_item('random_state',param(17))]
  call set_search_params(model,parameters)
  call require(model%l1_ratio==.37_dp.and.model%random_state==17.and.model%penalty=='elasticnet','typed SAGA elastic-net parameters')
  model%max_iter=1000;model%tol=1.e-7_dp;model%warm_start=.true.;call model%fit(x,y);before=model%coef_
  copy=model;call reset_sgd_fit(copy)
  call require(.not.allocated(copy%coef_).and.copy%l1_ratio==.37_dp.and.copy%random_state==17,'constructor clone preserves ratio and clears fit')
  copy=model;call reset_search_clone(copy)
  call require(.not.allocated(copy%coef_).and.copy%l1_ratio==.37_dp.and.copy%penalty=='elasticnet','search clone preserves elastic-net controls')
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  search%param_grid(1)%axes(1)%name='l1_ratio';search%param_grid(1)%axes(1)%values=[param(0._dp),param(.37_dp),param(1._dp)]
  search%param_grid(1)%axes(2)%name='C';search%param_grid(1)%axes(2)%values=[param(.03_dp),param(.3_dp)]
  search%cv=3;search%scoring='neg_log_loss';call search%fit(x,y)
  call require(size(search%cv_results_%params)==6.and.allocated(search%best_estimator_),'SAGA parameter search and refit')
  call require(all(model%coef_==before),'search leaves fitted caller unchanged')
  print *,'SAGA elastic-net constructor clones and typed parameter search: PASS'
end program
