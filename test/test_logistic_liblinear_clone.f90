program test_logistic_liblinear_clone
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:logistic_regression,logistic_regression_cv
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_search_adapters,only:set_search_params,reset_search_clone
  use sklearn_parameter_space,only:parameter_set,parameter_item,param
  use sklearn_search,only:grid_search_cv
  implicit none
  type(logistic_regression)::model,copy
  type(logistic_regression_cv)::cv
  type(parameter_set)::parameters
  type(grid_search_cv)::search
  real(dp)::x(48,3)
  real(dp),allocatable::before(:,:)
  integer::y(48),i
  do i=1,48
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5];y(i)=mod(i,2)
  end do
  parameters%items=[parameter_item('solver',param('liblinear')),parameter_item('dual',param(.true.)), &
    parameter_item('random_state',param(17)),parameter_item('intercept_scaling',param(3._dp))]
  call set_search_params(model,parameters);call set_search_params(cv,parameters)
  call require(model%dual.and.model%random_state==17.and.model%intercept_scaling==3,'typed base LIBLINEAR parameters')
  call require(cv%dual.and.cv%random_state==17.and.cv%intercept_scaling==3,'typed CV LIBLINEAR parameters')
  model%max_iter=1000;model%tol=1.e-7_dp;model%warm_start=.true.;call model%fit(x,y);before=model%coef_
  copy=model;call reset_sgd_fit(copy)
  call require(.not.allocated(copy%coef_).and.copy%dual.and.copy%random_state==17.and.copy%intercept_scaling==3, &
    'constructor clone clears fit and preserves LIBLINEAR controls')
  copy=model;call reset_search_clone(copy)
  call require(.not.allocated(copy%coef_).and.copy%dual.and.copy%random_state==17.and.copy%intercept_scaling==3, &
    'search clone preserves LIBLINEAR controls')
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  search%param_grid(1)%axes(1)%name='dual';search%param_grid(1)%axes(1)%values=[param(.false.),param(.true.)]
  search%param_grid(1)%axes(2)%name='intercept_scaling';search%param_grid(1)%axes(2)%values=[param(.3_dp),param(3._dp)]
  search%cv=3;search%scoring='neg_log_loss';call search%fit(x,y)
  call require(size(search%cv_results_%params)==4.and.allocated(search%best_estimator_),'LIBLINEAR parameter search and refit')
  call require(all(model%coef_==before),'search leaves fitted caller unchanged')
  print *,'LIBLINEAR logistic constructor clones and typed parameter search: PASS'
end program
