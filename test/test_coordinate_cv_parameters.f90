program test_coordinate_cv_parameters
 use sklearn,only:dp,elastic_net_cv,lasso_cv,multi_task_elastic_net_cv,multi_task_lasso_cv,parameter_set,param, &
  grid_search_cv,pipeline,standard_scaler
 use sklearn_search_adapters,only:set_search_params,fit_search_native
 use sklearn_matrix_models,only:matrix_model_set_params
 use sklearn_common,only:require
 implicit none
 type(elastic_net_cv)::model,via_search
 type(lasso_cv)::lasso_model
 type(multi_task_elastic_net_cv)::joint
 type(multi_task_lasso_cv)::joint_lasso
 type(parameter_set)::parameters
 type(pipeline)::flow
 type(standard_scaler)::scale
 type(grid_search_cv)::search
 real(dp)::x(24,3),y(24,2),w(24)
 real(dp),allocatable::prediction(:,:)
 integer::i
 character(24)::mode
 call get_command_argument(1,mode)
 allocate(parameters%items(1));parameters%items(1)%name='l1_ratio';parameters%items(1)%value=param([.2_dp,.8_dp])
 select case(trim(mode))
 case('lasso_ratio')
  call set_search_params(lasso_model,parameters);error stop 'LassoCV ratio accepted'
 case('joint_lasso_ratio')
  call matrix_model_set_params(joint_lasso,parameters);error stop 'MultiTaskLassoCV ratio accepted'
 case('alpha')
  parameters%items(1)%name='alpha';parameters%items(1)%value=param(.1_dp)
  call set_search_params(model,parameters);error stop 'CV alpha accepted'
 case('warm_start')
  parameters%items(1)%name='warm_start';parameters%items(1)%value=param(.true.)
  call set_search_params(model,parameters);error stop 'CV warm_start accepted'
 case('precompute')
  parameters%items(1)%name='precompute';parameters%items(1)%value=param('true')
  call set_search_params(model,parameters);error stop 'CV string precompute accepted'
 end select
 do i=1,24
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
 end do
 y(:,1)=1+2*x(:,1)-x(:,2);y(:,2)=7+x(:,1)+3*x(:,3);w=1;w(1:2)=0
 deallocate(parameters%items);allocate(parameters%items(8))
 parameters%items(1)%name='alphas';parameters%items(1)%value=param([.1_dp,.01_dp,.1_dp,.3_dp])
 parameters%items(2)%name='l1_ratio';parameters%items(2)%value=param([.2_dp,.8_dp])
 parameters%items(3)%name='cv';parameters%items(3)%value=param(3)
 parameters%items(4)%name='n_alphas';parameters%items(4)%value=param(4)
 parameters%items(5)%name='eps';parameters%items(5)%value=param(.05_dp)
 parameters%items(6)%name='max_iter';parameters%items(6)%value=param(2000)
 parameters%items(7)%name='tol';parameters%items(7)%value=param(1.e-9_dp)
 parameters%items(8)%name='precompute';parameters%items(8)%value=param(.true.)
 allocate(model%splits(1));call set_search_params(model,parameters)
 call require(.not.allocated(model%splits),'integer cv replaces explicit scalar CV folds')
 parameters%items(1)%value%vector=99
 call require(all(model%alphas==[.1_dp,.01_dp,.1_dp,.3_dp]),'CV alpha constructor owns vector values')
 call model%fit(x,y(:,1),w)
 call require(all(shape(model%alphas_)==[4,2]),'explicit alpha and ratio path dimensions')
 call require(all(model%alphas_(:,1)==[.3_dp,.1_dp,.1_dp,.01_dp]),'CV sorts alpha grid and retains duplicates')
 deallocate(parameters%items);allocate(parameters%items(2))
 parameters%items(1)%name='alphas';parameters%items(1)%value=param()
 parameters%items(2)%name='l1_ratio';parameters%items(2)%value=param(.6_dp)
 call set_search_params(model,parameters);call require(.not.allocated(model%alphas),'None restores automatic alpha grids')
 call model%fit(x,y(:,1),w)
 call require(all(shape(model%alphas_)==[4,1]).and.model%l1_ratio_==.6_dp,'scalar ratio replaces earlier vector grid')
 via_search=model;call fit_search_native(via_search,x,yr=y(:,1),sample_weight=w)
 call require(maxval(abs(via_search%coef_-model%coef_))<1.e-14_dp,'weighted scalar search uses the CV fit method')
 parameters%items(1)%value=param([.2_dp,.02_dp,.1_dp]);parameters%items(2)%value=param([.25_dp,.75_dp])
 call matrix_model_set_params(joint,parameters)
 deallocate(parameters%items);allocate(parameters%items(1))
 parameters%items(1)%name='cv';parameters%items(1)%value=param(3)
 allocate(joint%splits(1),joint%test_fold(24));joint%test_fold=0
 call matrix_model_set_params(joint,parameters)
 call require(.not.allocated(joint%splits).and..not.allocated(joint%test_fold),'integer cv replaces joint fold aliases')
 call joint%fit(x,y);call require(all(shape(joint%alphas_)==[3,2]),'joint CV vector grids reach the path solver')
 allocate(flow%steps(2));flow%steps(1)%name='scale';allocate(flow%steps(1)%model,source=scale)
 flow%steps(2)%name='cv';allocate(flow%steps(2)%model,source=model)
 call flow%fit(x,y(:,:1),w);prediction=flow%predict_matrix(x)
 allocate(search%estimator,source=flow);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
 search%param_grid(1)%axes(1)%name='cv__alphas'
 search%param_grid(1)%axes(1)%values=[param(),param([.2_dp,.02_dp,.1_dp])]
 search%param_grid(1)%axes(2)%name='cv__l1_ratio'
 search%param_grid(1)%axes(2)%values=[param(.5_dp),param([.25_dp,.75_dp])]
 search%cv=3;search%scoring='neg_mean_squared_error';call search%fit(x,y(:,:1),w)
 call require(size(search%cv_results_%params)==4,'outer search retains complete CV-grid candidates')
 call require(all(prediction==flow%predict_matrix(x)),'nested CV search preserves fitted caller Pipeline')
 print *,'coordinate CV parameter tests passed'
end program
