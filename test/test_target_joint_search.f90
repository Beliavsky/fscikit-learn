program test_target_joint_search
 use sklearn,only:dp,transformed_target_regressor,multi_task_elastic_net,multi_task_lasso_cv,gaussian_process_regressor, &
  kernel_ridge,standard_scaler,pipeline,parameter_set,param,grid_search_cv
 use sklearn_matrix_models,only:matrix_model_set_params
 use sklearn_search_adapters,only:set_search_params,fit_search_native,search_regression
 use sklearn_common,only:require
 implicit none
 type(transformed_target_regressor)::target
 type(multi_task_elastic_net)::base
 type(multi_task_lasso_cv)::lasso
 type(gaussian_process_regressor)::gp,direct
 type(kernel_ridge)::kernel
 type(standard_scaler)::scale
 type(pipeline)::flow
 type(parameter_set)::parameters,empty
 type(grid_search_cv)::search
 real(dp)::x(24,3),y(24,2)
 real(dp),allocatable::prediction(:,:),before(:,:),v(:)
 integer::i
 character(24)::mode
 ! Preserve this fixture's optimizer configuration.
 direct%optimizer='none'
 gp%optimizer='none'
 call get_command_argument(1,mode)
 allocate(parameters%items(1));parameters%items(1)%name='regressor__alpha';parameters%items(1)%value=param(.03_dp)
 if(trim(mode)=='unnamed')then
  deallocate(parameters%items(1)%name);call matrix_model_set_params(target,parameters)
  error stop 'unnamed matrix parameter was accepted'
 end if
 if(trim(mode)=='missing')then
  call matrix_model_set_params(target,parameters);error stop 'missing target child was accepted'
 end if
 if(trim(mode)=='lasso_ratio')then
  allocate(target%regressor,source=lasso);parameters%items(1)%name='regressor__l1_ratio'
  parameters%items(1)%value=param([.25_dp,.75_dp]);call matrix_model_set_params(target,parameters)
  error stop 'joint LassoCV ratio was accepted'
 end if
 allocate(target%regressor,source=base);allocate(target%transformer,source=scale)
 allocate(empty%items(0));call matrix_model_set_params(target,empty)
 call matrix_model_set_params(target,parameters)
 select type(m=>target%regressor)
 type is(multi_task_elastic_net);call require(m%alpha==.03_dp,'target parameters use the joint registry')
 end select
 allocate(flow%steps(1));flow%steps(1)%name='target';allocate(flow%steps(1)%model,source=target)
 parameters%items(1)%name='target__regressor__l1_ratio';parameters%items(1)%value=param(.8_dp)
 call matrix_model_set_params(flow,parameters)
 select type(t=>flow%steps(1)%model)
 type is(transformed_target_regressor)
  select type(m=>t%regressor)
  type is(multi_task_elastic_net);call require(m%l1_ratio==.8_dp,'nested Pipeline routes joint child controls')
  end select
 end select
 do i=1,24
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
 end do
 y(:,1)=1+2*x(:,1)-x(:,2);y(:,2)=7-x(:,1)+3*x(:,3)
 if(trim(mode)=='gp_weights')then
  call fit_search_native(gp,x,yr=y(:,1),sample_weight=y(:,1));error stop 'weighted GP fit was accepted'
 end if
 call flow%fit(x,y);before=flow%predict_matrix(x)
 allocate(search%estimator,source=flow);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='target__regressor__alpha'
 search%param_grid(1)%axes(1)%values=[param(.01_dp),param(.1_dp)];search%cv=3;search%scoring='neg_mean_squared_error'
 call search%fit(x,y);prediction=search%predict_matrix(x)
 call require(all(shape(prediction)==shape(y)),'joint target hyperparameter refit shape')
 call require(all(before==flow%predict_matrix(x)),'nested search preserves the fitted Pipeline')
 gp%alpha_values=[(.2_dp,i=1,24)];parameters%items(1)%name='alpha';parameters%items(1)%value=param(.1_dp)
 call set_search_params(gp,parameters);call require(.not.allocated(gp%alpha_values),'GP scalar alpha clears noise arrays')
 direct=gp;call direct%fit(x,y(:,1));call fit_search_native(gp,x,yr=y(:,1));v=search_regression(gp,x)
 call require(maxval(abs(v-direct%predict(x)))<1.e-13_dp,'registered scalar GP fit and response')
 parameters%items(1)%value=param([.1_dp,.4_dp]);call set_search_params(kernel,parameters)
 parameters%items(1)%value%vector=99
 call require(all(kernel%alpha_values==[.1_dp,.4_dp]),'kernel alpha vectors are owned per output')
 parameters%items(1)%value=param(.2_dp);call matrix_model_set_params(kernel,parameters)
 call require(.not.allocated(kernel%alpha_values).and.kernel%alpha==.2_dp,'kernel scalar alpha replaces vectors')
 print *,'joint target search tests passed'
end program
