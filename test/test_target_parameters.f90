program test_target_parameters
 use sklearn,only:dp,transformed_target_regressor,elastic_net,standard_scaler,pipeline,quantile_transformer, &
  function_transformer,parameter_set,param,grid_search_cv
 use sklearn_search_adapters,only:set_search_params
 use sklearn_matrix_models,only:matrix_model_set_params
 use sklearn_common,only:require
 implicit none
 type(transformed_target_regressor)::target
 type(elastic_net)::base
 type(standard_scaler)::scale
 type(quantile_transformer)::quantile
 type(function_transformer)::identity
 type(pipeline)::flow,outer
 type(parameter_set)::parameters
 type(grid_search_cv)::search
 real(dp)::x(24,2),y(24,2),weights(24)
 real(dp),allocatable::prediction(:,:)
 integer::i
 character(32)::mode
 call get_command_argument(1,mode)
 allocate(parameters%items(1))
 select case(trim(mode))
 case('missing')
  parameters%items(1)%name='transformer__with_mean';parameters%items(1)%value=param(.false.)
  call set_search_params(target,parameters);error stop 'missing-transformer guard did not reject'
 case('badchild')
  parameters%items(1)%name='unknown__with_mean';parameters%items(1)%value=param(.false.)
  call set_search_params(target,parameters);error stop 'bad-child guard did not reject'
 case('subsample')
  allocate(target%transformer,source=quantile)
  parameters%items(1)%name='transformer__subsample';parameters%items(1)%value=param(0)
  call set_search_params(target,parameters);error stop 'zero-subsample guard did not reject'
 case('names')
  allocate(target%transformer,source=identity)
  parameters%items(1)%name='transformer__feature_names_out';parameters%items(1)%value=param('invalid')
  call set_search_params(target,parameters);error stop 'invalid-names guard did not reject'
 end select
 allocate(target%regressor,source=base);allocate(target%transformer,source=quantile)
 parameters%items(1)%name='transformer__subsample';parameters%items(1)%value=param()
 call set_search_params(target,parameters)
 select type(t=>target%transformer)
 type is(quantile_transformer)
  call require(t%subsample==0,'None disables quantile subsampling in native storage')
 end select
 target=transformed_target_regressor();allocate(target%regressor,source=base);allocate(target%transformer,source=scale)
 allocate(flow%steps(2));flow%steps(1)%name='scale';allocate(flow%steps(1)%model,source=scale)
 flow%steps(2)%name='target';allocate(flow%steps(2)%model,source=target)
 allocate(outer%steps(1));outer%steps(1)%name='inner';allocate(outer%steps(1)%model,source=flow)
 deallocate(parameters%items);allocate(parameters%items(3))
 parameters%items(1)%name='inner__target__transformer__with_std';parameters%items(1)%value=param(.false.)
 parameters%items(2)%name='inner__target__regressor__alpha';parameters%items(2)%value=param(.02_dp)
 parameters%items(3)%name='inner__target__check_inverse';parameters%items(3)%value=param(.false.)
 call matrix_model_set_params(outer,parameters)
 do i=1,24
  x(i,:)=[real(i,dp)/10,sin(real(i,dp))]
 end do
 y(:,1)=1+2*x(:,1)-x(:,2);y(:,2)=7+x(:,1)+x(:,2);weights=1;weights(1:2)=0
 call outer%fit(x,y,weights);prediction=outer%predict_matrix(x)
 call require(all(shape(prediction)==shape(y)),'nested target matrix predictions')
 select type(inner=>outer%steps(1)%model)
 type is(pipeline)
  select type(fitted=>inner%steps(2)%model)
  type is(transformed_target_regressor)
   call require(.not.fitted%check_inverse.and..not.fitted%inverse_checked_,'wrapper inverse-check control reaches fit')
   select type(t=>fitted%transformer_)
   type is(standard_scaler);call require(.not.t%with_std,'nested transformer parameter survives cloning')
   end select
  end select
 end select
 call require(target%check_inverse,'setting nested parameters preserves the separate prototype')
 select type(t=>target%transformer)
 type is(standard_scaler);call require(t%with_std,'nested Pipeline owns transformer constructor state')
 end select
 allocate(search%estimator,source=outer);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='inner__target__check_inverse'
 search%param_grid(1)%axes(1)%values=[param(.false.),param(.true.)];search%cv=3
 search%scoring='neg_mean_squared_error';call search%fit(x,y,weights)
 call require(all(prediction==outer%predict_matrix(x)),'nested target search preserves fitted caller Pipeline')
 print *,'target transformer parameter tests passed'
end program
