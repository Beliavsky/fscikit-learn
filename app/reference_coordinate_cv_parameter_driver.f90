! sklearn 1.6.1 coordinate-CV constructor/search comparison (original MIT harness).
program reference_coordinate_cv_parameter_driver
 use sklearn,only:dp,elastic_net_cv,lasso_cv,multi_task_elastic_net_cv,multi_task_lasso_cv, &
  parameter_set,parameter_value,param,pipeline,standard_scaler,transformed_target_regressor,grid_search_cv
 use sklearn_search_adapters,only:set_search_params,fit_search_native,search_regression
 use sklearn_matrix_models,only:matrix_model_set_params,matrix_model_fit,matrix_model_predict
 implicit none
 type(elastic_net_cv)::enet
 type(lasso_cv)::lasso
 type(multi_task_elastic_net_cv)::joint
 type(multi_task_lasso_cv)::joint_lasso
 type(standard_scaler)::scale
 type(pipeline)::flow,outer
 type(transformed_target_regressor)::target
 type(parameter_set)::parameters
 type(parameter_value)::value
 type(grid_search_cv)::search
 class(*),allocatable::base,model
 real(dp),allocatable::x(:,:),y(:,:),weights(:),used_weights(:),prediction(:,:),vector(:),metadata(:,:),bounds(:)
 integer::n,p,k,kind,graph,rank,weighted,variant,seed,ios,j
 logical::is_lasso
 character(:),allocatable::prefix
 do
  read(*,*,iostat=ios)n,p,k,kind,graph,rank,weighted,variant,seed
  if(ios<0)exit
  if(ios/=0)error stop 'invalid coordinate CV parameter header'
  allocate(x(n,p),y(n,k),weights(n));read(*,*)x;read(*,*)y;read(*,*)weights
  if(allocated(used_weights))deallocate(used_weights)
  if(weighted==1)used_weights=weights
  enet=elastic_net_cv();lasso=lasso_cv();joint=multi_task_elastic_net_cv();joint_lasso=multi_task_lasso_cv()
  if(allocated(base))deallocate(base)
  select case(kind)
  case(0);allocate(base,source=enet)
  case(1);allocate(base,source=lasso)
  case(2);allocate(base,source=joint)
  case(3);allocate(base,source=joint_lasso)
  end select
  is_lasso=mod(kind,2)==1
  if(allocated(parameters%items))deallocate(parameters%items)
  allocate(parameters%items(9))
  parameters%items(1)%name='alphas';parameters%items(1)%value=param([.1_dp,.01_dp,.1_dp,.3_dp])
  parameters%items(2)%name='cv';parameters%items(2)%value=param(3)
  parameters%items(3)%name='n_alphas';parameters%items(3)%value=param(4)
  parameters%items(4)%name='eps';parameters%items(4)%value=param(.05_dp)
  parameters%items(5)%name='tol';parameters%items(5)%value=param(1.e-9_dp)
  parameters%items(6)%name='max_iter';parameters%items(6)%value=param(2000)
  parameters%items(7)%name='random_state';parameters%items(7)%value=param(seed)
  parameters%items(8)%name='selection';parameters%items(8)%value=param('cyclic')
  if(variant==1)parameters%items(8)%value=param('random')
  parameters%items(9)%name='fit_intercept';parameters%items(9)%value=param(weighted==0)
  call matrix_model_set_params(base,parameters)
  deallocate(parameters%items);allocate(parameters%items(1))
  if(.not.is_lasso)then
   parameters%items(1)%name='l1_ratio';parameters%items(1)%value=param([.25_dp,.75_dp])
   call matrix_model_set_params(base,parameters)
  end if
  if(kind<2)then
   parameters%items(1)%name='positive';parameters%items(1)%value=param(variant==1)
   call set_search_params(base,parameters)
   parameters%items(1)%name='precompute';parameters%items(1)%value=param('auto')
   if(variant==1)parameters%items(1)%value=param(.true.)
   call set_search_params(base,parameters)
  end if
  if(allocated(model))deallocate(model)
  flow=pipeline();outer=pipeline();target=transformed_target_regressor();prefix=''
  select case(graph)
  case(0);allocate(model,source=base)
  case(1,2)
   if(graph==2.and.kind<2)then
    allocate(target%regressor,source=base);allocate(target%transformer,source=scale)
    allocate(model,source=target);prefix='regressor__'
   else
    allocate(flow%steps(2));flow%steps(1)%name='scale';allocate(flow%steps(1)%model,source=scale)
    flow%steps(2)%name='cv';allocate(flow%steps(2)%model,source=base);prefix='cv__'
    if(graph==2)then
     allocate(outer%steps(1));outer%steps(1)%name='inner';allocate(outer%steps(1)%model,source=flow)
     allocate(model,source=outer);prefix='inner__cv__'
    else
     allocate(model,source=flow)
    end if
   end if
  end select
  if(rank==1)then
   call fit_search_native(model,x,yr=2*y(:,1)+1,sample_weight=used_weights)
  else
   call matrix_model_fit(model,x,2*y+1,used_weights)
  end if
  call emit_state(model)
  search=grid_search_cv();allocate(search%estimator,source=model)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  search%param_grid(1)%axes(1)%name=prefix//'alphas'
  search%param_grid(1)%axes(1)%values=[param(),param([.3_dp,.03_dp,.003_dp])]
  if(is_lasso)then
   search%param_grid(1)%axes(2)%name=prefix//'fit_intercept'
   search%param_grid(1)%axes(2)%values=[param(.false.),param(.true.)]
  else
   search%param_grid(1)%axes(2)%name=prefix//'l1_ratio'
   search%param_grid(1)%axes(2)%values=[param(.5_dp),param([.2_dp,.8_dp])]
  end if
  search%cv=3;search%scoring='neg_mean_squared_error'
  if(rank==1)then
   call search%fit(x,y(:,1),used_weights);vector=search%predict(x);prediction=reshape(vector,[n,1])
  else
   call search%fit(x,y,used_weights);prediction=search%predict_matrix(x)
  end if
  call emit(reshape(search%cv_results_%split_test_score,[size(search%cv_results_%split_test_score)]))
  call emit(reshape(search%cv_results_%mean_test_score,[size(search%cv_results_%mean_test_score)]))
  if(allocated(metadata))deallocate(metadata)
  allocate(metadata(8,size(search%cv_results_%params)));metadata=0
  do j=1,size(metadata,2)
   value=search%cv_results_%params(j)%get(prefix//'alphas')
   if(value%kind/=5)then
    metadata(1,j)=1;metadata(2:4,j)=value%as_real_vector()
   end if
   if(is_lasso)then
    value=search%cv_results_%params(j)%get(prefix//'fit_intercept');metadata(8,j)=merge(1,0,value%as_logical())
   else
    value=search%cv_results_%params(j)%get(prefix//'l1_ratio')
    if(value%kind==6)then
     metadata(5,j)=2;metadata(6:7,j)=value%as_real_vector()
    else
     metadata(5,j)=1;metadata(6,j)=value%as_real()
    end if
   end if
  end do
  call emit(reshape(metadata,[size(metadata)]));call emit(reshape(prediction,[size(prediction)]))
  if(rank==1)then
   call emit([real(search%best_index_,dp),search%best_score_,search%score(x,y(:,1))])
   vector=search_regression(model,x);prediction=reshape(vector,[n,1])
  else
   call emit([real(search%best_index_,dp),search%best_score_,search%score(x,y)])
   prediction=matrix_model_predict(model,x)
  end if
  call emit(reshape(prediction,[size(prediction)]));call emit_state(search%best_estimator_)
  deallocate(x,y,weights)
 end do
contains
 subroutine emit(a)
  real(dp),intent(in)::a(:)
  write(*,'(*(es26.17e3,1x))')a
 end subroutine
 recursive subroutine emit_state(estimator)
  class(*),intent(in)::estimator
  select type(estimator)
  type is(pipeline);call emit_state(estimator%steps(size(estimator%steps))%model)
  type is(transformed_target_regressor);call emit_state(estimator%regressor_)
  class is(elastic_net_cv)
   call emit([estimator%alpha_,estimator%l1_ratio_]);call emit(estimator%coef_);call emit([estimator%intercept_])
   call emit(reshape(estimator%alphas_,[size(estimator%alphas_)]))
   call emit(reshape(estimator%mse_path_,[size(estimator%mse_path_)]))
  class is(multi_task_elastic_net_cv)
   call emit([estimator%alpha_,estimator%l1_ratio_]);call emit(reshape(transpose(estimator%coef_),[size(estimator%coef_)]))
   call emit(estimator%intercept_);call emit(reshape(estimator%alphas_,[size(estimator%alphas_)]))
   call emit(reshape(estimator%mse_path_,[size(estimator%mse_path_)]))
  class default;error stop 'unexpected coordinate CV fitted estimator'
  end select
 end subroutine
end program
