! sklearn 1.6.1 parameter/search comparison; original MIT harness.
program reference_target_parameter_driver
 use sklearn,only:dp,transformed_target_regressor,elastic_net,standard_scaler,minmax_scaler,robust_scaler, &
  power_transformer,quantile_transformer,function_transformer,pipeline,grid_search_cv,param, &
  cross_validate,cross_val_predict,cross_validation_options,cross_validation_result,matrix_cv_prediction,parameter_value
 use sklearn_matrix_models,only:matrix_model_fit,matrix_model_predict
 use sklearn_search_adapters,only:fit_search_native,search_regression
 implicit none
 type(transformed_target_regressor)::target
 type(elastic_net)::base
 type(standard_scaler)::scale
 type(minmax_scaler)::minimum
 type(robust_scaler)::robust
 type(power_transformer)::power
 type(quantile_transformer)::quantile
 type(function_transformer)::identity
 type(pipeline)::flow,outer
 class(*),allocatable::model
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::matrix_oof
 type(grid_search_cv)::search
 type(parameter_value)::values(2)
 real(dp),allocatable::x(:,:),y(:,:),weights(:),used_weights(:),prediction(:,:),vector(:)
 integer::n,p,k,kind,variant,graph,rank,weighted,ios
 character(:),allocatable::parameter,prefix
 do
  read(*,*,iostat=ios)n,p,k,kind,variant,graph,rank,weighted
  if(ios<0)exit
  if(ios/=0)error stop 'invalid target parameter input'
  allocate(x(n,p),y(n,k),weights(n));read(*,*)x;read(*,*)y;read(*,*)weights
  if(allocated(used_weights))deallocate(used_weights)
  if(weighted==1)used_weights=weights
  target=transformed_target_regressor();base=elastic_net();base%alpha=.03_dp
  base%fit_intercept=.false.;base%l1_ratio=.4_dp;base%tol=1.e-11_dp;base%max_iter=2000;base%warm_start=.true.
  allocate(target%regressor,source=base)
  values=[param(.false.),param(.true.)]
  select case(kind)
  case(0)
   allocate(target%transformer,source=scale);parameter='with_std'
  case(1)
   allocate(target%transformer,source=minimum);parameter='clip'
  case(2)
   allocate(target%transformer,source=robust)
   select case(variant)
   case(0);parameter='with_centering'
   case(1);parameter='with_scaling'
   case(2);parameter='unit_variance'
   end select
  case(3)
   allocate(target%transformer,source=power)
   if(variant==0)then
    parameter='method';values=[param('yeo-johnson'),param('box-cox')]
   else
    parameter='standardize'
   end if
  case(4)
   quantile=quantile_transformer();quantile%n_quantiles=5;quantile%subsample=0;quantile%random_state=17
   if(variant==3)quantile%subsample=12
   allocate(target%transformer,source=quantile)
   select case(variant)
   case(0);parameter='n_quantiles';values=[param(5),param(9)]
   case(1);parameter='output_distribution';values=[param('uniform'),param('normal')]
   case(2);parameter='ignore_implicit_zeros'
   case(3);parameter='random_state';values=[param(17),param(61)]
   case(4);parameter='subsample';values=[param(12),param()]
   end select
  case(5)
   allocate(target%transformer,source=identity)
   select case(variant)
   case(0);parameter='validate'
   case(1);parameter='accept_sparse'
   case(2);parameter='check_inverse'
   case(3);parameter='feature_names_out';values=[param(),param('one-to-one')]
   end select
  case default;error stop 'unknown target transformer'
  end select
  if(allocated(model))deallocate(model)
  prefix=''
  select case(graph)
  case(0);allocate(model,source=target)
  case(1,2)
   flow=pipeline();allocate(flow%steps(2));flow%steps(1)%name='scale';allocate(flow%steps(1)%model,source=scale)
   flow%steps(2)%name='target';allocate(flow%steps(2)%model,source=target);prefix='target__'
   if(graph==1)then
    allocate(model,source=flow)
   else
    outer=pipeline();allocate(outer%steps(1));outer%steps(1)%name='inner'
    allocate(outer%steps(1)%model,source=flow);allocate(model,source=outer);prefix='inner__target__'
   end if
  end select
  options=cross_validation_options();options%cv=3;options%return_train_score=.true.
  if(rank==1)then
   call fit_search_native(model,x,yr=2*y(:,1)+1,sample_weight=used_weights)
   cv=cross_validate(model,x,y(:,1),options,used_weights)
  else
   call matrix_model_fit(model,x,2*y+1,used_weights)
   cv=cross_validate(model,x,y,options,used_weights)
  end if
  call emit(reshape(cv%test_score,[size(cv%test_score)]));call emit(reshape(cv%train_score,[size(cv%train_score)]))
  options%scoring='neg_mean_squared_error'
  if(rank==1)then
   cv=cross_validate(model,x,y(:,1),options,used_weights);prediction=cross_val_predict(model,x,y(:,1),options,used_weights)
  else
   cv=cross_validate(model,x,y,options,used_weights);matrix_oof=cross_val_predict(model,x,y,options,used_weights)
   prediction=matrix_oof%values
  end if
  call emit(reshape(cv%test_score,[size(cv%test_score)]));call emit(reshape(prediction,[size(prediction)]))
  search=grid_search_cv();allocate(search%estimator,source=model)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(3))
  search%param_grid(1)%axes(1)%name=prefix//'regressor__alpha'
  search%param_grid(1)%axes(1)%values=[param(.01_dp),param(.07_dp)]
  search%param_grid(1)%axes(2)%name=prefix//'transformer__'//parameter
  search%param_grid(1)%axes(2)%values=values
  search%param_grid(1)%axes(3)%name=prefix//'check_inverse'
  search%param_grid(1)%axes(3)%values=[param(.false.),param(.true.)]
  search%cv=3;search%scoring='neg_mean_squared_error'
  if(rank==1)then
   call search%fit(x,y(:,1),used_weights);vector=search%predict(x);prediction=reshape(vector,[n,1])
  else
   call search%fit(x,y,used_weights);prediction=search%predict_matrix(x)
  end if
  call emit(reshape(search%cv_results_%split_test_score,[size(search%cv_results_%split_test_score)]))
  call emit(reshape(search%cv_results_%mean_test_score,[size(search%cv_results_%mean_test_score)]))
  call emit(reshape(prediction,[size(prediction)]))
  if(rank==1)then
   call emit([real(search%best_index_,dp),search%best_score_,search%score(x,y(:,1))])
   vector=search_regression(model,x);prediction=reshape(vector,[n,1])
  else
   call emit([real(search%best_index_,dp),search%best_score_,search%score(x,y)])
   prediction=matrix_model_predict(model,x)
  end if
  call emit(reshape(prediction,[size(prediction)]))
  deallocate(x,y,weights)
 end do
contains
 subroutine emit(a)
  real(dp),intent(in)::a(:)
  write(*,'(*(es26.17e3,1x))')a
 end subroutine
end program
