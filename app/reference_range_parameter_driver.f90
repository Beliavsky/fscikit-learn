! sklearn 1.6.1 range-valued parameter search; original MIT reference harness.
program reference_range_parameter_driver
 use sklearn,only:dp,parameter_value,param,minmax_scaler,robust_scaler,standard_scaler,elastic_net, &
  transformed_target_regressor,pipeline,grid_search_cv,randomized_search_cv,cross_validate,cross_val_predict, &
  cross_validation_options,cross_validation_result,matrix_cv_prediction
 use sklearn_matrix_models,only:matrix_model_fit,matrix_model_predict
 use sklearn_search_adapters,only:fit_search_native,search_regression
 implicit none
 type(minmax_scaler)::minimum
 type(robust_scaler)::robust
 type(standard_scaler)::standard
 type(elastic_net)::base
 type(transformed_target_regressor)::target
 type(pipeline)::flow,outer
 class(*),allocatable::scaler,model
 class(grid_search_cv),allocatable::search
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::matrix_oof
 type(parameter_value)::value,range_values(3),feature_values(2)
 real(dp),allocatable::x(:,:),y(:,:),weights(:),used_weights(:),prediction(:,:),vector(:),metadata(:,:),bounds(:)
 integer::n,p,k,kind,location,rank,weighted,control,randomized,seed,ios,j,count
 character(:),allocatable::range_name,alpha_name,feature_name,suffix
 do
  read(*,*,iostat=ios)n,p,k,kind,location,rank,weighted,control,randomized,seed
  if(ios<0)exit
  if(ios/=0)error stop 'invalid range parameter header'
  allocate(x(n,p),y(n,k),weights(n));read(*,*)x;read(*,*)y;read(*,*)weights
  if(allocated(used_weights))deallocate(used_weights)
  if(weighted==1)used_weights=weights
  minimum=minmax_scaler();minimum%clip=control==1
  robust=robust_scaler();robust%unit_variance=control==1
  if(allocated(scaler))deallocate(scaler)
  if(kind==0)then
   allocate(scaler,source=minimum);suffix='feature_range'
   range_values=[param([0._dp,1._dp]),param([-2._dp,3._dp]),param([1,4])]
   feature_values=[param([0._dp,1._dp]),param([-1,2])]
  else
   allocate(scaler,source=robust);suffix='quantile_range'
   range_values=[param([25._dp,75._dp]),param([10._dp,90._dp]),param([20,80])]
   feature_values=[param([20._dp,80._dp]),param([5,95])]
  end if
  base=elastic_net();base%alpha=.03_dp;base%l1_ratio=.4_dp;base%tol=1.e-10_dp;base%max_iter=2000
  base%fit_intercept=.false.;base%warm_start=.true.
  target=transformed_target_regressor();allocate(target%regressor,source=base)
  allocate(target%transformer,source=scaler)
  if(allocated(model))deallocate(model)
  flow=pipeline();outer=pipeline();feature_name=''
  select case(location)
  case(0)
   allocate(flow%steps(2));flow%steps(1)%name='scale';allocate(flow%steps(1)%model,source=scaler)
   flow%steps(2)%name='regression';allocate(flow%steps(2)%model,source=base);allocate(model,source=flow)
   range_name='scale__'//suffix;alpha_name='regression__alpha'
  case(1)
   allocate(model,source=target);range_name='transformer__'//suffix;alpha_name='regressor__alpha'
  case(2:4)
   allocate(flow%steps(2));flow%steps(1)%name='scale'
   if(location==4)then
    allocate(flow%steps(1)%model,source=scaler);feature_name='scale__'//suffix
   else
    allocate(flow%steps(1)%model,source=standard)
   end if
   flow%steps(2)%name='target';allocate(flow%steps(2)%model,source=target)
   range_name='target__transformer__'//suffix;alpha_name='target__regressor__alpha'
   if(location==3)then
    allocate(outer%steps(1));outer%steps(1)%name='inner';allocate(outer%steps(1)%model,source=flow)
    allocate(model,source=outer);range_name='inner__'//range_name;alpha_name='inner__'//alpha_name
   else
    allocate(model,source=flow)
   end if
  end select
  options=cross_validation_options();options%cv=3;options%return_train_score=.true.
  if(rank==1)then
   call fit_search_native(model,x,yr=2*y(:,1)+1,sample_weight=used_weights)
   cv=cross_validate(model,x,y(:,1),options,used_weights)
  else
   call matrix_model_fit(model,x,2*y+1,used_weights);cv=cross_validate(model,x,y,options,used_weights)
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
  if(allocated(search))deallocate(search)
  if(randomized==1)then
   allocate(randomized_search_cv::search)
   select type(s=>search)
   type is(randomized_search_cv);s%n_iter=4;s%random_state=seed
   end select
  else
   allocate(grid_search_cv::search)
  end if
  allocate(search%estimator,source=model);allocate(search%param_grid(1));count=2
  if(location==4)count=3
  allocate(search%param_grid(1)%axes(count))
  search%param_grid(1)%axes(1)%name=range_name;search%param_grid(1)%axes(1)%values=range_values
  search%param_grid(1)%axes(2)%name=alpha_name;search%param_grid(1)%axes(2)%values=[param(.01_dp),param(.07_dp)]
  if(location==4)then
   search%param_grid(1)%axes(3)%name=feature_name;search%param_grid(1)%axes(3)%values=feature_values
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
  allocate(metadata(5,size(search%cv_results_%params)));metadata=0
  do j=1,size(metadata,2)
   value=search%cv_results_%params(j)%get(range_name);metadata(1:2,j)=value%as_real_vector()
   value=search%cv_results_%params(j)%get(alpha_name);metadata(3,j)=value%as_real()
   if(location==4)then
    value=search%cv_results_%params(j)%get(feature_name);metadata(4:5,j)=value%as_real_vector()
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
  call emit(reshape(prediction,[size(prediction)]));deallocate(x,y,weights)
 end do
contains
 subroutine emit(a)
  real(dp),intent(in)::a(:)
  write(*,'(*(es26.17e3,1x))')a
 end subroutine
end program
