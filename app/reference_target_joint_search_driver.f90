! sklearn 1.6.1 nested joint-regressor search; original MIT validation harness.
program reference_target_joint_search_driver
 use sklearn,only:dp,multi_task_elastic_net,multi_task_lasso,multi_task_elastic_net_cv,multi_task_lasso_cv, &
  gaussian_process_regressor,kernel_ridge,standard_scaler,transformed_target_regressor,pipeline,grid_search_cv,param, &
  parameter_value,cross_validate,cross_val_predict,cross_validation_options,cross_validation_result,matrix_cv_prediction
 use sklearn_search_adapters,only:fit_search_native,search_regression
 use sklearn_matrix_models,only:matrix_model_fit,matrix_model_predict
 implicit none
 type(multi_task_elastic_net)::mt
 type(multi_task_lasso)::ml
 type(multi_task_elastic_net_cv)::mtcv
 type(multi_task_lasso_cv)::mlcv
 type(gaussian_process_regressor)::gp
 type(kernel_ridge)::kernel
 type(standard_scaler)::target_scale,feature_scale
 type(transformed_target_regressor)::target
 type(pipeline)::flow,outer
 type(grid_search_cv)::search
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::matrix_oof
 type(parameter_value)::first_values(2),second_values(2)
 class(*),allocatable::base,model
 real(dp),allocatable::x(:,:),y(:,:),w(:),used_weights(:),prediction(:,:),v(:)
 integer::n,p,k,kind,graph,rank,weighted,seed,ios
 character(:),allocatable::first,second,prefix
 ! Preserve this fixture's optimizer configuration.
 gp%optimizer='none'
 do
  read(*,*,iostat=ios)n,p,k,kind,graph,rank,weighted,seed
  if(ios<0)exit
  if(ios/=0)error stop 'invalid joint target search header'
  allocate(x(n,p),y(n,k),w(n));read(*,*)x;read(*,*)y;read(*,*)w
  if(allocated(used_weights))deallocate(used_weights)
  if(weighted==1)used_weights=w
  mt=multi_task_elastic_net();mt%alpha=.03_dp;mt%tol=1.e-9_dp;mt%max_iter=2000;mt%warm_start=.true.
  ml=multi_task_lasso();ml%alpha=.03_dp;ml%tol=1.e-9_dp;ml%max_iter=2000;ml%warm_start=.true.
  mtcv=multi_task_elastic_net_cv();mtcv%alphas=[.1_dp,.01_dp];mtcv%l1_ratios=[.25_dp,.75_dp]
  mtcv%n_alphas=4;mtcv%eps=.05_dp;mtcv%cv=3;mtcv%tol=1.e-9_dp;mtcv%max_iter=2000
  mlcv=multi_task_lasso_cv();mlcv%alphas=[.1_dp,.01_dp];mlcv%n_alphas=4;mlcv%eps=.05_dp
  mlcv%cv=3;mlcv%tol=1.e-9_dp;mlcv%max_iter=2000
  gp=gaussian_process_regressor(optimizer='none');gp%alpha=.1_dp;gp%length_scale=.7_dp
  kernel=kernel_ridge();kernel%alpha=.1_dp;kernel%kernel='linear';kernel%gamma=.4_dp
  if(allocated(base))deallocate(base)
  select case(kind)
  case(0);allocate(base,source=mt)
  case(1);allocate(base,source=ml)
  case(2);allocate(base,source=mtcv)
  case(3);allocate(base,source=mlcv)
  case(4);allocate(base,source=gp)
  case(5);allocate(base,source=kernel)
  end select
  first='alpha';first_values=[param(.01_dp),param(.1_dp)]
  select case(kind)
  case(0);second='l1_ratio';second_values=[param(.25_dp),param(.75_dp)]
  case(1);second='tol';second_values=[param(1.e-4_dp),param(1.e-9_dp)]
  case(2)
   first='alphas';first_values=[param(),param([.1_dp,.01_dp])]
   second='l1_ratio';second_values=[param(.5_dp),param([.25_dp,.75_dp])]
  case(3)
   first='alphas';first_values=[param(),param([.1_dp,.01_dp])]
   second='tol';second_values=[param(1.e-4_dp),param(1.e-9_dp)]
  case(4)
   first_values=[param(.03_dp),param(.2_dp)];second='normalize_y';second_values=[param(.false.),param(.true.)]
  case(5)
   first_values(1)=param(.1_dp)
   if(k==1)then
    first_values(2)=param([.2_dp])
   else
    first_values(2)=param([.2_dp,.4_dp])
   end if
   second='kernel';second_values=[param('linear'),param('rbf')]
  end select
  target_scale=standard_scaler()
  if(kind>=4)then
   target_scale%with_mean=.false.;target_scale%with_std=.false.
  end if
  target=transformed_target_regressor();allocate(target%regressor,source=base)
  allocate(target%transformer,source=target_scale)
  flow=pipeline();outer=pipeline();prefix='regressor__'
  if(allocated(model))deallocate(model)
  select case(graph)
  case(0);allocate(model,source=target)
  case(1,2)
   allocate(flow%steps(2));flow%steps(1)%name='scale';allocate(flow%steps(1)%model,source=feature_scale)
   flow%steps(2)%name='target';allocate(flow%steps(2)%model,source=target);prefix='target__regressor__'
   if(graph==1)then
    allocate(model,source=flow)
   else
    allocate(outer%steps(1));outer%steps(1)%name='inner';allocate(outer%steps(1)%model,source=flow)
    allocate(model,source=outer);prefix='inner__target__regressor__'
   end if
  case(3);allocate(model,source=base);prefix=''
  end select
  options=cross_validation_options();options%cv=3;options%scoring='neg_mean_squared_error'
  options%return_train_score=.true.
  if(rank==1)then
   call fit_search_native(model,x,yr=2*y(:,1)+1,sample_weight=used_weights)
   cv=cross_validate(model,x,y(:,1),options,used_weights);prediction=cross_val_predict(model,x,y(:,1),options,used_weights)
  else
   call matrix_model_fit(model,x,2*y+1,used_weights)
   cv=cross_validate(model,x,y,options,used_weights);matrix_oof=cross_val_predict(model,x,y,options,used_weights)
   prediction=matrix_oof%values
  end if
  call emit(reshape(cv%test_score,[size(cv%test_score)]));call emit(reshape(cv%train_score,[size(cv%train_score)]))
  call emit(reshape(prediction,[size(prediction)]))
  search=grid_search_cv();allocate(search%estimator,source=model);allocate(search%param_grid(1))
  allocate(search%param_grid(1)%axes(2));search%param_grid(1)%axes(1)%name=prefix//first
  search%param_grid(1)%axes(1)%values=first_values;search%param_grid(1)%axes(2)%name=prefix//second
  search%param_grid(1)%axes(2)%values=second_values;search%cv=3;search%scoring='neg_mean_squared_error'
  if(rank==1)then
   call search%fit(x,y(:,1),used_weights);v=search%predict(x);prediction=reshape(v,[n,1])
  else
   call search%fit(x,y,used_weights);prediction=search%predict_matrix(x)
  end if
  call emit(reshape(search%cv_results_%split_test_score,[size(search%cv_results_%split_test_score)]))
  call emit(reshape(search%cv_results_%mean_test_score,[size(search%cv_results_%mean_test_score)]))
  call emit(reshape(prediction,[size(prediction)]))
  if(rank==1)then
   call emit([real(search%best_index_,dp),search%best_score_,search%score(x,y(:,1))])
   v=search_regression(model,x);prediction=reshape(v,[n,1])
  else
   call emit([real(search%best_index_,dp),search%best_score_,search%score(x,y)])
   prediction=matrix_model_predict(model,x)
  end if
  call emit(reshape(prediction,[size(prediction)]));deallocate(x,y,w)
 end do
contains
 subroutine emit(v)
  real(dp),intent(in)::v(:)
  write(*,'(*(es26.17e3,1x))')v
 end subroutine
end program
