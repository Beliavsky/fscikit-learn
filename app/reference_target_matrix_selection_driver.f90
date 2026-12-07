! sklearn 1.6.1 reference comparison; original MIT validation harness.
program reference_target_matrix_selection_driver
 use sklearn,only:dp,transformed_target_regressor,ridge,elastic_net,linear_regression,svr,standard_scaler,minmax_scaler, &
  cross_validate,cross_val_predict,cross_validation_options,cross_validation_result,matrix_cv_prediction,grid_search_cv,param
 implicit none
 type(transformed_target_regressor)::model
 type(ridge)::ridge_base
 type(elastic_net)::coordinate_base
 type(linear_regression)::linear_base
 type(svr)::svm_base
 type(standard_scaler)::scale
 type(minmax_scaler)::minimum
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::oof
 type(grid_search_cv)::search
 real(dp),allocatable::x(:,:),y(:,:),weights(:),used_weights(:),prediction(:,:)
 integer::n,p,k,kind,weighted,transform,ios
 character(:),allocatable::parameter
 do
  read(*,*,iostat=ios)n,p,k,kind,weighted,transform
  if(ios<0)exit
  if(ios/=0)error stop 'invalid target matrix selection input'
  allocate(x(n,p),y(n,k),weights(n));read(*,*)x;read(*,*)y;read(*,*)weights
  if(allocated(used_weights))deallocate(used_weights)
  if(weighted==1)used_weights=weights
  model=transformed_target_regressor();search=grid_search_cv();options=cross_validation_options()
  select case(kind)
  case(0)
   ridge_base=ridge();ridge_base%alpha=.3_dp
   allocate(model%regressor,source=ridge_base);parameter='regressor__alpha'
  case(1)
   coordinate_base=elastic_net();coordinate_base%alpha=.03_dp;coordinate_base%l1_ratio=.4_dp
   coordinate_base%tol=1.e-10_dp;coordinate_base%max_iter=2000;coordinate_base%warm_start=.true.
   allocate(model%regressor,source=coordinate_base);parameter='regressor__alpha'
  case(2)
   allocate(model%regressor,source=linear_base);parameter='regressor__fit_intercept'
  case(3)
   svm_base=svr();svm_base%c=1.3_dp;svm_base%gamma=.3_dp;svm_base%tol=1.e-7_dp
   allocate(model%regressor,source=svm_base);parameter='regressor__C'
  case default
   error stop 'unknown target matrix selection base'
  end select
  if(transform==0)then
   allocate(model%transformer,source=scale)
  else
   allocate(model%transformer,source=minimum)
  end if
  ! A fitted prototype must not leak fitted target transformations into CV.
  call model%fit(x,2*y+1,used_weights)
  options%cv=3;options%return_train_score=.true.;options%return_estimator=.true.
  cv=cross_validate(model,x,y,options,used_weights)
  call emit(reshape(cv%test_score,[size(cv%test_score)]))
  call emit(reshape(cv%train_score,[size(cv%train_score)]))
  options%scoring='neg_mean_squared_error'
  cv=cross_validate(model,x,y,options,used_weights)
  call emit(reshape(cv%test_score,[size(cv%test_score)]))
  oof=cross_val_predict(model,x,y,options,used_weights)
  call emit(reshape(oof%values,[size(oof%values)]))
  allocate(search%estimator,source=model)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name=parameter
  if(kind==2)then
   search%param_grid(1)%axes(1)%values=[param(.false.),param(.true.)]
  else if(kind==1)then
   search%param_grid(1)%axes(1)%values=[param(.01_dp),param(.07_dp)]
  else
   search%param_grid(1)%axes(1)%values=[param(.2_dp),param(.8_dp)]
  end if
  search%cv=3;search%scoring='neg_mean_squared_error';search%return_train_score=.true.
  call search%fit(x,y,used_weights)
  call emit(reshape(search%cv_results_%split_test_score,[size(search%cv_results_%split_test_score)]))
  call emit(reshape(search%cv_results_%mean_test_score,[size(search%cv_results_%mean_test_score)]))
  prediction=search%predict_matrix(x);call emit(reshape(prediction,[size(prediction)]))
  call emit([real(search%best_index_,dp),search%best_score_,search%score(x,y)])
  ! Original fitted prototype retains its original target dimension and state.
  prediction=model%predict_matrix(x);call emit(reshape(prediction,[size(prediction)]))
  deallocate(x,y,weights)
 end do
contains
 subroutine emit(values)
  real(dp),intent(in)::values(:)
  write(*,'(*(es26.17e3,1x))')values
 end subroutine
end program
