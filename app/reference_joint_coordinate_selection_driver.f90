program reference_joint_coordinate_selection_driver
 use sklearn_common,only:dp
 use sklearn_linear_model,only:elastic_net,lasso
 use sklearn_validation,only:cross_validate,cross_val_predict,cross_validation_options,cross_validation_result,matrix_cv_prediction
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 implicit none
 type(elastic_net)::enet
 type(lasso)::ls
 class(*),allocatable::model
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::prediction
 type(grid_search_cv)::search
 real(dp),allocatable::x(:,:),y(:,:),weights(:),used_weights(:),values(:,:)
 integer::n,p,k,kind,selection,weighted,intercept,limit,ios
 do
  read(*,*,iostat=ios)n,p,k,kind,selection,weighted,intercept,limit
  if(ios<0)exit
  if(ios/=0)error stop 'invalid coordinate selection header'
  allocate(x(n,p),y(n,k),weights(n));read(*,*)x;read(*,*)y;read(*,*)weights
  if(allocated(used_weights))deallocate(used_weights)
  if(weighted==1)used_weights=weights
  if(allocated(model))deallocate(model)
  if(kind==0)then
   allocate(model,source=enet)
  else
   allocate(model,source=ls)
  end if
  select type(t=>model)
  class is(elastic_net)
   t%alpha=.03_dp;t%l1_ratio=.4_dp;t%max_iter=limit;t%tol=1.e-10_dp
   t%warm_start=.true.;t%fit_intercept=intercept==1;t%random_state=17
   if(selection==1)t%selection='random'
   call t%fit(x,2*y+1,used_weights)
  end select
  options=cross_validation_options();options%cv=3;options%return_train_score=.true.
  options%scoring='neg_mean_squared_error'
  cv=cross_validate(model,x,y,options,used_weights)
  call emit(cv%test_score);call emit(cv%train_score)
  prediction=cross_val_predict(model,x,y,options,used_weights);call emit(prediction%values)
  options%scoring='auto';cv=cross_validate(model,x,y,options,used_weights);call emit(cv%test_score)
  search=grid_search_cv();allocate(search%estimator,source=model)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='alpha'
  search%param_grid(1)%axes(1)%values=[param(.3_dp),param(.03_dp),param(.003_dp)]
  search%cv=3;search%scoring='neg_mean_squared_error'
  call search%fit(x,y,used_weights)
  call emit(search%cv_results_%split_test_score(:,:,1));values=search%predict_matrix(x);call emit(values)
  write(*,'(i0)')search%best_index_-1
  deallocate(x,y,weights)
 end do
 contains
 subroutine emit(a)
 real(dp),intent(in)::a(:,:)
 write(*,'(*(i0,1x))')shape(a)
 write(*,'(*(es25.17e3,1x))')reshape(transpose(a),[size(a)])
 end subroutine
end program
