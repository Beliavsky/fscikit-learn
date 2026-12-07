program reference_svr_selection_driver
 use sklearn_common,only:dp
 use sklearn_svm,only:svr,nu_svr,linear_svr,svc,nu_svc
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_pipeline,only:pipeline
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_search_adapters,only:fit_search_native
 use sklearn_validation,only:cross_validate,cross_val_predict,cross_validation_options,cross_validation_result,matrix_cv_prediction, &
  validation_curve,validation_curve_result,learning_curve,learning_curve_options,learning_curve_result, &
  permutation_test_score,permutation_score_result
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param,parameter_value
 use sklearn_model_selection,only:kfold
 implicit none
 type(svr)::epsilon_model
 type(nu_svr)::nu_model
 type(linear_svr)::linear_model
 type(svc)::classifier
 type(nu_svc)::nu_classifier
 type(kernel_ridge)::kernel_model
 type(pipeline)::workflow
 type(transformed_target_regressor)::target_model
 type(standard_scaler)::scale
 class(*),allocatable::leaf,model
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::matrix_oof
 type(learning_curve_options)::learning_options
 type(learning_curve_result)::learning
 type(validation_curve_result)::curve
 type(permutation_score_result)::permutations
 type(grid_search_cv)::search
 type(kfold)::splitter
 type(parameter_value)::range(2)
 real(dp),allocatable::x(:,:),y(:),ym(:,:),weights(:),used_weights(:),prediction(:),oof(:,:),values(:,:)
 integer,allocatable::labels(:)
 integer::n,p,kind,graph,weighted,rank,kernel_mode,limit,ios,last,nu_parameter
 character(:),allocatable::parameter_name
 do
  read(*,*,iostat=ios)n,p,kind,graph,weighted,rank,kernel_mode,limit,nu_parameter
  if(ios<0)exit
  if(ios/=0)error stop 'invalid SVM selection header'
  allocate(x(n,p),y(n),ym(n,1),labels(n),weights(n));read(*,*)x;read(*,*)y;read(*,*)labels;read(*,*)weights;ym(:,1)=y
  if(allocated(used_weights))deallocate(used_weights)
  if(weighted==1)used_weights=weights
  epsilon_model=svr();nu_model=nu_svr();linear_model=linear_svr();classifier=svc();nu_classifier=nu_svc();kernel_model=kernel_ridge()
  epsilon_model%c=1.3_dp;epsilon_model%gamma=.3_dp;epsilon_model%tol=1.e-6_dp;epsilon_model%max_iter=limit;epsilon_model%epsilon=.07_dp
  nu_model%c=1.3_dp;nu_model%gamma=.3_dp;nu_model%tol=1.e-6_dp;nu_model%max_iter=limit;nu_model%nu=.3_dp
  linear_model%c=1.3_dp;linear_model%tol=1.e-6_dp;linear_model%max_iter=limit;linear_model%epsilon=.07_dp;linear_model%random_state=17
  classifier%c=1.3_dp;classifier%gamma=.3_dp;classifier%tol=1.e-6_dp;classifier%max_iter=limit
  nu_classifier%nu=.3_dp;nu_classifier%gamma=.3_dp;nu_classifier%tol=1.e-6_dp;nu_classifier%max_iter=limit
  kernel_model%alpha=.3_dp;kernel_model%kernel='rbf';kernel_model%gamma=.3_dp
  if(kernel_mode==1)then
   epsilon_model%kernel='precomputed';nu_model%kernel='precomputed';classifier%kernel='precomputed'
   nu_classifier%kernel='precomputed';kernel_model%kernel='precomputed'
  end if
  if(allocated(leaf))deallocate(leaf)
  select case(kind)
  case(0);allocate(leaf,source=epsilon_model)
  case(1);allocate(leaf,source=nu_model)
  case(2);allocate(leaf,source=linear_model)
  case(3);allocate(leaf,source=kernel_model)
  case(4);allocate(leaf,source=classifier)
  case(5);allocate(leaf,source=nu_classifier)
  end select
  ! Prefit prototypes exercise constructor-only cloning in all subsequent folds.
  if(kind>=4)then
   call fit_search_native(leaf,x,yi=labels,sample_weight=used_weights)
  else
   call fit_search_native(leaf,x,yr=2*y+1,sample_weight=used_weights)
  end if
  workflow=pipeline();target_model=transformed_target_regressor()
  if(allocated(model))deallocate(model)
  select case(graph)
  case(0);allocate(model,source=leaf)
  case(1,3)
   last=1;if(graph==3)last=2
   allocate(workflow%steps(last))
   if(graph==3)then
    workflow%steps(1)%name='pass';workflow%steps(1)%action='passthrough'
   end if
   workflow%steps(last)%name='regression';allocate(workflow%steps(last)%model,source=leaf)
   allocate(model,source=workflow)
  case(2)
   allocate(target_model%regressor,source=leaf);allocate(target_model%transformer,source=scale)
   allocate(model,source=target_model)
  end select
  splitter%n_splits=3;options=cross_validation_options();options%cv_splits=splitter%split(n)
  options%return_train_score=.true.;options%scoring='neg_mean_squared_error'
  if(kind>=4)options%scoring='accuracy'
  if(kind>=4)then
   cv=cross_validate(model,x,labels,options,used_weights);oof=cross_val_predict(model,x,labels,options,used_weights)
  else if(rank==1)then
   cv=cross_validate(model,x,y,options,used_weights);oof=cross_val_predict(model,x,y,options,used_weights)
  else
   cv=cross_validate(model,x,ym,options,used_weights);matrix_oof=cross_val_predict(model,x,ym,options,used_weights);oof=matrix_oof%values
  end if
  call emit(cv%test_score);call emit(cv%train_score);call emit(oof)
  options%scoring='auto'
  if(kind>=4)then
   cv=cross_validate(model,x,labels,options,used_weights)
  else if(rank==1)then
   cv=cross_validate(model,x,y,options,used_weights)
  else
   cv=cross_validate(model,x,ym,options,used_weights)
  end if
  call emit(cv%test_score)
  options%scoring='neg_mean_squared_error';if(kind>=4)options%scoring='accuracy'
  parameter_name='C';range=[param(.7_dp),param(1.3_dp)]
  if(kind==3)then;parameter_name='alpha';range=[param(.1_dp),param(.3_dp)];end if
  if(kind==5.and.nu_parameter==1)then;parameter_name='nu';range=[param(.2_dp),param(.3_dp)];end if
  if(kernel_mode==2)then;parameter_name='kernel';range=[param('linear'),param('precomputed')];end if
  if(graph==1.or.graph==3)parameter_name='regression__'//parameter_name
  if(graph==2)parameter_name='regressor__'//parameter_name
  search=grid_search_cv();allocate(search%estimator,source=model)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name=parameter_name;search%param_grid(1)%axes(1)%values=range
  search%cv_splits=options%cv_splits;search%scoring=options%scoring
  learning_options=learning_curve_options();learning_options%cross_validation_options=options
  learning_options%train_sizes=[.5_dp,1._dp]
  if(kind>=4)then
   call search%fit(x,labels,used_weights);prediction=real(search%predict_class(x),dp)
   curve=validation_curve(model,x,labels,parameter_name,range,options,used_weights)
   learning=learning_curve(model,x,labels,learning_options,used_weights)
   permutations=permutation_test_score(model,x,labels,options,n_permutations=2,random_state=17,sample_weight=used_weights)
  else if(rank==1)then
   call search%fit(x,y,used_weights);prediction=search%predict(x)
   curve=validation_curve(model,x,y,parameter_name,range,options,used_weights)
   learning=learning_curve(model,x,y,learning_options,used_weights)
   permutations=permutation_test_score(model,x,y,options,n_permutations=2,random_state=17,sample_weight=used_weights)
  else
   call search%fit(x,ym,used_weights);values=search%predict_matrix(x);prediction=values(:,1)
   curve=validation_curve(model,x,ym,parameter_name,range,options,used_weights)
   learning=learning_curve(model,x,ym,learning_options,used_weights)
   permutations=permutation_test_score(model,x,ym,options,n_permutations=2,random_state=17,sample_weight=used_weights)
  end if
  call emit(search%cv_results_%split_test_score(:,:,1));call emit(reshape(prediction,[n,1]))
  call emit(curve%train_score);call emit(curve%test_score);call emit(learning%train_score);call emit(learning%test_score)
  call emit(reshape([permutations%score,permutations%pvalue,permutations%permutation_scores],[4,1]))
  write(*,'(*(i0,1x))')search%best_index_-1,learning%train_sizes
  deallocate(x,y,ym,labels,weights)
 end do
 contains
 subroutine emit(a)
 real(dp),intent(in)::a(:,:)
 write(*,'(*(i0,1x))')shape(a)
 write(*,'(*(es25.17e3,1x))')reshape(transpose(a),[size(a)])
 end subroutine
end program
