program reference_pipeline_matrix_driver
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_validation,only:cross_val_predict,cross_validation_options
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:pca
 use sklearn_linear_model,only:linear_regression,ridge
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_multitask,only:multi_task_elastic_net,multi_task_lasso,multi_task_elastic_net_cv,multi_task_lasso_cv
 use sklearn_tree,only:decision_tree_regressor,extra_tree_regressor
 use sklearn_ensemble,only:random_forest_regressor,extra_trees_regressor
 use sklearn_neighbors,only:kneighbors_regressor,radius_neighbors_regressor
 use sklearn_dummy,only:dummy_regressor
 use sklearn_neural_network,only:mlp_regressor
 implicit none
 type(cross_validation_options)::options
 type(pipeline)::pipe,fresh,inner
 type(standard_scaler)::scaler
 type(pca)::projection
 class(*),allocatable::model
 real(dp),allocatable::x(:,:),y(:,:),query(:,:),truth(:,:),weights(:),score_weights(:),prediction(:,:),vector(:)
 integer::kind,n,p,q,nq,prefix,rank,weighted,score_weighted,refit,ios,i,tail,j,warm,cv
 do
  read(*,*,iostat=ios)kind,n,p,q,nq,prefix,rank,weighted,score_weighted,refit,warm,cv
  if(ios/=0)exit
  allocate(x(n,p),y(n,q),query(nq,p),truth(nq,q))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,n;read(*,*)y(i,:);end do
  do i=1,nq;read(*,*)query(i,:);end do
  do i=1,nq;read(*,*)truth(i,:);end do
  if(weighted==1)then
   allocate(weights(n));read(*,*)weights
  end if
  if(score_weighted==1)then
   allocate(score_weights(nq));read(*,*)score_weights
  end if
  select case(kind)
  case(6);allocate(linear_regression::model)
  case(7);allocate(ridge::model)
  case(8);allocate(kernel_ridge::model)
  case(9);allocate(gaussian_process_regressor::model)
  case(10);allocate(multi_task_elastic_net::model)
  case(11);allocate(multi_task_lasso::model)
  case(16);allocate(decision_tree_regressor::model)
  case(17);allocate(extra_tree_regressor::model)
  case(18);allocate(random_forest_regressor::model)
  case(19);allocate(extra_trees_regressor::model)
  case(20);allocate(multi_task_elastic_net_cv::model)
  case(21);allocate(multi_task_lasso_cv::model)
  case(25);allocate(kneighbors_regressor::model)
  case(27);allocate(radius_neighbors_regressor::model)
  case(29);allocate(dummy_regressor::model)
  case(31);allocate(mlp_regressor::model)
  case default;call require(.false.,'unknown matrix pipeline model')
  end select
  select type(model)
  type is(ridge);model%alpha=.3_dp
  type is(kernel_ridge);model%alpha=.3_dp
  type is(gaussian_process_regressor);model%alpha=.01_dp
  class is(multi_task_elastic_net)
   model%alpha=.05_dp;model%tol=1.e-8_dp;model%max_iter=5000;model%warm_start=warm==1
  class is(decision_tree_regressor)
   model%max_depth=3;model%random_state=42;call model%set_max_features(p)
  class is(random_forest_regressor)
   model%n_estimators=5;model%max_depth=3;model%random_state=42;model%warm_start=warm==1;call model%set_max_features(p)
  type is(kneighbors_regressor);model%n_neighbors=3
  type is(radius_neighbors_regressor);model%radius=3
  type is(mlp_regressor)
   model%hidden_layer_sizes=[3];model%activation='tanh';model%solver='sgd';model%random_state=42
   model%max_iter=4;model%batch_size=7;model%shuffle=.false.;model%alpha=.01_dp;model%learning_rate_init=.02_dp
   model%tol=1.e-8_dp;model%n_iter_no_change=100;model%momentum=.4_dp;model%warm_start=warm==1
  end select
  select type(model)
  class is(multi_task_elastic_net_cv)
   model%cv=3;model%alphas=[.02_dp,.1_dp,.5_dp];model%l1_ratios=[.3_dp,.8_dp]
  end select
  pipe=fresh;inner=fresh
  if(prefix==3)then
   allocate(inner%steps(2));inner%steps(1)%name='scale';allocate(inner%steps(1)%model,source=scaler)
   inner%steps(2)%name='model';allocate(inner%steps(2)%model,source=model)
   allocate(pipe%steps(2));pipe%steps(1)%name='skip';pipe%steps(1)%action='passthrough'
   pipe%steps(2)%name='nested';allocate(pipe%steps(2)%model,source=inner)
  else
   tail=1;if(prefix>=1)tail=tail+1;if(prefix==2)tail=tail+1
   allocate(pipe%steps(tail));pipe%steps(tail)%name='model';allocate(pipe%steps(tail)%model,source=model)
   if(prefix>=1)then
    pipe%steps(1)%name='scale';allocate(pipe%steps(1)%model,source=scaler)
   end if
   if(prefix==2)then
    projection%n_components=2;pipe%steps(2)%name='pca';allocate(pipe%steps(2)%model,source=projection)
   end if
  end if
  do j=1,merge(2,1,refit>0)
   if(j==2)then
    x=x+spread([(real(i,dp)/10,i=1,p)],1,n);y=y+.1_dp
   end if
   if((j==1.and.refit==2).or.(rank==1.and..not.(j==1.and.refit==3)))then
    call pipe%fit(x,y(:,1),weights)
   else
    call pipe%fit(x,y,weights)
   end if
  end do
  if(cv==1)then
   options%cv=3;prediction=cross_val_predict(pipe,x,y(:,1),options)
  else if(rank==1)then
   vector=pipe%predict(query);prediction=reshape(vector,[nq,1])
  else
   prediction=pipe%predict_matrix(query)
  end if
  print *,size(prediction,1),size(prediction,2),pipe%n_features_in_,pipe%target_rank_,pipe%bridge_kind()
  do i=1,size(prediction,1)
   print '(*(es26.17e3,1x))',prediction(i,:)
  end do
  if(rank==1)then
   print '(*(es26.17e3,1x))',pipe%score(query,truth(:,1),score_weights)
  else
   print '(*(es26.17e3,1x))',pipe%score(query,truth,score_weights)
  end if
  call require(pipe%is_fitted(),'matrix pipeline fitted flag')
  deallocate(model,x,y,query,truth,prediction)
  if(allocated(vector))deallocate(vector)
  if(allocated(weights))deallocate(weights)
  if(allocated(score_weights))deallocate(score_weights)
 end do
end program
