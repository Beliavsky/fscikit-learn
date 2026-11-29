program reference_matrix_validation_driver
 use sklearn_common,only:dp,require
 use sklearn_validation,only:cross_validate,cross_val_score,cross_val_predict,cross_validation_options, &
  cross_validation_result,matrix_cv_prediction
 use sklearn_matrix_models,only:matrix_model_fit,matrix_model_predict
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,multi_output_regressor,regressor_chain
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_linear_model,only:linear_regression,ridge
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_multitask,only:multi_task_elastic_net,multi_task_lasso,multi_task_elastic_net_cv,multi_task_lasso_cv
 use sklearn_tree,only:decision_tree_classifier,extra_tree_classifier,decision_tree_regressor,extra_tree_regressor
 use sklearn_ensemble,only:random_forest_classifier,extra_trees_classifier,random_forest_regressor,extra_trees_regressor
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 class(*),allocatable::model
 type(gaussian_nb)::nb
 type(linear_regression)::linear
 type(ridge)::ridge_base
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::prediction
 character(24)::operation,method
 character(64)::name
 integer::modelkind,basekind,n,p,q,nfolds,nweights,targetkind,custom,warm,nmetrics,i,j,a,b
 integer(int64),allocatable::bits(:)
 real(dp),allocatable::x(:,:),y(:,:),weights(:),scores(:),part(:,:)
 integer,allocatable::labels(:,:)
 read(*,*)operation,method
 read(*,*)modelkind,basekind,n,p,q,nfolds,nweights,targetkind,custom,warm,nmetrics
 allocate(x(n,p),y(n,q),bits(p))
 do i=1,n
  read(*,*)bits;x(i,:)=transfer(bits,x(i,:))
 end do
 deallocate(bits);allocate(bits(q))
 do i=1,n
  read(*,*)bits;y(i,:)=transfer(bits,y(i,:))
 end do
 if(nweights>=0) then
  allocate(weights(nweights));deallocate(bits);allocate(bits(nweights))
  read(*,*)bits;weights=transfer(bits,weights)
 end if
 options%cv=nfolds;options%method=method
 if(custom==1) then
  allocate(options%cv_splits(nfolds))
  do i=1,nfolds
   read(*,*)a,b
   allocate(options%cv_splits(i)%train(a),options%cv_splits(i)%test(b))
   read(*,*)options%cv_splits(i)%train
   read(*,*)options%cv_splits(i)%test
  end do
 end if
 if(nmetrics==1) then
  read(*,*)options%scoring
 else
  allocate(options%scorers(nmetrics))
  do i=1,nmetrics
   read(*,*)name;options%scorers(i)%name=name;options%scorers(i)%scoring=name
  end do
 end if
 select case(modelkind)
 case(1);allocate(multi_output_classifier::model)
 case(2);allocate(classifier_chain::model)
 case(3);allocate(one_vs_rest_classifier::model)
 case(4);allocate(multi_output_regressor::model)
 case(5);allocate(regressor_chain::model)
 case(6);allocate(linear_regression::model)
 case(7);allocate(ridge::model)
 case(8);allocate(kernel_ridge::model)
 case(9);allocate(gaussian_process_regressor::model)
 case(10);allocate(multi_task_elastic_net::model)
 case(11);allocate(multi_task_lasso::model)
 case(12);allocate(decision_tree_classifier::model)
 case(13);allocate(extra_tree_classifier::model)
 case(14);allocate(random_forest_classifier::model)
 case(15);allocate(extra_trees_classifier::model)
 case(16);allocate(decision_tree_regressor::model)
 case(17);allocate(extra_tree_regressor::model)
 case(18);allocate(random_forest_regressor::model)
 case(19);allocate(extra_trees_regressor::model)
 case(20);allocate(multi_task_elastic_net_cv::model)
 case(21);allocate(multi_task_lasso_cv::model)
 case default;call require(.false.,'unknown matrix CV driver model')
 end select
 if(modelkind<=5) then
  if(modelkind<=3) then
   allocate(options%matrix_base_estimator,source=nb)
  else if(basekind==2) then
   ridge_base%alpha=.3_dp;allocate(options%matrix_base_estimator,source=ridge_base)
  else
   allocate(options%matrix_base_estimator,source=linear)
  end if
 end if
 select type(model)
 type is(ridge);model%alpha=.3_dp
 type is(kernel_ridge)
  model%alpha=.3_dp;if(p==n) model%kernel='precomputed'
 type is(gaussian_process_regressor);model%alpha=.01_dp
 class is(multi_task_elastic_net)
  model%alpha=.05_dp;model%tol=1.e-8_dp;model%max_iter=5000;model%warm_start=warm==1
 class is(decision_tree_classifier)
  model%max_depth=3;model%random_state=42;call model%set_max_features(p)
 class is(decision_tree_regressor)
  model%max_depth=3;model%random_state=42;call model%set_max_features(p)
 class is(random_forest_classifier)
  model%n_estimators=5;model%max_depth=3;model%random_state=42;model%warm_start=warm==1
  call model%set_max_features(p)
 class is(random_forest_regressor)
  model%n_estimators=5;model%max_depth=3;model%random_state=42;model%warm_start=warm==1
  call model%set_max_features(p)
 end select
 select type(model)
 class is(multi_task_elastic_net_cv)
  model%cv=3;model%alphas=[.02_dp,.1_dp,.5_dp];model%l1_ratios=[.3_dp,.8_dp]
 end select
 if(warm==1) call matrix_model_fit(model,x,y,weights,options%matrix_base_estimator)
 select case(operation)
 case('validate')
  options%return_train_score=.true.;options%return_indices=.true.;options%return_estimator=.true.
  select case(targetkind)
  case(0);cv=cross_validate(model,x,int(y),options,weights)
  case(1);cv=cross_validate(model,x,y,options,weights)
  case(2);cv=cross_validate(model,x,y/=0,options,weights)
  end select
  write(*,*)cv%n_splits,size(cv%metric_names)
  do i=1,cv%n_splits
   write(*,*)size(cv%indices(i)%train),size(cv%indices(i)%test)
   write(*,*)cv%indices(i)%train
   write(*,*)cv%indices(i)%test
   write(*,'(*(es26.17e3,1x))')cv%test_score(i,:)
   write(*,'(*(es26.17e3,1x))')cv%train_score(i,:)
  end do
 case('score')
  select case(targetkind)
  case(0);scores=cross_val_score(model,x,int(y),options,weights)
  case(1);scores=cross_val_score(model,x,y,options,weights)
  case(2);scores=cross_val_score(model,x,y/=0,options,weights)
  end select
  write(*,*)size(scores)
  write(*,'(*(es26.17e3,1x))')scores
 case('predict')
  select case(targetkind)
  case(0);prediction=cross_val_predict(model,x,int(y),options,weights)
  case(1);prediction=cross_val_predict(model,x,y,options,weights)
  case(2);prediction=cross_val_predict(model,x,y/=0,options,weights)
  end select
  if(allocated(prediction%outputs)) then
   write(*,*)'list',size(prediction%outputs)
   do j=1,size(prediction%outputs)
    write(*,*)size(prediction%outputs(j)%classes),size(prediction%outputs(j)%values,2)
    write(*,*)prediction%outputs(j)%classes
    do i=1,n
     write(*,'(*(es26.17e3,1x))')prediction%outputs(j)%values(i,:)
    end do
   end do
  else
   write(*,*)'array',size(prediction%values,2),merge(1,0,prediction%vector_response)
   do i=1,n
    write(*,'(*(es26.17e3,1x))')prediction%values(i,:)
   end do
  end if
 end select
end program
