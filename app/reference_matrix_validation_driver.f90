program reference_matrix_validation_driver
 use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier,radius_neighbors_regressor
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_neural_network,only:mlp_classifier,mlp_regressor
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:pca
 use sklearn_validation,only:cross_validate,cross_val_score,cross_val_predict,cross_validation_options, &
  cross_validation_result,matrix_cv_prediction,learning_curve,validation_curve,learning_curve_options, &
  learning_curve_result,validation_curve_result,permutation_test_score,permutation_score_result
 use sklearn_parameter_space,only:parameter_value,param,parameter_set
 use sklearn_sgd,only:sgd_regressor,sgd_classifier
 use sklearn_matrix_models,only:matrix_model_fit,matrix_model_predict,matrix_model_set_params
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,multi_output_regressor,regressor_chain
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_linear_model,only:linear_regression,ridge
 use sklearn_ridge_classification,only:ridge_classifier,ridge_classifier_cv
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_multitask,only:multi_task_elastic_net,multi_task_lasso,multi_task_elastic_net_cv,multi_task_lasso_cv
 use sklearn_tree,only:decision_tree_classifier,extra_tree_classifier,decision_tree_regressor,extra_tree_regressor
 use sklearn_ensemble,only:random_forest_classifier,extra_trees_classifier,random_forest_regressor,extra_trees_regressor
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_negative_inf
 implicit none
 type(pipeline)::matrix_pipeline,inner_pipeline
 type(standard_scaler)::pipeline_scaler
 type(pca)::pipeline_projection
 integer::requested_kind,pipeline_prefix,pipeline_tail
 logical::pipeline_requested
 type(parameter_set)::controls
 integer::ncontrols,control_kind,control_index
 integer(int64)::control_bits
 real(dp)::control_number
 class(*),allocatable::model
 type(gaussian_nb)::nb
 type(linear_regression)::linear
 type(ridge)::ridge_base
 type(sgd_regressor)::streaming_base
 type(learning_curve_options)::learning_options
 type(learning_curve_result)::learning
 type(validation_curve_result)::curve
 type(permutation_score_result)::permutation
 integer::nperm,permutation_seed,ngroups
 integer,allocatable::groups(:)
 type(parameter_value),allocatable::parameters(:)
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::prediction
 character(24)::operation,method
 character(64)::name
 character(64)::param_name
 integer::nvalues,valuekind,shuffle_flag,seed,incremental
 real(dp),allocatable::values(:)
 integer::modelkind,basekind,n,p,q,nfolds,nweights,targetkind,custom,warm,nmetrics,i,j,a,b
 integer(int64),allocatable::bits(:)
 real(dp),allocatable::x(:,:),y(:,:),weights(:),scores(:),part(:,:)
 integer,allocatable::labels(:,:)
 read(*,*)operation,method
 read(*,*)modelkind,basekind,n,p,q,nfolds,nweights,targetkind,custom,warm,nmetrics
 requested_kind=modelkind;pipeline_requested=modelkind>=32.and.modelkind<=35
 if(pipeline_requested)modelkind=basekind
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
 case(22);allocate(sgd_regressor::model)
 case(23);allocate(sgd_classifier::model)
 case(24);allocate(kneighbors_classifier::model)
 case(25);allocate(kneighbors_regressor::model)
 case(26);allocate(radius_neighbors_classifier::model)
 case(27);allocate(radius_neighbors_regressor::model)
 case(28);allocate(dummy_classifier::model)
 case(29);allocate(dummy_regressor::model)
 case(30);allocate(mlp_classifier::model)
 case(31);allocate(mlp_regressor::model)
 case(36);allocate(gaussian_nb::model)
 case(37);allocate(ridge_classifier::model)
 case(38);allocate(ridge_classifier_cv::model)
 case default;call require(.false.,'unknown matrix CV driver model')
 end select
 if(modelkind<=5) then
  if(modelkind<=3) then
   allocate(options%matrix_base_estimator,source=nb)
  else if(basekind==2) then
   ridge_base%alpha=.3_dp;allocate(options%matrix_base_estimator,source=ridge_base)
  else if(basekind==3) then
   streaming_base%random_state=42;streaming_base%shuffle=.false.
   streaming_base%learning_rate='constant';streaming_base%eta0=.01_dp;streaming_base%penalty='none'
   allocate(options%matrix_base_estimator,source=streaming_base)
  else
   allocate(options%matrix_base_estimator,source=linear)
  end if
 end if
 select type(model)
 type is(mlp_classifier)
  model%hidden_layer_sizes=[3];model%activation='tanh';model%solver='sgd';model%random_state=42
  model%max_iter=4;model%batch_size=7;model%shuffle=.false.;model%alpha=.01_dp;model%learning_rate_init=.02_dp
  model%tol=1.e-8_dp;model%n_iter_no_change=100;model%momentum=.4_dp;model%warm_start=warm==1
 type is(mlp_regressor)
  model%hidden_layer_sizes=[3];model%activation='tanh';model%solver='sgd';model%random_state=42
  model%max_iter=4;model%batch_size=7;model%shuffle=.false.;model%alpha=.01_dp;model%learning_rate_init=.02_dp
  model%tol=1.e-8_dp;model%n_iter_no_change=100;model%momentum=.4_dp;model%warm_start=warm==1
 end select
 select type(model)
 type is(kneighbors_classifier)
  model%n_neighbors=3;if(p==n) model%metric='precomputed'
 type is(kneighbors_regressor)
  model%n_neighbors=3;if(p==n) model%metric='precomputed'
 type is(radius_neighbors_classifier)
  model%radius=3;if(p==n) model%metric='precomputed'
 type is(radius_neighbors_regressor)
  model%radius=3;if(p==n) model%metric='precomputed'
 type is(dummy_classifier);model%random_state=42
 end select
 if(modelkind>=24.and..not.pipeline_requested) then
  read(*,*)ncontrols;allocate(controls%items(1))
  do control_index=1,ncontrols
   read(*,*)param_name,control_kind;controls%items(1)%name=trim(param_name)
   select case(control_kind)
   case(4);read(*,*)name;controls%items(1)%value=param(trim(name))
   case(5);controls%items(1)%value=param()
   case(6)
    read(*,*)nvalues
    deallocate(bits);allocate(bits(nvalues))
    if(allocated(values)) deallocate(values)
    allocate(values(nvalues));read(*,*)bits;values=transfer(bits,values)
    select type(model)
    type is(dummy_classifier);model%constant_values=int(values)
    type is(dummy_regressor);model%constant_values=values
    type is(mlp_classifier);model%hidden_layer_sizes=int(values)
    type is(mlp_regressor);model%hidden_layer_sizes=int(values)
    class default;call require(.false.,'array controls require a dummy estimator')
    end select
    cycle
   case default
    read(*,*)control_bits;control_number=transfer(control_bits,control_number)
    select case(control_kind)
    case(1);controls%items(1)%value=param(control_number)
    case(2);controls%items(1)%value=param(int(control_number))
    case(3);controls%items(1)%value=param(control_number/=0)
    end select
   end select
   call matrix_model_set_params(model,controls)
  end do
 end if
 select type(model)
 type is(sgd_regressor)
  model%warm_start=warm==1;model%random_state=42;model%shuffle=.false.
  model%learning_rate='constant';model%eta0=.01_dp;model%penalty='none';model%max_iter=5;model%tol=-1
 type is(sgd_classifier)
  model%warm_start=warm==1;model%random_state=42;model%shuffle=.false.;model%loss='log_loss'
  model%learning_rate='constant';model%eta0=.01_dp;model%penalty='none';model%max_iter=5;model%tol=-1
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
 if(pipeline_requested)then
  pipeline_prefix=requested_kind-32
  if(pipeline_prefix==3)then
   allocate(inner_pipeline%steps(2));inner_pipeline%steps(1)%name='scale'
   allocate(inner_pipeline%steps(1)%model,source=pipeline_scaler)
   inner_pipeline%steps(2)%name='model';allocate(inner_pipeline%steps(2)%model,source=model)
   allocate(matrix_pipeline%steps(2));matrix_pipeline%steps(1)%name='skip'
   matrix_pipeline%steps(1)%action='passthrough';matrix_pipeline%steps(2)%name='nested'
   allocate(matrix_pipeline%steps(2)%model,source=inner_pipeline)
  else
   pipeline_tail=1;if(pipeline_prefix>=1)pipeline_tail=2;if(pipeline_prefix==2)pipeline_tail=3
   allocate(matrix_pipeline%steps(pipeline_tail));matrix_pipeline%steps(pipeline_tail)%name='model'
   allocate(matrix_pipeline%steps(pipeline_tail)%model,source=model)
   if(pipeline_prefix>=1)then
    matrix_pipeline%steps(1)%name='scale';allocate(matrix_pipeline%steps(1)%model,source=pipeline_scaler)
   end if
   if(pipeline_prefix==2)then
    pipeline_projection%n_components=2;matrix_pipeline%steps(2)%name='pca'
    allocate(matrix_pipeline%steps(2)%model,source=pipeline_projection)
   end if
  end if
  deallocate(model);allocate(model,source=matrix_pipeline)
  read(*,*)ncontrols
  do control_index=1,ncontrols
   if(allocated(controls%items))deallocate(controls%items)
   allocate(controls%items(1));read(*,*)param_name,control_kind;controls%items(1)%name=trim(param_name)
   select case(control_kind)
   case(4)
    read(*,'(a)')name;controls%items(1)%value=param(trim(name))
   case(5);controls%items(1)%value=param()
   case default
    call require(control_kind/=6,'Pipeline reference driver requires scalar controls')
    read(*,*)control_bits;control_number=transfer(control_bits,control_number)
    select case(control_kind)
    case(1);controls%items(1)%value=param(control_number)
    case(2);controls%items(1)%value=param(int(control_number))
    case(3);controls%items(1)%value=param(control_number/=0)
    end select
   end select
   call matrix_model_set_params(model,controls)
  end do
 end if
 if(warm==1) then
  select type(model)
  type is(sgd_regressor);call model%fit(x,y(:,1),weights)
  type is(sgd_classifier);call model%fit(x,int(y(:,1)),weights)
  class default;call matrix_model_fit(model,x,y,weights,options%matrix_base_estimator)
  end select
 end if
 select case(operation)
 case('permutation','permutation_vector')
  read(*,*)nperm,permutation_seed,ngroups
  if(ngroups>=0) then
   allocate(groups(ngroups));read(*,*)groups
  end if
  if(any(options%scoring==[character(64)::'nan_score','inf_score','negative_inf_score'])) then
   if(operation=='permutation_vector') then
    options%scorer_func=>special_vector_score
   else
    options%matrix_scorer_func=>special_score
   end if
  end if
  if(operation=='permutation_vector') then
   select case(targetkind)
   case(0);permutation=permutation_test_score(model,x,int(y(:,1)),options,nperm,permutation_seed,groups,weights)
   case(1);permutation=permutation_test_score(model,x,y(:,1),options,nperm,permutation_seed,groups,weights)
   end select
  else
   select case(targetkind)
   case(0);permutation=permutation_test_score(model,x,int(y),options,nperm,permutation_seed,groups,weights)
   case(1);permutation=permutation_test_score(model,x,y,options,nperm,permutation_seed,groups,weights)
   case(2);permutation=permutation_test_score(model,x,y/=0,options,nperm,permutation_seed,groups,weights)
   end select
  end if
  write(*,*)size(permutation%permutation_scores)
  write(*,'(*(es26.17e3,1x))')permutation%score,permutation%pvalue
  write(*,'(*(es26.17e3,1x))')permutation%permutation_scores
 case('learning')
  learning_options%cross_validation_options=options
  read(*,*)nvalues,valuekind,shuffle_flag,seed,incremental
  deallocate(bits);allocate(bits(nvalues),values(nvalues));read(*,*)bits;values=transfer(bits,values)
  if(valuekind==1) then
   learning_options%train_sizes=values
  else
   learning_options%train_counts=int(values)
  end if
  learning_options%shuffle=shuffle_flag==1;learning_options%random_state=seed
  learning_options%exploit_incremental_learning=incremental==1;learning_options%return_times=.true.
  select case(targetkind)
  case(0);learning=learning_curve(model,x,int(y),learning_options,weights)
  case(1);learning=learning_curve(model,x,y,learning_options,weights)
  case(2);learning=learning_curve(model,x,y/=0,learning_options,weights)
  end select
  call require(all(learning%fit_time>=0).and.all(learning%score_time>=0),'curve timings must be nonnegative')
  write(*,*)size(learning%train_sizes),size(learning%folds)
  write(*,*)learning%train_sizes
  do i=1,size(learning%train_sizes)
   write(*,'(*(es26.17e3,1x))')learning%train_score(i,:)
   write(*,'(*(es26.17e3,1x))')learning%test_score(i,:)
  end do
 case('curve')
  read(*,*)param_name,nvalues,valuekind
  allocate(parameters(nvalues))
  if(valuekind==4) then
   do i=1,nvalues
    read(*,*)name;parameters(i)=param(trim(name))
   end do
  else
   deallocate(bits);allocate(bits(nvalues),values(nvalues));read(*,*)bits;values=transfer(bits,values)
   do i=1,nvalues
    select case(valuekind)
    case(1);parameters(i)=param(values(i))
    case(2);parameters(i)=param(int(values(i)))
    case(3);parameters(i)=param(values(i)/=0)
    end select
   end do
  end if
  select case(targetkind)
  case(0);curve=validation_curve(model,x,int(y),trim(param_name),parameters,options,weights)
  case(1);curve=validation_curve(model,x,y,trim(param_name),parameters,options,weights)
  case(2);curve=validation_curve(model,x,y/=0,trim(param_name),parameters,options,weights)
  end select
  write(*,*)size(curve%param_range),size(curve%folds)
  do i=1,size(curve%param_range)
   write(*,'(*(es26.17e3,1x))')curve%train_score(i,:)
   write(*,'(*(es26.17e3,1x))')curve%test_score(i,:)
  end do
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
contains
 real(dp) function special_score(estimator,features,targets,name,scoring) result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  character(*),intent(in)::name,scoring
  value=special_value(scoring)
 end function
 real(dp) function special_vector_score(estimator,features,yr,yi) result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  value=special_value(options%scoring)
 end function
 real(dp) function special_value(scoring) result(value)
  character(*),intent(in)::scoring
  select case(scoring)
  case('nan_score');value=ieee_value(0._dp,ieee_quiet_nan)
  case('inf_score');value=ieee_value(0._dp,ieee_positive_inf)
  case('negative_inf_score');value=ieee_value(0._dp,ieee_negative_inf)
  case default;call require(.false.,'unknown special permutation scorer')
  end select
 end function
end program
