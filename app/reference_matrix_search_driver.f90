program reference_matrix_search_driver
 use sklearn_search,only:grid_search_cv,randomized_search_cv,search_cv_results
 use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier,radius_neighbors_regressor
 use sklearn_dummy,only:dummy_classifier,dummy_regressor
 use sklearn_neural_network,only:mlp_classifier,mlp_regressor
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:pca
 use sklearn_validation,only:cross_validate,cross_val_score,cross_val_predict,cross_validation_options, &
  cross_validation_result,matrix_cv_prediction,learning_curve,validation_curve,learning_curve_options, &
  learning_curve_result,validation_curve_result
 use sklearn_parameter_space,only:parameter_value,param,parameter_set
 use sklearn_sgd,only:sgd_regressor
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
 class(grid_search_cv),allocatable::search
 integer::ngrids,niter,search_seed,refitmode,returntrain,g,h,axis,naxis,nc,nf,nm,k,t
 character(64)::refit_name,response_name
 class(*),allocatable::model
 type(gaussian_nb)::nb
 type(linear_regression)::linear
 type(ridge)::ridge_base
 type(sgd_regressor)::streaming_base
 type(learning_curve_options)::learning_options
 type(learning_curve_result)::learning
 type(validation_curve_result)::curve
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
 if(warm==1) call matrix_model_fit(model,x,y,weights,options%matrix_base_estimator)

 read(*,*)ngrids,niter,search_seed,refitmode,returntrain,refit_name,response_name
 if(operation=='random') then
  allocate(randomized_search_cv::search)
  select type(search)
  type is(randomized_search_cv);search%n_iter=niter;search%random_state=search_seed
  end select
 else
  allocate(grid_search_cv::search)
 end if
 search%estimator=model;search%cv=options%cv
 if(allocated(options%matrix_base_estimator)) search%matrix_base_estimator=options%matrix_base_estimator
 if(allocated(options%cv_splits)) search%cv_splits=options%cv_splits
 search%scoring=options%scoring
 if(allocated(options%scorers)) search%scorers=options%scorers
 search%refit=refitmode/=0;search%return_train_score=returntrain==1
 if(refit_name/='none') search%refit_metric=refit_name
 if(refitmode==2) search%refit_func=>last_candidate
 allocate(search%param_grid(ngrids))
 do g=1,ngrids
  read(*,*)naxis;allocate(search%param_grid(g)%axes(naxis))
  do axis=1,naxis
   read(*,*)param_name,nvalues,valuekind
   search%param_grid(g)%axes(axis)%name=trim(param_name)
   allocate(search%param_grid(g)%axes(axis)%values(nvalues))
   if(valuekind==4) then
    do i=1,nvalues
     read(*,*)name;search%param_grid(g)%axes(axis)%values(i)=param(trim(name))
    end do
   else
    deallocate(bits);allocate(bits(nvalues))
    if(allocated(values)) deallocate(values)
    allocate(values(nvalues));read(*,*)bits;values=transfer(bits,values)
    do i=1,nvalues
     select case(valuekind)
     case(1);search%param_grid(g)%axes(axis)%values(i)=param(values(i))
     case(2);search%param_grid(g)%axes(axis)%values(i)=param(int(values(i)))
     case(3);search%param_grid(g)%axes(axis)%values(i)=param(values(i)/=0)
     case(5);search%param_grid(g)%axes(axis)%values(i)=param()
     end select
    end do
   end if
  end do
 end do
 select case(targetkind)
 case(0);call search%fit(x,int(y),weights)
 case(1);call search%fit(x,y,weights)
 case(2);call search%fit(x,y/=0,weights)
 end select
 nc=size(search%cv_results_%params);nf=search%n_splits_;nm=size(search%cv_results_%metric_names)
 call require(all(search%cv_results_%fit_time>=0).and.all(search%cv_results_%score_time>=0), &
  'matrix search timings must be nonnegative')
 write(*,*)nc,nf,nm,search%best_index_,merge(1,0,search%best_score_available_),merge(1,0,allocated(search%best_estimator_))
 write(*,'(es26.17e3)')search%best_score_
 do k=1,nm
  write(*,*)trim(search%cv_results_%metric_names(k))
 end do
 do i=1,nc
  write(*,*)size(search%cv_results_%params(i)%items)
  do j=1,size(search%cv_results_%params(i)%items)
   associate(item=>search%cv_results_%params(i)%items(j))
    write(*,*)item%name,item%value%kind
    select case(item%value%kind)
    case(1);write(*,'(es26.17e3)')item%value%real
    case(2);write(*,*)item%value%integer
    case(3);write(*,*)merge(1,0,item%value%logical)
    case(4);write(*,*)item%value%text
    case(5);write(*,*)'none'
    end select
   end associate
  end do
  write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(i,:)
  write(*,'(*(es26.17e3,1x))')search%cv_results_%std_test_score(i,:)
  write(*,*)search%cv_results_%rank_test_score(i,:)
  if(returntrain==1) then
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_train_score(i,:)
   write(*,'(*(es26.17e3,1x))')search%cv_results_%std_train_score(i,:)
  end if
  do j=1,nf
   write(*,'(*(es26.17e3,1x))')search%cv_results_%split_test_score(i,j,:)
   if(returntrain==1) write(*,'(*(es26.17e3,1x))')search%cv_results_%split_train_score(i,j,:)
  end do
 end do
 if(refitmode/=0) then
  call require(search%refit_time_>=0,'search refit time must be nonnegative')
  prediction=search%matrix_response(x,trim(response_name))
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
 end if
contains
 integer function last_candidate(results) result(index)
  type(search_cv_results),intent(in)::results
  index=size(results%params)
 end function
end program
