program reference_mutable_search_scoring_driver
 use sklearn_common,only:dp
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_linear_model,only:ridge,logistic_regression
 use sklearn_tree,only:decision_tree_classifier
 use sklearn_pipeline,only:pipeline
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_metric_scorers,only:make_scorer,metric_response
 implicit none
 type(iterative_imputer)::imputer
 type(ridge)::r
 type(logistic_regression)::logistic
 type(decision_tree_classifier)::tree
 type(pipeline)::graph
 type(grid_search_cv)::search
 type(parameter_set)::kwargs
 real(dp)::x(36,4),y(36),ym(36,2),score
 integer::labels(36),multi(36,2)
 real(dp),allocatable::a(:),b(:,:),proba(:,:),decision(:,:)
 integer,allocatable::predicted(:),classes(:,:)
 integer::modelkind,mode,seed,posterior,train,i,j,unit,k
 character(1024)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)modelkind,mode,seed,posterior,train;close(unit)
 do i=1,36
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=x(i,1)-.7_dp*x(i,2)+x(i,3);labels(i)=merge(1,0,y(i)>0)
  ym(i,:)=[y(i),x(i,2)+.2_dp*x(i,4)];multi(i,:)=[mod(i,2),mod(i/2,2)]
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%sample_posterior=posterior==1;imputer%random_state=seed
 r%alpha=.5_dp;r%solver='lsqr';r%tol=1.e-12_dp
 logistic%solver='lbfgs';logistic%c=.7_dp;logistic%tol=1.e-10_dp;logistic%max_iter=300
 tree%max_depth=3;tree%random_state=seed
 allocate(graph%steps(2));graph%steps(1)%name='impute';graph%steps(2)%name='tail'
 allocate(graph%steps(1)%model,source=imputer)
 select case(modelkind)
 case(1,3);allocate(graph%steps(2)%model,source=r)
 case(2);allocate(graph%steps(2)%model,source=logistic)
 case(4);allocate(graph%steps(2)%model,source=tree)
 end select
 allocate(search%estimator,source=graph);search%cv=3;search%return_train_score=train==1
 allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='impute__max_iter';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
 select case(mode)
 case(0)
  search%scoring='auto'
 case(1)
  search%scoring='neg_mean_squared_error'
  if(modelkind==2.or.modelkind==4)search%scoring='neg_log_loss'
 case(2)
  allocate(search%scorers(2));search%refit_metric='first'
  search%scorers(1)%name='first';search%scorers(2)%name='second'
  if(modelkind==1.or.modelkind==3)then
   search%scorers(1)%scoring='neg_mean_squared_error';search%scorers(2)%scoring='neg_root_mean_squared_error'
  else
   search%scorers(1)%scoring='neg_log_loss';search%scorers(2)%scoring='roc_auc'
  end if
 case(3)
  allocate(search%scorers(3));search%refit_metric='first'
  search%scorers(1)%name='first';search%scorers(2)%name='second';search%scorers(3)%name='third'
  if(modelkind==1.or.modelkind==3)then
   search%scorers(1)%scoring='r2';search%scorers(2)%scoring='neg_mean_absolute_error';search%scorers(3)%metric=make_scorer(scaled_mse,greater_is_better=.false.)
  else
   search%scorers(1)%scoring='accuracy';search%scorers(2)%scoring='roc_auc';search%scorers(3)%scoring='average_precision'
  end if
 case(4,5)
  allocate(search%scorers(2));search%refit_metric='second'
  search%scorers(1)%name='first';search%scorers(2)%name='second'
  allocate(kwargs%items(1));kwargs%items(1)%name='pos_label';kwargs%items(1)%value=param(mode-4)
  search%scorers(1)%metric=make_scorer(mean_response,'predict_proba',kwargs=kwargs)
  kwargs%items(1)%value=param(5-mode);search%scorers(2)%metric=make_scorer(mean_response,'predict_proba',kwargs=kwargs)
 end select
 select case(modelkind)
 case(1);call search%fit(x,y)
 case(2);call search%fit(x,labels)
 case(3);call search%fit(x,ym)
 case(4);call search%fit(x,multi)
 end select
 do k=1,size(search%cv_results_%mean_test_score,2)
  write(*,'(*(es25.16e3,1x))')search%cv_results_%split_test_score(:,:,k),search%cv_results_%mean_test_score(:,k),search%cv_results_%std_test_score(:,k),real(search%cv_results_%rank_test_score(:,k),dp)
  if(train==1)write(*,'(*(es25.16e3,1x))')search%cv_results_%split_train_score(:,:,k),search%cv_results_%mean_train_score(:,k),search%cv_results_%std_train_score(:,k)
 end do
 write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_
 select case(modelkind)
 case(1)
  a=search%predict_mutable(x(:9,:));write(*,'(*(es25.16e3,1x))')a
  score=search%score_mutable(x(:9,:),y(:9));write(*,'(*(es25.16e3,1x))')score
  a=search%predict_mutable(x(:9,:));write(*,'(*(es25.16e3,1x))')a
 case(2)
  predicted=search%predict_class_mutable(x(:9,:));write(*,'(*(es25.16e3,1x))')real(predicted,dp)
  score=search%score_mutable(x(:9,:),labels(:9));write(*,'(*(es25.16e3,1x))')score
  proba=search%predict_proba_mutable(x(:9,:));decision=search%decision_function_mutable(x(:9,:))
  write(*,'(*(es25.16e3,1x))')proba,decision
 case(3)
  b=search%predict_matrix_mutable(x(:9,:));write(*,'(*(es25.16e3,1x))')b
  score=search%score_mutable(x(:9,:),ym(:9,:));write(*,'(*(es25.16e3,1x))')score
  b=search%predict_matrix_mutable(x(:9,:));write(*,'(*(es25.16e3,1x))')b
 case(4)
  classes=search%predict_class_matrix_mutable(x(:9,:));write(*,'(*(es25.16e3,1x))')real(classes,dp)
  score=search%score_mutable(x(:9,:),multi(:9,:));write(*,'(*(es25.16e3,1x))')score
 end select
contains
 real(dp)function scaled_mse(y,response,kwargs,sample_weight)result(value)
  real(dp),intent(in)::y(:,:)
  type(metric_response),intent(in)::response
  type(parameter_set),intent(in)::kwargs
  real(dp),optional,intent(in)::sample_weight(:)
  value=1.5_dp*sum((y-response%values)**2)/size(y)
 end function
 real(dp)function mean_response(y,response,kwargs,sample_weight)result(value)
  real(dp),intent(in)::y(:,:)
  type(metric_response),intent(in)::response
  type(parameter_set),intent(in)::kwargs
  real(dp),optional,intent(in)::sample_weight(:)
  value=sum(response%values)/size(response%values)
 end function
end program
