program reference_sgd_outlier_composition
 use sklearn_common,only:dp
 use sklearn_sgd_one_class,only:sgd_one_class_svm
 use sklearn_isolation_bridge,only:fit_isolation_storage,isolation_response,isolation_leaf,outlier_supported
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:clone_model,model_score_samples
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,search_regression,search_decisions
 use sklearn_search,only:grid_search_cv
 implicit none
 type(sgd_one_class_svm)::e
 type(standard_scaler)::scale
 type(pipeline)::inner
 type(grid_search_cv)::search
 type(parameter_set)::params
 type(composition_matrix)::input,query_input
 class(*),allocatable::model,fresh
 real(dp),allocatable::x(:,:),query(:,:),w(:),y(:),scores(:)
 integer,allocatable::labels(:)
 integer::u,v,n,p,kind,storage,method,weighted,setting,prefit,seed,job,scorer,boot,i,original
 character(512)::file
 character(48)::prefix
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,kind,storage,method,weighted,setting,prefit,seed,job,scorer,boot
 allocate(x(n,p),query(7,p),y(n))
 do i=1,n
  read(u,*)x(i,:),y(i)
 end do
 if(weighted==1)then
  allocate(w(n));read(u,*)w
 end if
 do i=1,7
  read(u,*)query(i,:)
 end do
 close(u)
 if(storage==0)then
  input%dense=x;query_input%dense=query
 else
  input%sparse=csr_from_dense(x);query_input%sparse=csr_from_dense(query)
 end if
 allocate(params%items(11))
 params%items(1)%name='nu';params%items(1)%value=param(.4_dp)
 params%items(2)%name='eta0';params%items(2)%value=param(.03_dp)
 params%items(3)%name='power_t';params%items(3)%value=param(.6_dp)
 params%items(4)%name='tol';params%items(4)%value=param()
 params%items(5)%name='max_iter';params%items(5)%value=param(8)
 params%items(6)%name='random_state';params%items(6)%value=param(seed)
 params%items(7)%name='learning_rate';params%items(7)%value=param('constant')
 params%items(8)%name='fit_intercept';params%items(8)%value=param(setting/=2)
 params%items(9)%name='shuffle';params%items(9)%value=param(mod(setting,2)==1)
 params%items(10)%name='warm_start';params%items(10)%value=param(prefit==1)
 params%items(11)%name='average';params%items(11)%value=param(.false.)
 select case(setting)
 case(1)
  params%items(7)%value=param('optimal');params%items(11)%value=param(.true.)
 case(2)
  params%items(7)%value=param('invscaling');params%items(11)%value=param(5);params%items(4)%value=param(.001_dp)
 case(3)
  params%items(7)%value=param('adaptive');params%items(11)%value=param(1000);params%items(4)%value=param(.001_dp)
 end select
 call set_search_params(e,params)
 if(prefit==1)call e%fit(x)
 prefix=''
 if(kind==0)then
  allocate(model,source=e)
 else
  allocate(inner%steps(merge(1,2,kind==1)))
  i=1
  if(kind/=1)then
   scale%with_mean=.false.;inner%steps(1)%name='scale';allocate(inner%steps(1)%model,source=scale);i=2
  end if
  inner%steps(i)%name='detector';allocate(inner%steps(i)%model,source=e);prefix='detector__'
  if(kind==3)then
   allocate(pipeline::model)
   select type(m=>model)
   type is(pipeline)
    allocate(m%steps(1));m%steps(1)%name='inner';allocate(m%steps(1)%model,source=inner)
   end select
   prefix='inner__detector__'
  else
   allocate(model,source=inner)
  end if
 end if
 do i=1,11
  params%items(i)%name=trim(prefix)//params%items(i)%name
 end do
 call set_search_params(model,params);original=fitted_count(model)
 if(job==1)then
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(3))
  search%param_grid(1)%axes(1)%name=trim(prefix)//'average';search%param_grid(1)%axes(1)%values=[param(.false.),param(.true.)]
  search%param_grid(1)%axes(2)%name=trim(prefix)//'eta0';search%param_grid(1)%axes(2)%values=[param(.01_dp),param(.03_dp)]
  search%param_grid(1)%axes(3)%name=trim(prefix)//'max_iter';search%param_grid(1)%axes(3)%values=[param(5),param(8)]
  search%cv=3;search%return_train_score=.true.
  select case(scorer)
  case(0);search%scorer_func=>mean_score;call search%fit(x,sample_weight=w)
  case(1);search%scoring='roc_auc';call search%fit(x,y,w)
  case(2);search%scoring='average_precision';call search%fit(x,y,w)
  case(3);search%scoring='accuracy';call search%fit(x,y,w)
  end select
  call emit('search_meta',real([search%best_index_,search%n_splits_,size(search%cv_results_%params)],dp))
  call emit('best_score',[search%best_score_]);call emit('mean_test',search%cv_results_%mean_test_score(:,1))
  call emit('std_test',search%cv_results_%std_test_score(:,1));call emit('ranks',real(search%cv_results_%rank_test_score(:,1),dp))
  call matrix('split_test',search%cv_results_%split_test_score(:,:,1));call matrix('split_train',search%cv_results_%split_train_score(:,:,1))
  call emit('prototype_fitted',real([fitted_count(search%estimator)],dp))
  call emit('search_prediction',search%predict(query));call emit('search_labels',real(search%predict_class(query),dp))
  call matrix('search_decision',search%decision_function(query));call emit('search_scores',search%score_samples(query))
  call snapshot(search%best_estimator_)
 else
  if(prefit==1)then
   call clone_model(model,fresh);call move_alloc(fresh,model)
  end if
  if(isolation_leaf(model))then
   if(method==1)then
    call fit_isolation_storage(model,input,w,labels)
   else
    call fit_isolation_storage(model,input,w)
   end if
  else
   select type(m=>model)
   type is(pipeline)
    if(method==1)then
     if(storage==0)then
      labels=m%fit_predict(x,sample_weight=w)
     else
      labels=m%fit_predict(input%sparse,sample_weight=w)
     end if
    else if(method==2)then
     if(storage==0)then
      call m%fit(x,y,sample_weight=w)
     else
      call m%fit(input%sparse,y,sample_weight=w)
     end if
    else
     if(storage==0)then
      call m%fit(x,sample_weight=w)
     else
      call m%fit(input%sparse,sample_weight=w)
     end if
    end if
   end select
  end if
  if(method==1)call emit('fit_predict',real(labels,dp))
  call emit('prototype_fitted',real([original],dp));call snapshot(model)
 end if
 close(v)
contains
 recursive integer function fitted_count(model)result(count)
  class(*),intent(in)::model
  count=0
  select type(model)
  type is(sgd_one_class_svm)
   if(allocated(model%coef_))count=1
  type is(pipeline);count=fitted_count(model%steps(size(model%steps))%model)
  end select
 end function
 recursive subroutine metadata(model)
  class(*),intent(in)::model
  select type(m=>model)
  type is(sgd_one_class_svm)
   call emit('meta',[m%offset_,real(m%n_iter_,dp),m%t_,real(m%n_features_in_,dp)])
   call emit('coef',m%coef_)
  type is(pipeline);call metadata(m%steps(size(m%steps))%model)
  end select
 end subroutine
 subroutine snapshot(model)
  class(*),intent(in)::model
  call emit('scores',model_score_samples(model,query_input));call emit('train',model_score_samples(model,input))
  if(isolation_leaf(model))then
   call emit('prediction',isolation_response(model,query_input,'predict'))
   call emit('decision',isolation_response(model,query_input,'decision_function'))
  else
   select type(m=>model)
   type is(pipeline)
    if(storage==0)then
     call emit('prediction',m%predict(query));call matrix('decision',m%decision_function(query))
     call emit('labels',real(m%predict_class(query),dp))
    else
     call emit('prediction',m%predict(query_input%sparse));call matrix('decision',m%decision_function(query_input%sparse))
     call emit('labels',real(m%predict_class(query_input%sparse),dp))
    end if
    call emit('capabilities',real([merge(1,0,m%bridge_supports('outlier')),merge(1,0,m%bridge_supports('score')),merge(1,0,m%bridge_supports('predict_proba')),merge(1,0,m%bridge_supports('decision_function')),merge(1,0,m%bridge_supports('score_samples')),merge(1,0,m%bridge_supports('fit_predict'))],dp))
   end select
  end if
  call metadata(model)
 end subroutine
 subroutine emit(name,values)
  character(*),intent(in)::name
  real(dp),intent(in)::values(:)
  write(v,'(a,*(1x,es25.17e3))')name,values
 end subroutine
 subroutine matrix(name,values)
  character(*),intent(in)::name
  real(dp),intent(in)::values(:,:)
  call emit(name,reshape(values,[size(values)]))
 end subroutine
 real(dp)function mean_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  type(composition_matrix)::input
  real(dp),allocatable::scores(:)
  input%dense=x;scores=model_score_samples(model,input);value=sum(scores)/size(scores)
 end function
end program
