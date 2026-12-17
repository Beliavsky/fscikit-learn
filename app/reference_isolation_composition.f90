program reference_isolation_composition
 use sklearn_common,only:dp
 use sklearn_isolation_forest,only:isolation_forest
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
 type(isolation_forest)::e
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
 allocate(params%items(7))
 params%items(1)%name='n_estimators';params%items(1)%value=param(3)
 params%items(2)%name='max_samples';params%items(2)%value=param('auto')
 params%items(3)%name='max_features';params%items(3)%value=param(1._dp)
 params%items(4)%name='contamination';params%items(4)%value=param('auto')
 params%items(5)%name='bootstrap';params%items(5)%value=param(boot==1)
 params%items(6)%name='warm_start';params%items(6)%value=param(prefit==1)
 params%items(7)%name='random_state';params%items(7)%value=param(seed)
 if(setting==1)then
  params%items(2)%value=param(.55_dp);params%items(3)%value=param(.5_dp);params%items(4)%value=param(.2_dp)
 else if(setting==2)then
  params%items(2)%value=param(7);params%items(3)%value=param(2);params%items(4)%value=param(.5_dp)
 end if
 call set_search_params(e,params)
 if(prefit==1)then
  e%n_estimators=5;call e%fit(x);e%n_estimators=3
 end if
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
 do i=1,7
  params%items(i)%name=trim(prefix)//params%items(i)%name
 end do
 call set_search_params(model,params);original=tree_count(model)
 if(job==1)then
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(3))
  search%param_grid(1)%axes(1)%name=trim(prefix)//'bootstrap';search%param_grid(1)%axes(1)%values=[param(.false.),param(.true.)]
  search%param_grid(1)%axes(2)%name=trim(prefix)//'max_features';search%param_grid(1)%axes(2)%values=[param(1),param(1._dp)]
  search%param_grid(1)%axes(3)%name=trim(prefix)//'n_estimators';search%param_grid(1)%axes(3)%values=[param(2),param(3)]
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
  call emit('prototype_trees',real([tree_count(search%estimator)],dp))
  call emit('search_prediction',search%predict(query));call emit('search_labels',real(search%predict_class(query),dp))
  call matrix('search_decision',search%decision_function(query));call emit('search_scores',search%score_samples(query))
  call snapshot(search%best_estimator_)
 else
  if(prefit==1)then
   call clone_model(model,fresh);call move_alloc(fresh,model)
  end if
  if(isolation_leaf(model))then
   call fit_isolation_storage(model,input,w,labels)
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
  call emit('prototype_trees',real([original],dp));call snapshot(model)
 end if
 close(v)
contains
 recursive integer function tree_count(model)result(count)
  class(*),intent(in)::model
  count=0
  select type(model)
  type is(isolation_forest)
   if(allocated(model%estimators_))count=size(model%estimators_)
  type is(pipeline);count=tree_count(model%steps(size(model%steps))%model)
  end select
 end function
 recursive subroutine metadata(model)
  class(*),intent(in)::model
  select type(m=>model)
  type is(isolation_forest)
   call emit('meta',[m%offset_,real(m%n_estimators_,dp),real(m%max_samples_,dp),real(m%max_features_,dp),real(m%n_features_in_,dp)])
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
