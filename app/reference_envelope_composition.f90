program reference_envelope_composition
 use sklearn_common,only:dp
 use sklearn_robust_covariance,only:elliptic_envelope
 use sklearn_isolation_bridge,only:fit_isolation_storage,isolation_response,isolation_leaf,outlier_supported
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:clone_model,model_score_samples
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,search_regression,search_decisions,native_scorer_score
 use sklearn_search,only:grid_search_cv
 implicit none
 type(elliptic_envelope)::e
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
 if(weighted>0)then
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
 allocate(params%items(5))
 params%items(1)%name='store_precision';params%items(1)%value=param(mod(setting,2)==0)
 params%items(2)%name='assume_centered';params%items(2)%value=param(setting>=2)
 params%items(3)%name='support_fraction';params%items(3)%value=param()
 select case(setting)
 case(1);params%items(3)%value=param(.7_dp)
 case(2);params%items(3)%value=param(.8_dp)
 case(3);params%items(3)%value=param(1._dp)
 end select
 params%items(4)%name='contamination';params%items(4)%value=param(.1_dp)
 if(setting==1)params%items(4)%value=param(.2_dp)
 if(setting==2)params%items(4)%value=param(.35_dp)
 if(setting==3)params%items(4)%value=param(.5_dp)
 params%items(5)%name='random_state';params%items(5)%value=param(seed)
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
 do i=1,5
  params%items(i)%name=trim(prefix)//params%items(i)%name
 end do
 call set_search_params(model,params);original=fitted_count(model)
 if(job==1)then
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(3))
  search%param_grid(1)%axes(1)%name=trim(prefix)//'contamination';search%param_grid(1)%axes(1)%values=[param(.1_dp),param(.3_dp)]
  search%param_grid(1)%axes(2)%name=trim(prefix)//'store_precision';search%param_grid(1)%axes(2)%values=[param(.false.),param(.true.)]
  search%param_grid(1)%axes(3)%name=trim(prefix)//'support_fraction';search%param_grid(1)%axes(3)%values=[param(),param(.75_dp)]
  search%cv=3;search%return_train_score=.true.
  select case(scorer)
  case(0);search%scorer_func=>mean_score;call search%fit(x)
  case(1);search%scoring='roc_auc';call search%fit(x,y)
  case(2);search%scoring='average_precision';call search%fit(x,y)
  case(3);search%scoring='accuracy';call search%fit(x,y)
  case(4);search%scoring='auto';call search%fit(x,y)
  end select
  call emit('search_meta',real([search%best_index_,search%n_splits_,size(search%cv_results_%params)],dp))
  call emit('best_score',[search%best_score_]);call emit('mean_test',search%cv_results_%mean_test_score(:,1))
  call emit('std_test',search%cv_results_%std_test_score(:,1));call emit('ranks',real(search%cv_results_%rank_test_score(:,1),dp))
  call matrix('split_test',search%cv_results_%split_test_score(:,:,1));call matrix('split_train',search%cv_results_%split_train_score(:,:,1))
  call emit('prototype_fitted',real([fitted_count(search%estimator)],dp))
  call emit('search_prediction',search%predict(query));call emit('search_labels',real(search%predict_class(query),dp))
  call matrix('search_decision',search%decision_function(query));call emit('search_scores',search%score_samples(query))
  if(scorer==4)call emit('search_default_score',[search%score(x,y)])
  call snapshot(search%best_estimator_)
 else
  if(prefit==1)then
   call clone_model(model,fresh);call move_alloc(fresh,model)
  end if
  if(isolation_leaf(model))then
   if(method==1)then
    call fit_isolation_storage(model,input,labels=labels)
   else
    call fit_isolation_storage(model,input)
   end if
  else
   select type(m=>model)
   type is(pipeline)
    if(method==1)then
     if(storage==0)then
      labels=m%fit_predict(x)
     else
      labels=m%fit_predict(input%sparse)
     end if
    else if(method==2)then
     if(storage==0)then
      call m%fit(x,y)
     else
      call m%fit(input%sparse,y)
     end if
    else
     if(storage==0)then
      call m%fit(x)
     else
      call m%fit(input%sparse)
     end if
    end if
   end select
  end if
  if(method==1)call emit('fit_predict',real(labels,dp))
  call emit('prototype_fitted',real([original],dp));call snapshot(model)
 end if
 if(job==0)call mutable_snapshot(model)
 close(v)
contains
 recursive integer function fitted_count(model)result(count)
  class(*),intent(in)::model
  count=0
  select type(model)
  type is(elliptic_envelope)
   if(allocated(model%location_))count=1
  type is(pipeline);count=fitted_count(model%steps(size(model%steps))%model)
  end select
 end function
 recursive subroutine metadata(model)
  class(*),intent(in)::model
  select type(m=>model)
  type is(elliptic_envelope)
   call emit('meta',[m%offset_,real(m%n_features_in_,dp)])
   call emit('location',m%location_);call matrix('covariance',m%covariance_)
   call matrix('precision',m%get_precision())
   call emit('support',real(merge(1,0,m%support_),dp))
   call emit('raw_support',real(merge(1,0,m%raw_support_),dp))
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
  select type(m=>model)
  type is(elliptic_envelope)
   call emit('default_score',[m%score(x,int(y))])
   call emit('weighted_score',[m%score(x,int(y),w)])
  type is(pipeline)
   call emit('default_score',[m%score(x,y)])
   call emit('weighted_score',[m%score(x,y,w)])
   call emit('matrix_score',[m%score(x,reshape(y,[n,1]),w)])
  end select
  call emit('adapter_score',[native_scorer_score(model,x,'auto',sample_weight=w,yr=y)])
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
 subroutine mutable_snapshot(model)
  class(*),intent(inout)::model
  select type(m=>model)
  type is(pipeline)
   call emit('mutable_score',[m%score_mutable(x,y,w)])
   call emit('mutable_matrix_score',[m%score_mutable(x,reshape(y,[n,1]),w)])
  end select
 end subroutine
end program
