program reference_lof_composition
 use sklearn_common,only:dp
 use sklearn_outlier,only:local_outlier_factor
 use sklearn_outlier_bridge,only:fit_outlier_storage,outlier_response,outlier_response_mutable,outlier_method_supported,outlier_supported
 use sklearn_distance_metrics,only:get_metric
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:clone_model,model_score_samples
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_search_adapters,only:set_search_params
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search,only:grid_search_cv
 implicit none
 type(local_outlier_factor)::e
 type(neighbor_metric_parameters)::mp
 type(standard_scaler)::scale
 type(pipeline)::inner
 type(grid_search_cv)::search
 type(parameter_set)::params
 type(composition_matrix)::input,query_input
 class(*),allocatable::model,fresh
 real(dp),allocatable::x(:,:),q(:,:),y(:),values(:)
 integer,allocatable::labels(:)
 integer::u,v,n,p,kind,storage,method,setting,prefit,novel,job,scorer,i,original
 character(512)::file
 character(48)::prefix
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,kind,storage,method,setting,prefit,novel,job,scorer
 allocate(x(n,p),q(7,p),y(n))
 do i=1,n
  read(u,*)x(i,:),y(i)
 end do
 do i=1,7
  read(u,*)q(i,:)
 end do
 close(u)
 if(storage==0)then
  input%dense=x;query_input%dense=q
 else
  input%sparse=stored(x,setting==4);query_input%sparse=stored(q,setting==4)
 end if
 allocate(params%items(8))
 params%items(1)%name='n_neighbors';params%items(1)%value=param(5)
 params%items(2)%name='algorithm';params%items(2)%value=param('auto')
 params%items(3)%name='leaf_size';params%items(3)%value=param(3)
 params%items(4)%name='metric';params%items(4)%value=param('euclidean')
 params%items(5)%name='p';params%items(5)%value=param(2._dp)
 params%items(6)%name='metric_params';params%items(6)%value=param()
 params%items(7)%name='contamination';params%items(7)%value=param('auto')
 params%items(8)%name='novelty';params%items(8)%value=param(novel==1)
 select case(setting)
 case(1)
  params%items(1)%value=param(7);params%items(2)%value=param('kd_tree')
  params%items(4)%value=param('manhattan');params%items(7)%value=param(.2_dp)
 case(2)
  params%items(1)%value=param(3);params%items(2)%value=param('ball_tree')
  params%items(4)%value=param('minkowski');params%items(5)%value=param(3._dp)
  mp%w=[(1+.25_dp*i,i=1,p)];mp%p=3._dp;params%items(6)%value=param(mp)
  params%items(7)%value=param(.35_dp)
 case(3)
  params%items(1)%value=param(9);params%items(2)%value=param('brute')
  params%items(4)%value=param('cosine');params%items(7)%value=param(.5_dp)
 case(4)
  params%items(2)%value=param('brute');params%items(4)%value=param('precomputed')
 case(5)
  params%items(2)%value=param('ball_tree');params%items(4)%value=param(get_metric('euclidean'))
  params%items(7)%value=param(.2_dp)
 end select
 call set_search_params(e,params)
 if(prefit==1)call e%fit(x)
 prefix=''
 if(kind==0)then
  allocate(model,source=e)
 else
  allocate(inner%steps(merge(1,2,kind==1.or.setting==4)));i=1
  if(kind/=1.and.setting/=4)then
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
 do i=1,8
  params%items(i)%name=trim(prefix)//params%items(i)%name
 end do
 call set_search_params(model,params);original=fitted_count(model)
 if(job==1)then
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(3))
  search%param_grid(1)%axes(1)%name=trim(prefix)//'contamination';search%param_grid(1)%axes(1)%values=[param('auto'),param(.2_dp)]
  search%param_grid(1)%axes(2)%name=trim(prefix)//'leaf_size';search%param_grid(1)%axes(2)%values=[param(2),param(5)]
  search%param_grid(1)%axes(3)%name=trim(prefix)//'n_neighbors';search%param_grid(1)%axes(3)%values=[param(3),param(7)]
  search%cv=3;search%return_train_score=.true.
  select case(scorer)
  case(0);search%scorer_func=>mean_score;call search%fit(x)
  case(1);search%scoring='roc_auc';call search%fit(x,y)
  case(2);search%scoring='average_precision';call search%fit(x,y)
  case(3);search%scoring='accuracy';call search%fit(x,y)
  end select
  call emit('search_meta',real([search%best_index_,search%n_splits_,size(search%cv_results_%params)],dp))
  call emit('best_score',[search%best_score_]);call emit('mean_test',search%cv_results_%mean_test_score(:,1))
  call emit('std_test',search%cv_results_%std_test_score(:,1));call emit('ranks',real(search%cv_results_%rank_test_score(:,1),dp))
  call matrix('split_test',search%cv_results_%split_test_score(:,:,1));call matrix('split_train',search%cv_results_%split_train_score(:,:,1))
  call emit('prototype_fitted',real([fitted_count(search%estimator)],dp))
  if(novel==1)then
   call emit('search_prediction',search%predict(q));call emit('search_labels',real(search%predict_class(q),dp))
   call matrix('search_decision',search%decision_function(q));call emit('search_scores',search%score_samples(q))
  end if
  call snapshot(search%best_estimator_)
 else
  if(prefit==1)then
   call clone_model(model,fresh);call move_alloc(fresh,model)
  end if
  select type(m=>model)
  type is(local_outlier_factor)
   if(method==1)then
    call fit_outlier_storage(m,input,labels=labels)
   else
    call fit_outlier_storage(m,input)
   end if
  type is(pipeline)
   if(storage==0)then
    if(method==1)then
     labels=m%fit_predict(x)
    else if(method==2)then
     call m%fit(x,y)
    else
     call m%fit(x)
    end if
   else
    if(method==1)then
     labels=m%fit_predict(input%sparse)
    else if(method==2)then
     call m%fit(input%sparse,y)
    else
     call m%fit(input%sparse)
    end if
   end if
  end select
  if(method==1)call emit('fit_predict',real(labels,dp))
  call emit('prototype_fitted',real([original],dp));call snapshot(model)
  if(novel==1)call mutable_snapshot(model)
 end if
 close(v)
contains
 recursive integer function fitted_count(model)result(count)
  class(*),intent(in)::model
  count=0
  select type(model)
  type is(local_outlier_factor)
   if(allocated(model%negative_outlier_factor_))count=1
  type is(pipeline);count=fitted_count(model%steps(size(model%steps))%model)
  end select
 end function
 recursive subroutine metadata(model)
  class(*),intent(in)::model
  select type(m=>model)
  type is(local_outlier_factor)
   call emit('meta',[m%offset_,real(m%n_neighbors_,dp),real(m%n_features_in_,dp),real(m%n_samples_fit_,dp)])
   call emit('negative',m%negative_outlier_factor_);call matrix('distances',m%distances_fit_X_)
  type is(pipeline);call metadata(m%steps(size(m%steps))%model)
  end select
 end subroutine
 subroutine snapshot(model)
  class(*),intent(in)::model
  call metadata(model)
  call emit('capabilities',real([merge(1,0,outlier_supported(model)),merge(1,0,outlier_method_supported(model,'predict')), &
   merge(1,0,outlier_method_supported(model,'decision_function')),merge(1,0,outlier_method_supported(model,'score_samples')), &
   merge(1,0,outlier_method_supported(model,'fit_predict'))],dp))
  if(novel==0)return
  call emit('scores',model_score_samples(model,query_input));call emit('train',model_score_samples(model,input))
  select type(m=>model)
  type is(local_outlier_factor)
   call emit('prediction',outlier_response(m,query_input,'predict'));call emit('decision',outlier_response(m,query_input,'decision_function'))
  type is(pipeline)
   if(storage==0)then
    call emit('prediction',m%predict(q));call emit('labels',real(m%predict_class(q),dp));call matrix('decision',m%decision_function(q))
   else
    call emit('prediction',m%predict(query_input%sparse));call emit('labels',real(m%predict_class(query_input%sparse),dp))
    call matrix('decision',m%decision_function(query_input%sparse))
   end if
  end select
 end subroutine
 subroutine mutable_snapshot(model)
  class(*),intent(inout)::model
  select type(m=>model)
  type is(local_outlier_factor)
   call emit('mutable_prediction',outlier_response_mutable(m,query_input,'predict'))
   call emit('mutable_decision',outlier_response_mutable(m,query_input,'decision_function'))
  type is(pipeline)
   if(storage==0)then
    call emit('mutable_prediction',real(m%predict_class_mutable(q),dp));call matrix('mutable_decision',m%decision_function_mutable(q))
   else
    call emit('mutable_prediction',real(m%predict_class_mutable(query_input%sparse),dp))
    call matrix('mutable_decision',m%decision_function_mutable(query_input%sparse))
   end if
  end select
 end subroutine
 real(dp)function mean_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  type(composition_matrix)::input
  real(dp),allocatable::scores(:)
  if(novel==0)then
   value=training_mean(model)
  else
   input%dense=x;scores=model_score_samples(model,input);value=sum(scores)/size(scores)
  end if
 end function
 recursive real(dp)function training_mean(model)result(value)
  class(*),intent(in)::model
  value=0
  select type(m=>model)
  type is(local_outlier_factor);value=sum(m%negative_outlier_factor_)/size(m%negative_outlier_factor_)
  type is(pipeline);value=training_mean(m%steps(size(m%steps))%model)
  end select
 end function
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
 function stored(x,full)result(a)
  real(dp),intent(in)::x(:,:)
  logical,intent(in)::full
  type(csr_matrix)::a
  integer::i,j,k
  if(.not.full)then
   a=csr_from_dense(x);return
  end if
  a%n_rows=size(x,1);a%n_cols=size(x,2)
  allocate(a%indptr(a%n_rows+1),a%indices(a%n_rows*a%n_cols),a%data(a%n_rows*a%n_cols))
  k=1
  do i=1,a%n_rows
   a%indptr(i)=k
   do j=1,a%n_cols
    a%indices(k)=j;a%data(k)=x(i,j);k=k+1
   end do
  end do
  a%indptr(a%n_rows+1)=k
 end function
end program
