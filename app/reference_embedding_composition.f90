program reference_embedding_composition
 use sklearn_common,only:dp
 use sklearn_tree_embedding,only:random_trees_embedding
 use sklearn_embedding_composition,only:embedding_map
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer,input_names
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_tree,only:decision_tree_classifier
 use sklearn_search,only:grid_search_cv,param
 use sklearn_parameter_space,only:parameter_set
 use sklearn_search_adapters,only:set_search_params
 implicit none
 class(*),allocatable::model
 type(random_trees_embedding)::e
 type(decision_tree_classifier)::clf
 type(grid_search_cv)::search
 type(parameter_set)::params
 type(csr_matrix)::a,q
 type(composition_matrix)::z,qz,input,query_input
 type(feature_string),allocatable::names(:)
 real(dp),allocatable::x(:,:),query(:,:),w(:)
 integer,allocatable::y(:)
 integer::u,v,n,p,kind,storage,output,method,weighted,setting,prefit,seed,i,j
 real(dp)::threshold
 character(512)::file
 character(16)::prefix
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,kind,storage,output,method,weighted,setting,prefit,seed,threshold
 allocate(x(n,p),y(n),query(7,p))
 do i=1,n
  read(u,*)x(i,:),y(i)
 end do
 if(weighted==1)then
  allocate(w(n));read(u,*)w
 end if
 do i=1,7
  read(u,*)query(i,:)
 end do
 close(u);a=csr_from_dense(x);q=csr_from_dense(query)
 if(storage==0)then
  input%dense=x;query_input%dense=query
 else
  input%sparse=a;query_input%sparse=q
 end if
 e%n_estimators=3;e%max_depth=3;e%random_state=seed;e%sparse_output=output==1;e%warm_start=prefit==1
 if(setting==1)then
  e%max_depth=-1;e%max_leaf_nodes=5
  call e%set_min_samples_leaf(.1_dp);call e%set_min_samples_split(.2_dp)
 end if
 if(prefit==1)then
  e%n_estimators=5
  if(kind==2)then
   call e%fit(x(:,:3))
  else
   call e%fit(x)
  end if
  e%n_estimators=3
 end if
 clf%max_depth=3;clf%random_state=7
 if(kind==0.or.kind==3.or.kind==4)then
  allocate(pipeline::model)
  select type(m=>model)
  type is(pipeline)
   allocate(m%steps(merge(1,2,kind==0)));m%steps(1)%name='embed';allocate(m%steps(1)%model,source=e)
   if(kind/=0)then
    m%steps(2)%name='clf';allocate(m%steps(2)%model,source=clf)
   end if
  end select
 else if(kind==1)then
  allocate(feature_union::model)
  select type(m=>model)
  type is(feature_union)
   allocate(m%transformer_list(2));m%transformer_list(1)%name='embed'
   allocate(m%transformer_list(1)%model,source=e);m%transformer_list(1)%weight=.7_dp
   m%transformer_list(2)%name='raw';m%transformer_list(2)%action='passthrough';m%transformer_list(2)%weight=1.25_dp
  end select
 else if(kind==2)then
  allocate(column_transformer::model)
  select type(m=>model)
  type is(column_transformer)
   allocate(m%transformers(1));m%transformers(1)%name='embed';m%transformers(1)%columns=[1,2,3]
   allocate(m%transformers(1)%model,source=e);m%remainder%action='passthrough';m%sparse_threshold=threshold
  end select
 else
  allocate(model,source=e)
 end if
 prefix='embed__';if(kind==5)prefix=''
 allocate(params%items(10))
 params%items(1)%name=trim(prefix)//'n_estimators';params%items(1)%value=param(3)
 params%items(2)%name=trim(prefix)//'max_depth';params%items(2)%value=param(3)
 params%items(3)%name=trim(prefix)//'max_leaf_nodes';params%items(3)%value=param()
 params%items(4)%name=trim(prefix)//'min_samples_leaf';params%items(4)%value=param(1)
 params%items(5)%name=trim(prefix)//'min_samples_split';params%items(5)%value=param(2)
 params%items(6)%name=trim(prefix)//'min_weight_fraction_leaf';params%items(6)%value=param(0._dp)
 params%items(7)%name=trim(prefix)//'min_impurity_decrease';params%items(7)%value=param(0._dp)
 params%items(8)%name=trim(prefix)//'random_state';params%items(8)%value=param(seed)
 params%items(9)%name=trim(prefix)//'sparse_output';params%items(9)%value=param(output==1)
 params%items(10)%name=trim(prefix)//'warm_start';params%items(10)%value=param(prefit==1)
 if(setting==1)then
  params%items(2)%value=param();params%items(3)%value=param(5)
  params%items(4)%value=param(.1_dp);params%items(5)%value=param(.2_dp)
  params%items(6)%value=param(.05_dp);params%items(7)%value=param(.001_dp)
 end if
 call set_search_params(model,params)
 if(kind>=4)then
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(3))
  prefix='';if(kind==4)prefix='embed__'
  search%param_grid(1)%axes(1)%name=trim(prefix)//'max_depth';search%param_grid(1)%axes(1)%values=[param(),param(2)]
  search%param_grid(1)%axes(2)%name=trim(prefix)//'n_estimators';search%param_grid(1)%axes(2)%values=[param(2),param(3)]
  search%param_grid(1)%axes(3)%name=trim(prefix)//'sparse_output';search%param_grid(1)%axes(3)%values=[param(.false.),param(.true.)]
  search%cv=3;search%return_train_score=.true.
  if(kind==4)then
   search%scoring='accuracy';call search%fit(x,y,w)
  else
   search%scorer_func=>width_score;call search%fit(x,sample_weight=w)
  end if
  call emit('search_meta',real([search%best_index_,search%n_splits_,size(search%cv_results_%params)],dp))
  call emit('best_score',[search%best_score_]);call emit('mean_test',search%cv_results_%mean_test_score(:,1))
  call emit('std_test',search%cv_results_%std_test_score(:,1));call emit('ranks',real(search%cv_results_%rank_test_score(:,1),dp))
  call emit('split_test',reshape(search%cv_results_%split_test_score(:,:,1),[24]))
  call emit('split_train',reshape(search%cv_results_%split_train_score(:,:,1),[24]))
  call emit('prototype_trees',real([tree_count(search%estimator)],dp));call snapshot(search%best_estimator_)
 else
  select type(m=>model)
  type is(pipeline)
   if(kind==3)then
    if(storage==0)then
     call m%fit(x,y,sample_weight=w)
    else
     call m%fit(a,y,sample_weight=w)
    end if
   else
    if(method==0)then
     if(storage==0)then
      z=m%fit_transform_mixed(x,sample_weight=w)
     else
      z=m%fit_transform_mixed(a,sample_weight=w)
     end if
    else
     if(storage==0)then
      call m%fit(x,sample_weight=w)
     else
      call m%fit(a,sample_weight=w)
     end if
    end if
   end if
  type is(feature_union)
   if(method==0)then
    if(storage==0)then
     z=m%fit_transform_mixed(x)
    else
     z=m%fit_transform_mixed(a)
    end if
   else
    if(storage==0)then
     call m%fit(x)
    else
     call m%fit(a)
    end if
   end if
  type is(column_transformer)
   if(method==0)then
    if(storage==0)then
     z=m%fit_transform_mixed(x)
    else
     z=m%fit_transform_mixed(a)
    end if
   else
    if(storage==0)then
     call m%fit(x)
    else
     call m%fit(a)
    end if
   end if
  end select
  call snapshot(model)
 end if
 close(v)
contains
 recursive integer function tree_count(model)result(count)
  class(*),intent(in)::model
  count=0
  select type(model)
  type is(random_trees_embedding)
   if(allocated(model%estimators_))count=size(model%estimators_)
  type is(pipeline);count=tree_count(model%steps(1)%model)
  end select
 end function
 subroutine snapshot(model)
  class(*),intent(in)::model
  select type(m=>model)
  type is(pipeline)
   if(kind==3.or.kind==4)then
    z=embedding_map(m%steps(1)%model,input);qz=embedding_map(m%steps(1)%model,query_input)
    select type(embedding=>m%steps(1)%model)
    type is(random_trees_embedding)
     block
      character(64),allocatable::text(:)
      text=embedding%get_feature_names_out();names=input_names(size(text))
      do i=1,size(text)
       names(i)%text=trim(text(i))
      end do
     end block
    end select
    if(storage==0)then
     call emit('prediction',real(m%predict_class(query),dp));call matrix('proba',m%predict_proba(query))
    else
     call emit('prediction',real(m%predict_class(q),dp));call matrix('proba',m%predict_proba(q))
    end if
   else
    if(storage==0)then
     z=m%transform_mixed(x);qz=m%transform_mixed(query)
    else
     z=m%transform_mixed(a);qz=m%transform_mixed(q)
    end if
    names=m%get_feature_names_out()
   end if
  type is(feature_union)
   if(storage==0)then
    z=m%transform_mixed(x);qz=m%transform_mixed(query)
   else
    z=m%transform_mixed(a);qz=m%transform_mixed(q)
   end if
   names=m%get_feature_names_out()
  type is(column_transformer)
   if(storage==0)then
    z=m%transform_mixed(x);qz=m%transform_mixed(query)
   else
    z=m%transform_mixed(a);qz=m%transform_mixed(q)
   end if
   names=m%get_feature_names_out()
  type is(random_trees_embedding)
   z=embedding_map(m,input);qz=embedding_map(m,query_input)
   block
    character(64),allocatable::text(:)
    text=m%get_feature_names_out();names=input_names(size(text))
    do i=1,size(text)
     names(i)%text=trim(text(i))
    end do
   end block
  end select
  call emit('storage',real([merge(1,0,z%is_sparse()),merge(1,0,qz%is_sparse())],dp))
  call emit('shape',real([z%n_rows(),z%n_cols(),qz%n_rows(),qz%n_cols()],dp))
  call matrix('train',z%to_dense());call matrix('query',qz%to_dense())
  write(v,'(a,*(1x,a))')'names',(names(i)%text,i=1,size(names))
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
 real(dp)function width_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  select type(model)
  type is(random_trees_embedding);value=-real(model%n_features_out_,dp)
  class default;error stop 'unexpected scorer type'
  end select
 end function
end program
