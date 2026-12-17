program test_embedding_composition
 use sklearn_common,only:dp,require
 use sklearn_tree_embedding,only:random_trees_embedding
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer,clone_model
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,fit_search_native,reset_search_clone
 use sklearn_search,only:grid_search_cv
 implicit none
 type(random_trees_embedding)::embedding
 type(pipeline)::chain
 type(feature_union)::joined
 type(column_transformer)::columns
 type(composition_matrix)::z
 type(csr_matrix)::a
 type(parameter_set)::params
 type(grid_search_cv)::search
 class(*),allocatable::fresh
 real(dp)::x(24,3),w(24)
 integer::i,form
 do i=1,24
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),sin(.7_dp*i)]
 end do
 w=1;w(1)=0;a=csr_from_dense(x)
 embedding%n_estimators=5;embedding%warm_start=.true.;embedding%random_state=42
 call embedding%set_min_samples_leaf(.1_dp);call embedding%fit(x)
 call clone_model(embedding,fresh)
 select type(e=>fresh)
 type is(random_trees_embedding)
  call require(.not.allocated(e%estimators_).and.e%n_features_out_==0,'embedding clone resets all fit state')
  call require(e%warm_start.and.e%min_samples_leaf==0,'embedding clone retains warm and fractional controls')
 end select
 allocate(params%items(2));params%items(1)%name='max_depth';params%items(1)%value=param()
 params%items(2)%name='max_leaf_nodes';params%items(2)%value=param()
 call set_search_params(fresh,params);call fit_search_native(fresh,x,sample_weight=w)
 allocate(chain%steps(1));chain%steps(1)%name='embed';allocate(chain%steps(1)%model,source=fresh)
 do form=0,1
  call reset_search_clone(chain)
  if(form==0)then
   z=chain%fit_transform_mixed(x,sample_weight=w)
  else
   z=chain%fit_transform_mixed(a,sample_weight=w)
  end if
  call require(z%is_sparse().and.z%n_rows()==24,'embedding Pipeline retains sparse output and accepts tail weights')
 end do
 allocate(joined%transformer_list(1));joined%transformer_list(1)%name='embed'
 allocate(joined%transformer_list(1)%model,source=fresh)
 call reset_search_clone(joined);z=joined%fit_transform_mixed(a)
 call require(z%is_sparse(),'embedding FeatureUnion sparse storage')
 allocate(columns%transformers(1));columns%transformers(1)%name='embed';columns%transformers(1)%columns=[1,2]
 allocate(columns%transformers(1)%model,source=fresh);columns%sparse_threshold=1
 z=columns%fit_transform_mixed(x);call require(z%is_sparse(),'embedding ColumnTransformer clone and sparse output')
 allocate(search%estimator,source=embedding);search%cv=3;search%scorer_func=>width_score
 allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='n_estimators';search%param_grid(1)%axes(1)%values=[param(2),param(3)]
 call search%fit(x,sample_weight=w);z=search%transform_mixed(x)
 call require(z%is_sparse().and.search%best_index_==1,'bare embedding callable-scored search and fitted clone reset')
 print *,'Embedding composition, weighted tails, names, cloning and search: PASS'
contains
 real(dp)function width_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  select type(model)
  type is(random_trees_embedding);value=-real(model%n_features_out_,dp)
  class default;error stop 'unexpected embedding scorer type'
  end select
 end function
end program
