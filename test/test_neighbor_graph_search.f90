program test_neighbor_graph_search
 use sklearn_common,only:dp,require
 use sklearn_parameter_space,only:parameter_value,parameter_set,param
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
 use sklearn_neighbors,only:kneighbors_classifier
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_distance_metrics,only:distance_metric,get_metric
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:column_transformer,feature_union
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv
 implicit none
 type(kneighbors_transformer)::graph
 type(radius_neighbors_transformer)::radius
 type(neighbor_metric_parameters)::parameters,owned
 type(parameter_value)::value
 type(parameter_set)::settings
 type(distance_metric)::metric,uninitialized
 type(kneighbors_classifier)::classifier
 type(pipeline)::chain,inner
 type(column_transformer)::columns
 type(feature_union)::joined
 type(grid_search_cv)::search
 real(dp)::x(24,3)
 integer::y(24),i
 character(32)::guard
 call get_command_argument(1,guard)
 allocate(settings%items(1));settings%items(1)%name='n_neighbors';settings%items(1)%value=param(2)
 select case(trim(guard))
 case('unknown');settings%items(1)%name='unknown';call set_search_params(graph,settings);error stop 'unknown accepted'
 case('dict_child');settings%items(1)%name='metric_params__p';call set_search_params(graph,settings);error stop 'dictionary child accepted'
 case('uninitialized');value=param(uninitialized);error stop 'uninitialized metric accepted'
 case('bad_type');settings%items(1)%value=param('two');call set_search_params(graph,settings);error stop 'bad count type accepted'
 case('negative_fit')
  settings%items(1)%value=param(-1);call set_search_params(graph,settings)
  print *,'Setter accepted negative count; validating fit'
  x=0;call graph%fit(x);error stop 'negative count fit accepted'
 end select
 parameters%w=[1._dp,2._dp,3._dp];parameters%p=3
 value=param(parameters);parameters%w=99;owned=value%as_neighbor_metric_parameters()
 call require(all(owned%w==[1._dp,2._dp,3._dp]),'typed metric parameters own array storage')
 settings%items(1)%name='metric_params';settings%items(1)%value=value
 call set_search_params(graph,settings)
 call require(graph%metric_params%p==3,'graph parameter set installs metric dictionary')
 settings%items(1)%name='metric';settings%items(1)%value=param(get_metric('euclidean'))
 call set_search_params(graph,settings)
 call require(allocated(graph%metric_object),'graph parameter set installs metric object')
 settings%items(1)%value=param('manhattan');call set_search_params(graph,settings)
 call require(.not.allocated(graph%metric_object).and.graph%metric=='manhattan','named metric clears object precedence')
 settings%items(1)%name='metric_params';settings%items(1)%value=param();call set_search_params(graph,settings)
 call require(.not.graph%metric_params%configured(),'None clears metric parameters')
 settings%items(1)%name='radius';settings%items(1)%value=param(7._dp);call set_search_params(radius,settings)
 call require(radius%radius==7,'radius graph constructor update')
 allocate(inner%steps(1));inner%steps(1)%name='graph';graph%algorithm='brute'
 allocate(inner%steps(1)%model,source=graph)
 allocate(chain%steps(2));chain%steps(1)%name='features';allocate(chain%steps(1)%model,source=inner)
 classifier%n_neighbors=2;classifier%metric='precomputed'
 chain%steps(2)%name='classifier';allocate(chain%steps(2)%model,source=classifier)
 settings%items(1)%name='features__graph__n_neighbors';settings%items(1)%value=param(4)
 call set_search_params(chain,settings)
 select type(child=>chain%steps(1)%model)
 type is(pipeline)
  select type(leaf=>child%steps(1)%model)
  type is(kneighbors_transformer)
   call require(leaf%n_neighbors==4.and..not.leaf%is_fitted(),'nested graph setter preserves unfitted state')
  end select
 end select
 allocate(columns%transformers(1));columns%transformers(1)%name='graph';columns%transformers(1)%columns=[1,2,3]
 allocate(columns%transformers(1)%model,source=graph)
 settings%items(1)%name='graph__leaf_size';settings%items(1)%value=param(5);call set_search_params(columns,settings)
 allocate(joined%transformer_list(1));joined%transformer_list(1)%name='graph'
 allocate(joined%transformer_list(1)%model,source=graph);call set_search_params(joined,settings)
 do i=1,24
  x(i,:)=[sin(.37_dp*i),cos(.23_dp*i),sin(.19_dp*i)];y(i)=mod(i,3)*3-4
 end do
 call graph%fit(x)
 settings%items(1)%name='n_neighbors';settings%items(1)%value=param(3);call set_search_params(graph,settings)
 call require(graph%is_fitted().and.graph%n_samples_fit_==24,'set_params retains learned state until explicit refit')
 allocate(search%estimator,source=chain);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(4))
 search%param_grid(1)%axes(1)%name='features__graph__n_neighbors'
 search%param_grid(1)%axes(1)%values=[param(2),param(4)]
 search%param_grid(1)%axes(2)%name='features__graph__leaf_size'
 search%param_grid(1)%axes(2)%values=[param(2),param(5)]
 search%param_grid(1)%axes(3)%name='features__graph__metric'
 search%param_grid(1)%axes(3)%values=[param(get_metric('euclidean')),param(get_metric('manhattan'))]
 search%param_grid(1)%axes(4)%name='classifier__weights'
 search%param_grid(1)%axes(4)%values=[param('uniform'),param('distance')]
 search%cv=3;search%scoring='accuracy';search%return_train_score=.true.
 call search%fit(x,y)
 call require(size(search%cv_results_%params)==16.and.search%n_splits_==3,'typed graph grid candidate/fold counts')
 call require(allocated(search%best_estimator_).and.search%best_score_>=0.and.search%best_score_<=1, &
  'typed graph grid refits a scored pipeline')
 print *,'Nested graph constructor updates and typed metric grid search: PASS'
end program
