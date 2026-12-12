program test_mds_composition
 use sklearn_common,only:dp,require
 use sklearn_mds,only:mds
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_search_adapters,only:reset_search_clone,set_search_params,search_pairwise
 use sklearn_pairwise_protocol,only:component_pairwise
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search,only:grid_search_cv
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_model_distances,only:pairwise_distances
 implicit none
 type(mds)::base,reference
 type(pipeline)::graph,prefix,outer
 type(standard_scaler)::scaler
 type(feature_union)::combined
 type(column_transformer)::columns
 type(parameter_set)::settings
 type(grid_search_cv)::search
 type(csr_matrix)::sparse
 type(feature_string),allocatable::names(:)
 real(dp)::x(18,3),y(18),weights(18)
 real(dp),allocatable::z(:,:),expected(:,:),scaled(:,:),d(:,:)
 integer::i
 character(20)::arg
 call get_command_argument(1,arg)
 do i=1,18
  x(i,:)=[sin(.31_dp*i)+.1_dp*i,cos(.17_dp*i),sin(.53_dp*i)];y(i)=i
 end do
 base%n_init=1;base%max_iter=5;base%random_state=42
 allocate(graph%steps(2));graph%steps(1)%name='scale';graph%steps(2)%name='map'
 allocate(graph%steps(1)%model,source=scaler);allocate(graph%steps(2)%model,source=base)
 select case(arg)
 case('intermediate')
  outer=pipeline();allocate(outer%steps(2));outer%steps(1)%name='map';outer%steps(2)%name='pass'
  allocate(outer%steps(1)%model,source=base);outer%steps(2)%action='passthrough';call outer%fit(x);error stop 'intermediate guard missed'
 case('weights');weights=1;z=graph%fit_transform(x,sample_weight=weights);error stop 'weight guard missed'
 case('csr')
  select type(m=>graph%steps(1)%model)
  type is(standard_scaler);m%with_mean=.false.
  end select
  sparse=csr_from_dense(x);call graph%fit(sparse);error stop 'CSR guard missed'
 case('union')
  allocate(combined%transformer_list(1));combined%transformer_list(1)%name='map';allocate(combined%transformer_list(1)%model,source=base)
  z=combined%fit_transform(x);error stop 'union guard missed'
 case('column')
  allocate(columns%transformers(1));columns%transformers(1)%name='map';columns%transformers(1)%columns=[1,2,3]
  allocate(columns%transformers(1)%model,source=base);z=columns%fit_transform(x);error stop 'column guard missed'
 case('normalized_text')
  allocate(settings%items(1));settings%items(1)%name='normalized_stress';settings%items(1)%value=param('false')
  call set_search_params(base,settings);error stop 'normalized-stress text guard missed'
 end select
 call require(graph%bridge_supports('fit_transform').and..not.graph%can_transform(),'MDS fit_transform availability differs from transform')
 call require(.not.graph%bridge_supports('predict').and..not.graph%bridge_supports('score'),'MDS Pipeline has no prediction or score')
 z=graph%fit_transform(x,y);scaled=scaler%fit_transform(x);reference=base;expected=reference%fit_transform(scaled)
 call require(maxval(abs(z-expected))<1.e-12_dp,'MDS Pipeline fit_transform delegates')
 call require(graph%is_fitted().and..not.graph%can_inverse(),'MDS Pipeline fit state and no inverse')
 if(arg=='transform')then
  z=graph%transform(x);error stop 'transform guard missed'
 else if(arg=='names')then
  names=graph%get_feature_names_out();error stop 'names guard missed'
 end if
 prefix=graph%slice(1,1);scaled=prefix%transform(x)
 call require(prefix%can_transform().and.maxval(abs(scaled-scaler%transform(x)))<1.e-12_dp,'MDS prefix remains transformable')
 call graph%fit(x)
 select type(m=>graph%steps(2)%model)
 type is(mds)
  call require(all(m%embedding_==expected).and.m%n_features_in_==3,'MDS Pipeline fit terminal state')
 end select
 allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=graph)
 z=outer%fit_transform(x);call require(maxval(abs(z-expected))<1.e-12_dp,'nested MDS Pipeline fit_transform')
 call reset_search_clone(graph);call require(.not.graph%is_fitted(),'MDS Pipeline clone clears fit state')
 select type(m=>graph%steps(2)%model)
 type is(mds)
  call require(.not.allocated(m%embedding_).and..not.allocated(m%dissimilarity_matrix_).and.m%n_features_in_==0,'MDS clone clears learned data')
  call require(m%max_iter==5.and.m%random_state==42.and.m%n_init==1,'MDS clone retains constructor')
 end select
 allocate(settings%items(1));settings%items(1)%name='map__n_components';settings%items(1)%value=param(1)
 call set_search_params(graph,settings);z=graph%fit_transform(x);call require(size(z,2)==1,'MDS nested parameters')
 search%cv=3;search%scorer_func=>stress_score
 allocate(search%estimator,source=graph);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
 call search%fit(x);call require(size(search%cv_results_%params)==2.and.search%best_index_>0,'MDS Pipeline custom-score search/refit')
 base%dissimilarity='precomputed';d=pairwise_distances(x,x)
 call require(search_pairwise(base).and.component_pairwise(base),'MDS Source precomputed pairwise tags')
 search=grid_search_cv();search%cv=3;search%scorer_func=>stress_score;allocate(search%estimator,source=base)
 allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='n_components'
 search%param_grid(1)%axes(1)%values=[param(1),param(2)];call search%fit(d)
 select type(m=>search%best_estimator_)
 type is(mds)
  call require(all(shape(m%dissimilarity_matrix_)==[18,18]),'MDS precomputed grid refit uses full distances')
 end select
 settings%items(1)%name='normalized_stress';settings%items(1)%value=param(.true.);call set_search_params(base,settings)
 call require(base%normalized_stress=='true','MDS logical normalized stress parameter')
 print *,'MDS terminal Pipeline and custom-score search passed'
contains
 recursive real(dp)function stress_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  value=0
  select type(model)
  type is(mds);value=-model%stress_
  type is(pipeline);value=stress_score(model%steps(size(model%steps))%model,x)
  class default;call require(.false.,'unexpected stress scorer model')
  end select
 end function
end program
