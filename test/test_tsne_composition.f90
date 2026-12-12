program test_tsne_composition
 use sklearn_common,only:dp,require
 use sklearn_tsne,only:tsne
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:feature_union
 use sklearn_feature_extraction,only:feature_string
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_search_adapters,only:reset_search_clone,set_search_params,search_pairwise
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search,only:grid_search_cv
 implicit none
 type(tsne)::base,reference
 type(pipeline)::graph,outer
 type(standard_scaler)::scaler
 type(feature_union)::combined
 type(composition_matrix)::mapped
 type(csr_matrix)::sparse
 type(parameter_set)::settings
 type(grid_search_cv)::search
 type(feature_string),allocatable::names(:)
 real(dp)::x(18,3),weights(18)
 real(dp),allocatable::z(:,:),expected(:,:),scaled(:,:)
 integer::i
 character(20)::arg
 call get_command_argument(1,arg)
 do i=1,18
  x(i,:)=[sin(.31_dp*i)+.1_dp*i,cos(.17_dp*i),sin(.53_dp*i)]
 end do
 base%perplexity=3;base%early_exaggeration=1;base%learning_rate=.1_dp;base%max_iter=300
 base%min_grad_norm=1.e10_dp;base%init='random';base%random_state=42
 allocate(graph%steps(2));graph%steps(1)%name='scale';graph%steps(2)%name='map'
 allocate(graph%steps(1)%model,source=scaler);allocate(graph%steps(2)%model,source=base)
 select case(arg)
 case('intermediate')
  outer=pipeline();allocate(outer%steps(2));outer%steps(1)%name='map';outer%steps(2)%name='pass'
  allocate(outer%steps(1)%model,source=base);outer%steps(2)%action='passthrough';call outer%fit(x);error stop 'intermediate guard missed'
 case('weights');weights=1;z=graph%fit_transform(x,sample_weight=weights);error stop 'weight guard missed'
 case('union')
  allocate(combined%transformer_list(1));combined%transformer_list(1)%name='map';allocate(combined%transformer_list(1)%model,source=base)
  z=combined%fit_transform(x);error stop 'union guard missed'
 case('rate_negative')
  allocate(settings%items(1));settings%items(1)%name='learning_rate';settings%items(1)%value=param(-1._dp)
  call set_search_params(base,settings);error stop 'rate parameter guard missed'
 case('csr_pca')
  base%init='pca';sparse=csr_from_dense(x);z=base%fit_transform(sparse);error stop 'CSR PCA guard missed'
 case('names_unfitted')
  names=base%get_feature_names_out();error stop 'unfitted names guard missed'
 case('array_shape')
  allocate(base%init_embedding(17,2));base%init_embedding=0;z=base%fit_transform(x);error stop 'array shape guard missed'
 end select
 call require(graph%bridge_supports('fit_transform').and..not.graph%can_transform(),'t-SNE fit-only capabilities')
 z=graph%fit_transform(x);scaled=scaler%fit_transform(x);reference=base;expected=reference%fit_transform(scaled)
 call require(all(z==expected),'t-SNE Pipeline fit_transform')
 if(arg=='transform')then
  z=graph%transform(x);error stop 'transform guard missed'

 end if
 names=graph%get_feature_names_out()
 call require(size(names)==2.and.names(1)%text=='tsne0'.and.names(2)%text=='tsne1','t-SNE pipeline feature names')
 call graph%fit(x);call reset_search_clone(graph)
 select type(m=>graph%steps(2)%model)
 type is(tsne)
  call require(.not.allocated(m%embedding_).and.m%n_features_in_==0.and.m%n_iter_==0,'t-SNE clone clears fit')
  call require(m%perplexity==3.and.m%learning_rate==.1_dp.and.m%random_state==42,'t-SNE clone controls')
 end select
 allocate(settings%items(1));settings%items(1)%name='init';settings%items(1)%value=param(reshape([(real(i,dp)*.001_dp,i=1,36)],[18,2]))
 call set_search_params(base,settings);reference=base;z=base%fit_transform(x)
 expected=reference%fit_transform(x,reference%init_embedding)
 call require(all(z==expected),'constructor array initialization matches fit argument')
 call reset_search_clone(base)
 call require(allocated(base%init_embedding).and..not.allocated(base%embedding_),'clone retains constructor array and clears learned embedding')
 settings%items(1)%value=param('random');call set_search_params(base,settings)
 call require(.not.allocated(base%init_embedding),'string init clears constructor array')
 settings%items(1)%name='learning_rate';settings%items(1)%value=param('auto');call set_search_params(base,settings)
 call require(base%learning_rate==-1,'auto learning rate parameter mapping')
 settings%items(1)%name='max_iter';settings%items(1)%value=param();call set_search_params(base,settings)
 call require(base%max_iter==1000,'None max_iter parameter mapping');base%max_iter=300;base%learning_rate=.1_dp
 deallocate(settings%items);allocate(settings%items(12))
 settings%items(1)%name='map__n_components';settings%items(1)%value=param(2)
 settings%items(2)%name='map__max_iter';settings%items(2)%value=param(300)
 settings%items(3)%name='map__n_iter_without_progress';settings%items(3)%value=param(200)
 settings%items(4)%name='map__random_state';settings%items(4)%value=param(42)
 settings%items(5)%name='map__perplexity';settings%items(5)%value=param(3._dp)
 settings%items(6)%name='map__early_exaggeration';settings%items(6)%value=param(1._dp)
 settings%items(7)%name='map__learning_rate';settings%items(7)%value=param(.1_dp)
 settings%items(8)%name='map__min_grad_norm';settings%items(8)%value=param(1.e10_dp)
 settings%items(9)%name='map__metric';settings%items(9)%value=param('euclidean')
 settings%items(10)%name='map__method';settings%items(10)%value=param('exact')
 settings%items(11)%name='map__init';settings%items(11)%value=param('random')
 settings%items(12)%name='map__angle';settings%items(12)%value=param(.2_dp)
 call set_search_params(graph,settings);call graph%fit(x)
 select type(m=>graph%steps(2)%model)
 type is(tsne)
  call require(m%method=='exact'.and.m%angle==.2_dp.and.m%n_iter_without_progress==200,'typed t-SNE search controls')
 end select
 sparse=csr_from_dense(x);graph=pipeline();allocate(graph%steps(1));graph%steps(1)%name='map'
 allocate(graph%steps(1)%model,source=base);mapped=graph%fit_transform_mixed(sparse)
 call require(allocated(mapped%dense).and.all(shape(mapped%dense)==[18,2]),'t-SNE CSR terminal map')
 select type(m=>graph%steps(1)%model)
 type is(tsne)
  call require(m%n_features_in_==3,'t-SNE CSR feature metadata')
 end select
 base%metric='precomputed';call require(search_pairwise(base),'t-SNE precomputed tag')
 base%metric='euclidean';call require(.not.search_pairwise(base),'t-SNE feature tag')
 search%cv=3;search%scorer_func=>embedding_score
 allocate(search%estimator,source=graph);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
 call search%fit(x);call require(size(search%cv_results_%params)==2,'t-SNE custom grid')
 print *,'t-SNE Pipeline and search passed'
contains
 recursive real(dp)function embedding_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  value=0
  select type(model)
  type is(tsne);value=-model%kl_divergence_
  type is(pipeline);value=embedding_score(model%steps(size(model%steps))%model,x)
  class default;call require(.false.,'unexpected embedding score model')
  end select
 end function
end program
