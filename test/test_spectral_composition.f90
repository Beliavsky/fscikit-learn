program test_spectral_composition
 use sklearn_common,only:dp,require
 use sklearn_spectral,only:spectral_embedding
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
 type(spectral_embedding)::base,reference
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
 base%affinity='rbf';base%gamma=.4_dp;base%n_neighbors=5;base%eigen_solver='arpack';base%random_state=42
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
 case('neighbors_zero')
  allocate(settings%items(1));settings%items(1)%name='n_neighbors';settings%items(1)%value=param(0)
  call set_search_params(base,settings);error stop 'neighbor parameter guard missed'
 case('tol_negative')
  allocate(settings%items(1));settings%items(1)%name='eigen_tol';settings%items(1)%value=param(-1._dp)
  call set_search_params(base,settings);error stop 'tol parameter guard missed'
 end select
 call require(graph%bridge_supports('fit_transform').and..not.graph%can_transform(),'SpectralEmbedding fit-only capabilities')
 z=graph%fit_transform(x);scaled=scaler%fit_transform(x);reference=base;expected=reference%fit_transform(scaled)
 call require(maxval(abs(matmul(z,transpose(z))-matmul(expected,transpose(expected))))<1.e-10_dp,'SpectralEmbedding Pipeline fit_transform')
 if(arg=='transform')then
  z=graph%transform(x);error stop 'transform guard missed'
 else if(arg=='names')then
  names=graph%get_feature_names_out();error stop 'names guard missed'
 end if
 call graph%fit(x);call reset_search_clone(graph)
 select type(m=>graph%steps(2)%model)
 type is(spectral_embedding)
  call require(.not.allocated(m%embedding_).and..not.allocated(m%affinity_matrix_).and.m%n_features_in_==0,'SpectralEmbedding clone clears fit')
  call require(m%gamma==.4_dp.and.m%eigen_solver=='arpack'.and.m%random_state==42,'SpectralEmbedding clone controls')
 end select
 allocate(settings%items(1));settings%items(1)%name='gamma';settings%items(1)%value=param();call set_search_params(base,settings)
 settings%items(1)%name='n_neighbors';call set_search_params(base,settings)
 settings%items(1)%name='eigen_solver';call set_search_params(base,settings)
 settings%items(1)%name='eigen_tol';settings%items(1)%value=param('auto');call set_search_params(base,settings)
 call require(base%gamma==-1.and.base%n_neighbors==0.and.base%eigen_solver=='arpack'.and.base%eigen_tol==-1,'SpectralEmbedding optional parameter mappings')
 sparse=csr_from_dense(x);graph=pipeline();allocate(graph%steps(1));graph%steps(1)%name='map'
 allocate(graph%steps(1)%model,source=base);mapped=graph%fit_transform_mixed(sparse)
 call require(allocated(mapped%dense).and.all(shape(mapped%dense)==[18,2]),'SpectralEmbedding CSR terminal map')
 select type(m=>graph%steps(1)%model)
 type is(spectral_embedding)
  call require(m%n_features_in_==3,'SpectralEmbedding CSR feature metadata')
 end select
 base%affinity='precomputed';call require(search_pairwise(base),'SpectralEmbedding precomputed tag')
 base%affinity='precomputed_nearest_neighbors';call require(search_pairwise(base),'SpectralEmbedding precomputed-NN tag')
 search%cv=3;search%scorer_func=>embedding_score
 allocate(search%estimator,source=graph);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
 call search%fit(x);call require(size(search%cv_results_%params)==2,'SpectralEmbedding custom grid')
 print *,'SpectralEmbedding Pipeline and search passed'
contains
 recursive real(dp)function embedding_score(model,x,yr,yi)result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  value=0
  select type(model)
  type is(spectral_embedding);value=-sum(model%embedding_**2)
  type is(pipeline);value=embedding_score(model%steps(size(model%steps))%model,x)
  class default;call require(.false.,'unexpected embedding score model')
  end select
 end function
end program
