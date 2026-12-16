program test_tsne_metric_params
 use sklearn_common,only:dp,require
 use sklearn_tsne,only:tsne
 use sklearn_neighbors,only:neighbor_metric_parameters
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_feature_composition,only:clone_model
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_pipeline,only:pipeline
 use sklearn_search,only:grid_search_cv
 implicit none
 type(tsne)::model
 type(neighbor_metric_parameters)::params
 type(csr_matrix)::wide
 type(parameter_set)::settings
 type(pipeline)::pipe
 type(grid_search_cv)::search
 class(*),allocatable::copy
 real(dp)::x(24,3)
 real(dp),allocatable::z(:,:)
 integer::i
 character(32)::guard
 call get_command_argument(1,guard)
 model%init='random';model%perplexity=2.5_dp;model%early_exaggeration=1;model%learning_rate=.1_dp
 model%max_iter=300;model%min_grad_norm=1;model%random_state=42
 if(guard=='memory')then
  wide=csr_from_arrays(64,200000,[(i,i=1,65)],[(i,i=1,64)],[(1._dp,i=1,64)])
  model%metric='minkowski';model%metric_params%p=2;z=model%fit_transform(wide)
  call require(all(shape(z)==[64,2]),'typed metric wide CSR shape')
  print *,'parameterized t-SNE without dense feature table';stop
 end if
 do i=1,24;x(i,:)=[sin(.31_dp*i),cos(.17_dp*i),.1_dp*i];end do
 model%metric='minkowski';params%p=3;params%w=[1.25_dp,1.5_dp,1.75_dp];model%metric_params=params
 model%method='exact';z=model%fit_transform(x)
 model%method='barnes_hut';call model%fit(x)
 call clone_model(model,copy)
 select type(copy)
 type is(tsne)
  call require(all(copy%metric_params%w==params%w).and..not.allocated(copy%embedding_),'clone preserves typed parameters and clears fit')
 end select
 allocate(settings%items(1));settings%items(1)%name='metric_params';settings%items(1)%value=param()
 call set_search_params(model,settings);call require(.not.model%metric_params%configured(),'None clears TSNE parameters')
 model%metric_params%p=1;z=model%fit_transform(csr_from_dense(x))
 model%metric_params=neighbor_metric_parameters()
 allocate(pipe%steps(1));pipe%steps(1)%name='map';allocate(pipe%steps(1)%model,source=model)
 allocate(search%estimator,source=pipe);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__metric_params';search%param_grid(1)%axes(1)%values=[param(params)]
 search%cv=3;search%scorer_func=>score;call search%fit(x)
 print *,'t-SNE exact/BH typed metric parameters, CSR, clones and searches PASS'
contains
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-1
 end function
end program
