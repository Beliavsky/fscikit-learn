program test_spectral_cluster_search
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:spectral_clustering,birch
 use sklearn_sparse,only:csr_from_dense,csr_matrix,csr_from_arrays
 use sklearn_pipeline,only:pipeline
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params,reset_search_clone,search_pairwise
 use sklearn_feature_composition,only:clone_model
 use sklearn_birch_estimators,only:make_clusterer
 use sklearn_search,only:grid_search_cv
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(spectral_clustering)::model,named
 type(pipeline)::pipe
 type(birch)::outer
 type(grid_search_cv)::search
 type(parameter_set)::settings
 type(csr_matrix)::wide
 class(*),allocatable::copy
 real(dp)::x(24,3),nan
 real(dp),allocatable::response(:)
 integer,allocatable::labels(:),expected(:)
 integer::i
 character(32)::guard
 call get_command_argument(1,guard)
 if(guard=='memory')then
  wide=csr_from_arrays(64,200000,[(i,i=1,65)],[(i,i=1,64)],[(1._dp,i=1,64)])
  model%n_clusters=2;model%affinity_function=>kernel;model%eigen_solver='arpack';model%assign_labels='cluster_qr'
  call model%fit(wide)
  call require(model%n_features_in_==200000.and.size(model%labels_)==64,'wide CSR callable affinity')
  print *,'callable spectral affinity without dense feature table';stop
 end if
 do i=1,24;x(i,:)=[3._dp*((i-1)/8),.01_dp*mod(i,7),.03_dp*mod(i,5)];end do
 model%n_clusters=3;model%eigen_solver='arpack';model%assign_labels='cluster_qr';model%random_state=42
 model%affinity='precomputed';model%affinity_function=>kernel
 call require(.not.search_pairwise(model),'callable affinity overrides stale precomputed tag')
 labels=model%fit_predict(x);named=model;nullify(named%affinity_function);named%affinity='rbf';named%gamma=.4_dp
 expected=named%fit_predict(csr_from_dense(x))
 call require(maxval(abs(model%affinity_matrix_-named%affinity_matrix_))<1.e-12_dp,'callable dense affinity values')
 call require(same_partition(labels,expected),'callable/named affinity clustering')
 call clone_model(model,copy)
 select type(copy)
 type is(spectral_clustering)
  call require(associated(copy%affinity_function,kernel).and..not.allocated(copy%labels_).and..not.allocated(copy%embedding_),'callback clone preserves procedure and clears fit')
 end select
 outer%n_clusters_estimator=make_clusterer(model);call reset_search_clone(outer)
 select type(m=>outer%n_clusters_estimator%estimator)
 type is(spectral_clustering);call require(associated(m%affinity_function,kernel).and..not.allocated(m%labels_),'BIRCH spectral callback clone')
 end select
 allocate(settings%items(1));settings%items(1)%name='eigen_tol';settings%items(1)%value=param('auto')
 call set_search_params(model,settings)
 select case(guard)
 case('tol_negative');settings%items(1)%value=param(-1._dp)
 case('tol_nan');nan=ieee_value(0._dp,ieee_quiet_nan);settings%items(1)%value=param(nan)
 case('components_zero');settings%items(1)%name='n_components';settings%items(1)%value=param(0)
 end select
 if(any(guard==[character(32)::'tol_negative','tol_nan','components_zero']))then
  call set_search_params(model,settings);error stop 'typed guard accepted'
 end if
 settings%items(1)%name='affinity';settings%items(1)%value=param('precomputed');call set_search_params(model,settings)
 call require(.not.associated(model%affinity_function).and.search_pairwise(model),'text affinity clears callback')
 settings%items(1)%value=param(kernel);call set_search_params(model,settings)
 call require(associated(model%affinity_function,kernel).and..not.search_pairwise(model),'typed affinity callback')
 allocate(pipe%steps(1));pipe%steps(1)%name='spectral';allocate(pipe%steps(1)%model,source=model)
 if(guard=='weights')then;call pipe%fit(x,sample_weight=[(1._dp,i=1,24)]);error stop 'weights guard';end if
 expected=pipe%fit_predict(csr_from_dense(x));call require(same_partition(labels,expected),'callable Pipeline CSR')
 if(guard=='predict')then;response=pipe%predict(x);error stop 'predict guard';end if
 allocate(search%estimator,source=pipe);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%cv=3;search%scorer_func=>score
 search%param_grid(1)%axes(1)%name='spectral__affinity';search%param_grid(1)%axes(1)%values=[param(kernel),param('rbf')]
 if(guard=='default_score')nullify(search%scorer_func)
 call search%fit(x)
 if(guard=='default_score')error stop 'default score guard'
 call require(size(search%cv_results_%params)==2,'spectral callback typed grid')
 print *,'SpectralClustering callable affinities, clones, pipelines, typed parameters and searches PASS'
contains
 real(dp)function kernel(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  v=exp(-.4_dp*sum((a-b)**2))
 end function
 logical function same_partition(a,b)result(same)
  integer,intent(in)::a(:),b(:)
  integer::j
  same=.true.
  do j=1,size(a);same=same.and.all((a==a(j)).eqv.(b==b(j)));end do
 end function
 recursive real(dp)function centers(m)result(v)
  class(*),intent(in)::m
  v=0
  select type(m)
  type is(spectral_clustering);v=-real(m%n_clusters,dp)
  type is(pipeline);v=centers(m%steps(size(m%steps))%model)
  end select
 end function
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=centers(model)
 end function
end program
