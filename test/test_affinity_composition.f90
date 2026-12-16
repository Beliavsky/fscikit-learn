program test_affinity_composition
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:affinity_propagation,birch
 use sklearn_pipeline,only:pipeline
 use sklearn_frozen,only:frozen_estimator
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_composition,only:clone_model
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params,reset_search_clone,search_pairwise
 use sklearn_search,only:grid_search_cv
 use sklearn_sparse,only:csr_from_dense
 use sklearn_birch_estimators,only:make_clusterer
 implicit none
 type(affinity_propagation),target::model
 type(affinity_propagation)::fresh
 type(pipeline)::pipe
 type(frozen_estimator)::frozen
 type(birch)::outer
 type(parameter_set)::settings
 type(composition_matrix)::input
 type(grid_search_cv)::search
 class(*),allocatable::copy
 real(dp)::x(18,3),s(18,18),matrix(2,2)
 real(dp),allocatable::mapped(:,:)
 integer,allocatable::labels(:)
 integer::i,j
 character(32)::guard
 do i=1,18;x(i,:)=[real((i-1)/6,dp)*3,real(mod(i,6),dp)/100,0._dp];end do
 do i=1,18;do j=1,18;s(i,j)=-sum((x(i,:)-x(j,:))**2);end do;end do
 call get_command_argument(1,guard)
 model%random_state=42;model%damping=.7_dp;model%max_iter=60;model%convergence_iter=5
 model%preference_values=[-2._dp,-4._dp]
 if(guard=='precomputed_predict')then
  fresh%affinity='precomputed';call fresh%fit(s);labels=fresh%predict(s);error stop 'precomputed predict guard'
 end if
 if(guard=='sparse_precomputed')then
  fresh%affinity='precomputed';call fresh%fit(csr_from_dense(s));error stop 'CSR precomputed guard'
 end if
 call model%fit(csr_from_dense(x));labels=model%predict(x)
 call clone_model(model,copy)
 select type(copy)
 type is(affinity_propagation)
  call require(.not.allocated(copy%labels_).and..not.allocated(copy%cluster_centers_csr_).and.allocated(copy%preference_values),'AP clone clears modes and retains preferences')
  copy%preference_values=0;call require(all(model%preference_values==[-2._dp,-4._dp]),'owned preference copies')
 end select
 call frozen%set_params(model);input%sparse=csr_from_dense(x)
 call require(all(frozen%bridge_component_labels(input)==labels),'Frozen AP CSR prediction')
 outer%n_clusters_estimator=make_clusterer(model);call reset_search_clone(outer)
 select type(m=>outer%n_clusters_estimator%estimator)
 type is(affinity_propagation)
  call require(.not.allocated(m%labels_).and.allocated(m%preference_values),'BIRCH AP constructor clone')
 end select
 allocate(pipe%steps(1));pipe%steps(1)%name='ap';allocate(pipe%steps(1)%model,source=model)
 if(guard=='weights')then;call pipe%fit(x,sample_weight=[(1._dp,i=1,18)]);error stop 'weights guard';end if
 labels=pipe%fit_predict(csr_from_dense(x))
 call require(all(labels==model%labels_).and.all(pipe%predict(csr_from_dense(x))==real(model%predict(x),dp)),'AP Pipeline CSR fit_predict and prediction')
 if(guard=='transform')then;mapped=pipe%transform(x);error stop 'transform guard';end if
 allocate(settings%items(1));settings%items(1)%name='preference'
 matrix(1,:)=[-2._dp,-3._dp];matrix(2,:)=[-4._dp,-5._dp]
 settings%items(1)%value=param(matrix);call set_search_params(model,settings);matrix=0
 call require(all(model%preference_values==[-2._dp,-3._dp,-4._dp,-5._dp]),'matrix preferences flatten in Source C order')
 settings%items(1)%value=param(huge(1._dp));call set_search_params(model,settings)
 call require(allocated(model%preference_values),'explicit huge preference remains distinct from None')
 settings%items(1)%value=param();call set_search_params(model,settings)
 call require(.not.allocated(model%preference_values),'None restores median preference')
 settings%items(1)%name='damping';settings%items(1)%value=param(.7_dp)
 if(guard=='damping')settings%items(1)%value=param(1._dp)
 call set_search_params(model,settings)
 if(guard=='damping')then;call model%fit(x);error stop 'damping guard';end if
 allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='preference';search%param_grid(1)%axes(1)%values=[param(),param(-3._dp)]
 search%cv=3;search%scorer_func=>score
 if(guard=='default_score')nullify(search%scorer_func)
 call search%fit(x);labels=search%predict_class(x)
 if(guard=='default_score')error stop 'default score guard'
 call require(size(labels)==18,'AP custom-scored search predictions')
 model%affinity='precomputed';call require(search_pairwise(model),'AP pairwise tag')
 print *,'AP dense/CSR pipeline, frozen, preferences, clones, pairwise tags and search PASS'
contains
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-100
  select type(model);type is(affinity_propagation);v=-real(size(model%cluster_centers_indices_),dp);end select
 end function
end program
