program test_transductive_pipeline
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:dbscan,optics,hdbscan,agglomerative_clustering,spectral_clustering
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_frozen,only:frozen_estimator
 use sklearn_compose,only:reset_target_clone
 use sklearn_transductive_composition,only:transductive_fitted
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(pipeline),target::model,nested
 type(dbscan),target::density
 type(optics)::ordering
 type(hdbscan)::hierarchy
 type(agglomerative_clustering)::agglomerative
 type(spectral_clustering)::spectral
 type(standard_scaler)::scale
 type(frozen_estimator)::frozen
 class(*),allocatable::prototype
 real(dp)::x(36,3),w(36),bad_y(2)
 real(dp),allocatable::z(:,:),mapped(:,:),response(:)
 integer,allocatable::expected(:),actual(:)
 integer::i,j,kind
 character(40)::action
 call get_command_argument(1,action)
 do i=1,36
  j=(i-1)/12;x(i,:)=[.04_dp*mod(i,7)+j*3._dp,.05_dp*mod(i,5)+j*2._dp,.03_dp*mod(i,11)+j*4._dp]
 enddo
 w=1;w(1)=0;bad_y=0;scale%with_mean=.false.
 do kind=1,5
  z=scale%fit_transform(x)
  select case(kind)
  case(1)
   density=dbscan(eps=.5_dp,min_samples=3);expected=density%fit_predict(z);allocate(prototype,source=density)
  case(2)
   ordering=optics(min_samples=3,cluster_method='dbscan',eps=.5_dp);expected=ordering%fit_predict(z);allocate(prototype,source=ordering)
  case(3)
   hierarchy=hdbscan(min_samples=3,min_cluster_size=3);expected=hierarchy%fit_predict(z);allocate(prototype,source=hierarchy)
  case(4)
   agglomerative=agglomerative_clustering(n_clusters=3);expected=agglomerative%fit_predict(z);allocate(prototype,source=agglomerative)
  case(5)
   spectral=spectral_clustering(n_clusters=3,n_init=1,eigen_solver='arpack',random_state=7);expected=spectral%fit_predict(z);allocate(prototype,source=spectral)
  end select
  call reset_target_clone(prototype)
  call require(.not.transductive_fitted(prototype),'Pipeline constructor cloning clears learned clustering labels')
  model=pipeline();allocate(model%steps(2));model%steps(1)%name='scale';model%steps(2)%name='cluster'
  allocate(model%steps(1)%model,source=scale);allocate(model%steps(2)%model,source=prototype)
  call require(model%bridge_supports('fit_predict').and..not.model%bridge_supports('predict'),'Transductive fit_predict differs from predict capability')
  call require(.not.model%can_transform().and..not.model%bridge_supports('score'),'Transductive tails have no transform or score')
  if(action=='predict')then
   call model%fit(x);response=model%predict(x)
  endif
  if(action=='transform')mapped=model%fit_transform(x)
  if(action=='score')then
   call model%fit(x);z=reshape([model%score(x)],[1,1])
  endif
  if(action=='weights'.and.kind==2)call model%fit(x,sample_weight=w)
  actual=model%fit_predict(x,bad_y)
  call require(all(actual==expected),'Transductive Pipeline fit_predict uses transformed training rows and ignores target')
  call require(model%is_fitted().and.model%n_features_in_==3.and..not.allocated(model%classes_),'Transductive fitted metadata')
  call require(transductive_fitted(model%steps(2)%model),'Final transductive model retains fitted state')
  nested=pipeline();allocate(nested%steps(1));nested%steps(1)%name='inner';allocate(nested%steps(1)%model,source=model)
  actual=nested%fit_predict(x,bad_y)
  call require(all(actual==expected),'Nested transductive Pipeline training labels')
  call model%fit(x)
  deallocate(prototype)
 enddo
 density=dbscan(eps=.5_dp,min_samples=3);expected=density%fit_predict(x,w)
 call frozen%set_params(density)
 model=pipeline();allocate(model%steps(1));model%steps(1)%name='frozen';allocate(model%steps(1)%model,source=frozen)
 call model%fit(x,sample_weight=w)
 call require(model%is_fitted().and.model%n_features_in_==3,'Frozen fit-only estimator metadata')
 call model%fit(csr_from_dense(x),sample_weight=w)
 call require(all(density%labels_==expected),'Frozen fit-only model remains unchanged')
 call require(.not.model%bridge_supports('fit_predict').and..not.model%bridge_supports('predict'),'Frozen transductive methods remain unavailable')
 density=dbscan(eps=.5_dp,min_samples=3);model=pipeline();allocate(model%steps(1));model%steps(1)%name='dbscan';allocate(model%steps(1)%model,source=density)
 actual=model%fit_predict(csr_from_dense(x),sample_weight=w)
 call require(all(actual==expected),'DBSCAN Pipeline accepts sparse fitting and weights')
 print '(a)','Transductive clustering Pipeline native passed'
end program
