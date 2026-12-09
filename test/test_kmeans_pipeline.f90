program test_kmeans_pipeline
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans,mini_batch_kmeans,bisecting_kmeans
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:feature_union,transformer_branch,column_transformer,composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_decomposition,only:pca
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(pipeline),target::model,outer
 type(kmeans),target::k
 type(mini_batch_kmeans),target::m
 type(bisecting_kmeans),target::b
 type(frozen_estimator)::frozen
 type(standard_scaler)::scale
 type(feature_union)::union
 type(csr_matrix)::sx
 type(composition_matrix)::mapped,input
 type(feature_string),allocatable::names(:)
 real(dp)::x(48,3),w(48),qw(5),value,before(2,3)
 real(dp),allocatable::z(:,:),actual(:,:),pred(:)
 integer,allocatable::labels(:),expected(:)
 integer::i,kind
 character(40)::action
 do i=1,48
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)]+mod(i,3)*3._dp
 end do
 w=1;w(1:48:7)=0;qw=1;sx=csr_from_dense(x);scale%with_mean=.false.
 call get_command_argument(1,action)
 do kind=0,2
  model=pipeline();allocate(model%steps(2));model%steps(1)%name='scale';model%steps(2)%name='cluster'
  allocate(model%steps(1)%model,source=scale);z=scale%fit_transform(x)
  k=kmeans(n_clusters=2,n_init=1,max_iter=4,random_state=7)
  m=mini_batch_kmeans(n_clusters=2,max_iter=2,batch_size=8,n_init=1,random_state=7)
  b=bisecting_kmeans(n_clusters=2,n_init=1,max_iter=4,random_state=7)
  select case(kind)
  case(0);allocate(model%steps(2)%model,source=k);expected=k%fit_predict(z,w)
  case(1);allocate(model%steps(2)%model,source=m);expected=m%fit_predict(z,w)
  case(2);allocate(model%steps(2)%model,source=b);expected=b%fit_predict(z,w)
  end select
  labels=model%fit_predict(sx,sample_weight=w)
  call require(all(labels==expected),'clustering Pipeline uses weighted transformed training features')
  call require(model%bridge_kind()==0.and..not.allocated(model%classes_),'clustering Pipeline has non-classifier tags')
  call require(model%bridge_supports('fit_predict').and.model%can_transform(),'clustering transform and fit_predict capabilities')
  if(action=='unsupported_weights')then
   model=pipeline();allocate(model%steps(1));model%steps(1)%name='pca'
   allocate(model%steps(1)%model,source=pca(n_components=2))
   actual=model%fit_transform(x,sample_weight=w)
  end if
  if(action=='proba')actual=model%predict_proba(x)
  if(action=='samples')pred=model%score_samples(x)
  if(action=='inverse')actual=model%inverse_transform(x)
  pred=model%predict(sx);call require(all(pred==real(model%predict_class(sx),dp)),'Pipeline integer/real cluster labels')
  call model%fit(sx,sample_weight=w)
  actual=model%fit_transform(x,sample_weight=w)
  call require(all(actual==model%transform(x)),'weighted clustering fit_transform equals fitted distance transform')
  mapped=model%fit_transform_mixed(sx,sample_weight=w)
  call require(allocated(mapped%dense).and.size(mapped%dense,2)==2,'CSR clustering distance output is dense')
  value=model%score_weighted(sx,w)
  call require(abs(value-model%score(sx,spread(0,1,1),w))<1e-12_dp,'weighted cluster score ignores target shape')
  names=model%get_feature_names_out();call require(size(names)==2,'clustering Pipeline distance names')
  outer=pipeline();allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=model)
  labels=outer%fit_predict(sx,spread(1._dp,1,48),w)
  call require(all(labels==expected),'nested clustering fit_predict and weights')
  call require(abs(outer%score_weighted(x,w)-model%score_weighted(x,w))<1e-10_dp,'nested weighted score bridge')
 end do
 call k%fit(x,sample_weight=w);before=k%cluster_centers_;call frozen%set_params(k)
 call require(frozen%is_fitted().and.frozen%bridge_features()==3,'Frozen KMeans metadata')
 outer=pipeline();allocate(outer%steps(1));outer%steps(1)%name='frozen';allocate(outer%steps(1)%model,source=frozen)
 call outer%fit(sx,sample_weight=w)
 call require(all(outer%predict_class(sx)==k%predict(sx)),'Frozen KMeans CSR response')
 call require(abs(outer%score_weighted(sx,w)-k%score(sx,w))<1e-10_dp,'Frozen KMeans CSR weighted score')
 mapped=outer%fit_transform_mixed(sx,sample_weight=w)
 call require(all(mapped%dense==k%transform(sx)).and.all(before==k%cluster_centers_),'Frozen distance mapping leaves borrowed model unchanged')
 call require(.not.outer%bridge_supports('fit_predict'),'Frozen tail retains absent fit_predict')
 allocate(union%transformer_list(2));union%transformer_list(1)%name='distance';union%transformer_list(2)%name='raw'
 allocate(union%transformer_list(1)%model,source=k);union%transformer_list(2)%action='passthrough'
 mapped=union%fit_transform_mixed(sx)
 call require(mapped%n_cols()==5,'FeatureUnion combines CSR inputs and dense clustering features')
 print '(a)','KMeans family Pipeline native passed'
end program
