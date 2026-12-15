program test_neighbor_graph_composition
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_neighbors,only:kneighbors_classifier
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
 use sklearn_feature_composition,only:composition_matrix,column_transformer,feature_union,clone_model
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_pairwise_protocol,only:component_pairwise
 use sklearn_distance_metrics,only:get_metric
 implicit none
 type(kneighbors_transformer)::kn,buffer_kn
 type(radius_neighbors_transformer)::rn
 type(kneighbors_classifier)::classifier
 type(pipeline)::model,features,buffer_model
 type(column_transformer)::columns
 type(feature_union)::joined
 type(composition_matrix)::z,qz
 type(csr_matrix)::sx,sq
 type(feature_string),allocatable::names(:)
 type(feature_string)::input_names(1)
 class(*),allocatable::fresh
 real(dp)::x(6,1),q(3,1),bx(8,4),bq(4,4),precision(4,4)
 integer::i
 real(dp),allocatable::probability(:,:)
 integer::target(6),joint_target(6,2)
 integer,allocatable::joint_prediction(:,:)
 x(:,1)=[0._dp,1._dp,3._dp,7._dp,11._dp,20._dp]
 q(:,1)=[.25_dp,8._dp,19._dp];target=[2,2,5,5,9,9]
 sx=csr_from_dense(x);sq=csr_from_dense(q)
 kn%n_neighbors=2;kn%algorithm='brute';classifier%n_neighbors=1;classifier%metric='precomputed'
 allocate(model%steps(2));model%steps(1)%name='graph';allocate(model%steps(1)%model,source=kn)
 model%steps(2)%name='classifier';allocate(model%steps(2)%model,source=classifier)
 call model%fit(x,target)
 call require(all(model%predict_class(q)==[2,5,9]),'graph Pipeline dense nearest-label predictions')
 call require(all(model%predict_class(sq)==[2,5,9]),'graph Pipeline mixed CSR queries')
 probability=model%predict_proba(q)
 call require(all(shape(probability)==[3,3]),'graph Pipeline probability shape')
 call require(all([probability(1,1),probability(2,2),probability(3,3)]==1),'graph Pipeline probability labels')
 joint_target(:,1)=target;joint_target(:,2)=[8,8,3,3,1,1]
 call model%fit(x,joint_target);joint_prediction=model%predict_class_matrix(q)
 call require(all(joint_prediction(:,1)==[2,5,9]).and.all(joint_prediction(:,2)==[8,3,1]), &
  'graph Pipeline preserves multioutput classification targets')
 call model%fit(x,target)
 call clone_model(model%steps(1)%model,fresh)
 select type(fresh)
 type is(kneighbors_transformer)
  call require(.not.fresh%is_fitted().and.fresh%n_samples_fit_==0,'cloning resets fitted graph state')
  call require(fresh%n_neighbors==2.and.fresh%algorithm=='brute','cloning preserves graph constructor controls')
 class default
  call require(.false.,'graph clone retains dynamic type')
 end select
 allocate(features%steps(1));features%steps(1)%name='graph';allocate(features%steps(1)%model,source=kn)
 z=features%fit_transform_mixed(x)
 call require(z%is_sparse().and.z%n_cols()==6.and.z%sparse%nnz()==18,'graph Pipeline fit output remains CSR')
 names=features%get_feature_names_out()
 call require(size(names)==6.and.names(6)%text=='kneighborstransformer5','graph Pipeline output feature names')
 qz=features%transform_mixed(sq)
 call require(qz%is_sparse().and.qz%n_rows()==3.and.qz%n_cols()==6,'graph Pipeline query output remains CSR')
 call model%fit(sx,target)
 call require(all(model%predict_class(sq)==[2,5,9]),'graph Pipeline CSR fitting')
 allocate(columns%transformers(1));columns%transformers(1)%name='graph';columns%transformers(1)%columns=[1]
 allocate(columns%transformers(1)%model,source=kn);columns%sparse_threshold=1
 z=columns%fit_transform_mixed(x)
 call require(z%is_sparse().and.z%n_cols()==6,'ColumnTransformer graph output stays sparse')
 names=columns%get_feature_names_out()
 call require(names(6)%text=='graph__kneighborstransformer5','ColumnTransformer graph feature names')
 allocate(joined%transformer_list(2));joined%transformer_list(1)%name='graph'
 allocate(joined%transformer_list(1)%model,source=kn);joined%transformer_list(2)%name='raw'
 joined%transformer_list(2)%action='passthrough';z=joined%fit_transform_mixed(x)
 call require(z%is_sparse().and.z%n_cols()==7,'FeatureUnion retains graph CSR plus raw features')
 input_names(1)%text='position';call kn%fit(x,input_names);names=kn%feature_names(input_names)
 call require(size(names)==6.and.allocated(kn%feature_names_in_),'graph named feature metadata')
 kn%metric='precomputed';call require(component_pairwise(kn),'named graph precomputed tag')
 kn%metric_object=get_metric('euclidean')
 call require(.not.component_pairwise(kn),'metric object takes precedence over graph pairwise tag')
 rn%algorithm='brute';rn%radius=2
 if(allocated(z%sparse))deallocate(z%sparse)
 z%dense=x;call rn%fit_storage(z);qz=rn%fit_map_storage(z)
 call require(qz%is_sparse().and.qz%sparse%nnz()==10,'radius composition includes self and inclusive boundary')
 ! Pinned sklearn 1.6.1 CSR Mahalanobis context: the training graph's
 ! sparse work buffer must survive into the first pipeline query.
 bx(1,:)=[1,0,1,1];bx(2,:)=bx(1,:);bx(3,:)=0;bx(4,:)=[1,0,0,0]
 bx(5,:)=[0,1,0,0];bx(6,:)=[1,0,1,0];bx(7,:)=[0,1,0,1];bx(8,:)=[0,0,0,1]
 bq(1,:)=[0,0,1,0];bq(2,:)=[1,0,0,1];bq(3,:)=[1,1,0,0];bq(4,:)=[0,0,0,1]
 precision=0
 do i=1,4;precision(i,i)=1/(1._dp+.25_dp*i);end do
 precision(1,2)=.05_dp;precision(2,1)=.05_dp
 buffer_kn%n_neighbors=2;buffer_kn%metric_object=get_metric('mahalanobis',vi=precision)
 classifier%n_neighbors=2;classifier%weights='distance'
 allocate(buffer_model%steps(2));buffer_model%steps(1)%name='graph'
 allocate(buffer_model%steps(1)%model,source=buffer_kn);buffer_model%steps(2)%name='classifier'
 allocate(buffer_model%steps(2)%model,source=classifier)
 call buffer_model%fit(csr_from_dense(bx),[2,5,9,2,5,9,2,5])
 call require(all(buffer_model%predict_class(csr_from_dense(bq))==[5,2,2,2]), &
  'CSR graph Pipeline retains Mahalanobis training-query context')
 print *,'Neighbor graph composition, CSR outputs, clone reset and metadata: PASS'
end program
