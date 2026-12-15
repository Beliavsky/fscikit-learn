program neighbor_graph_composition_memory
 use sklearn_common,only:dp,require
 use sklearn_neighbor_graph,only:kneighbors_transformer
 use sklearn_neighbors,only:kneighbors_classifier
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 implicit none
 integer,parameter::n=3000,p=2000000
 type(kneighbors_transformer)::graph
 type(kneighbors_classifier)::classifier
 type(pipeline)::features,model
 type(composition_matrix)::z
 type(csr_matrix)::x,q
 integer::i,target(n)
 x=csr_from_arrays(n,p,[(i,i=1,n+1)],[(i,i=1,n)],[(1._dp,i=1,n)])
 q=csr_from_arrays(3,p,[1,2,3,4],[1,1001,2502],[1._dp,1._dp,1._dp])
 do i=1,n
  select case(mod(i-1,3));case(0);target(i)=2;case(1);target(i)=5;case(2);target(i)=9;end select
 end do
 graph%n_neighbors=1;graph%algorithm='brute';classifier%n_neighbors=1;classifier%metric='precomputed'
 allocate(features%steps(1));features%steps(1)%name='graph';allocate(features%steps(1)%model,source=graph)
 z=features%fit_transform_mixed(x)
 call require(z%is_sparse().and.z%n_cols()==n.and.z%sparse%nnz()==2*n,'wide graph Pipeline stays CSR')
 z=features%transform_mixed(q)
 call require(z%is_sparse().and.z%sparse%nnz()==6,'wide graph Pipeline query stays CSR')
 allocate(model%steps(2));model%steps(1)%name='graph';model%steps(2)%name='classifier'
 allocate(model%steps(1)%model,source=graph);allocate(model%steps(2)%model,source=classifier)
 call model%fit(x,target)
 call require(all(model%predict_class(q)==[2,5,9]),'wide graph classifier Pipeline predictions')
 print *,'Graph composition avoids 3000-by-2000000 dense feature design: PASS'
end program
