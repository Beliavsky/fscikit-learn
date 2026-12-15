program neighbor_graph_metric_memory
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 implicit none
 type(kneighbors_transformer)::kn
 type(radius_neighbors_transformer)::rn
 type(csr_matrix)::x,q,g
 integer,parameter::n=30000,p=200000
 integer::i
 x=csr_from_arrays(n,p,[(i,i=1,n+1)],[(i,i=1,n)],[(1._dp,i=1,n)])
 q=csr_from_arrays(3,p,[1,2,3,4],[1,10000,25000],[1._dp,1._dp,1._dp])
 kn%n_neighbors=1;kn%algorithm='brute';call kn%fit(x);g=kn%transform(q)
 call require(g%n_rows==3.and.g%n_cols==n.and.g%nnz()==6,'wide sparse K graph shape')
 rn%radius=0;rn%algorithm='brute';call rn%fit(x);g=rn%transform(q)
 call require(g%nnz()==3.and.all(g%indices==[1,10000,25000]),'wide sparse radius graph support')
 print *,'Graph transformers avoid 30000-by-200000 dense training design: PASS'
end program
