program sparse_neighbor_transformers
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
  implicit none
  type(kneighbors_transformer)::knn
  type(radius_neighbors_transformer)::radius
  type(csr_matrix)::features,queries,graph
  real(dp)::x(4,2),q(2,2)
  integer::i

  x(:,1)=[0._dp,1._dp,3._dp,8._dp];x(:,2)=0
  q(:,1)=[.25_dp,6._dp];q(:,2)=0
  features=csr_from_dense(x);queries=csr_from_dense(q)

  ! Distance mode returns n_neighbors+1 entries per query, as in sklearn.
  knn%n_neighbors=1;knn%metric='euclidean'
  call knn%fit(features)
  graph=knn%transform(queries)
  do i=1,graph%n_rows
    print *,'KNN columns:',graph%indices(graph%indptr(i):graph%indptr(i+1)-1)
    print *,'KNN distances:',graph%data(graph%indptr(i):graph%indptr(i+1)-1)
  end do

  radius%radius=2;radius%metric='euclidean';radius%mode='connectivity'
  call radius%fit(features)
  graph=radius%transform(queries)
  do i=1,graph%n_rows
    print *,'Radius columns:',graph%indices(graph%indptr(i):graph%indptr(i+1)-1)
  end do
end program
