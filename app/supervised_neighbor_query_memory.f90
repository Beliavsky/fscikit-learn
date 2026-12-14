program supervised_neighbor_query_memory
  use sklearn_common,only:dp,require
  use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier, &
    radius_neighbors_regressor,radius_neighbor_row
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  integer,parameter::n=30000,p=200000,m=13
  type(kneighbors_classifier)::kc
  type(kneighbors_regressor)::kr
  type(radius_neighbors_classifier)::rc
  type(radius_neighbors_regressor)::rr
  type(radius_neighbor_row),allocatable::rows(:)
  type(csr_matrix)::x,q,g
  real(dp),allocatable::d(:,:),y(:)
  integer,allocatable::ids(:,:),labels(:)
  integer::i
  x=csr_from_arrays(n,p,[(i,i=1,n+1)],[(i,i=1,n)],[(1._dp,i=1,n)])
  q=csr_from_arrays(m,p,[(i,i=1,m+1)],[(i,i=1,m)],[(1._dp,i=1,m)])
  y=[(real(i,dp),i=1,n)];labels=[(mod(i,3),i=1,n)]
  kc%n_neighbors=1;call kc%fit(x,labels);call kc%kneighbors(q,d,ids)
  call require(all(ids(:,1)==[(i,i=1,m)]).and.all(d==0),'wide CSR classifier query')
  kr%n_neighbors=1;call kr%fit(x,y);g=kr%kneighbors_graph_csr(q,mode='distance')
  call require(g%nnz()==m.and.all(g%indices==[(i,i=1,m)]).and.all(g%data==0),'wide CSR regressor graph')
  rc%radius=0;call rc%fit(x,labels);rows=rc%radius_neighbors(q,sort_results=.true.)
  do i=1,m
    call require(size(rows(i)%indices)==1.and.all(rows(i)%indices==[i]),'wide CSR classifier ragged query')
  end do
  rr%radius=0;call rr%fit(x,y);g=rr%radius_neighbors_graph(q,mode='distance')
  call require(g%nnz()==m.and.all(g%indices==[(i,i=1,m)]),'wide CSR regressor radius graph')
  print *,'Supervised 30000-by-200000 CSR queries avoid dense training design: PASS'
end program
