program test_supervised_neighbor_queries
  use sklearn,only:dp
  use sklearn_common,only:require
  use sklearn,only:kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier, &
    radius_neighbors_regressor,radius_neighbor_row,csr_matrix,csr_from_dense
  implicit none
  type(kneighbors_classifier)::kc,copy
  type(kneighbors_regressor)::kr
  type(radius_neighbors_classifier)::rc
  type(radius_neighbors_regressor)::rr
  type(radius_neighbor_row),allocatable::rows(:)
  type(csr_matrix)::s,q,g
  real(dp)::x(4,1),y(4),query(1,1)
  real(dp),allocatable::d(:,:),dense(:,:)
  integer,allocatable::ids(:,:)
  integer::labels(4)
  character(32)::guard
  kc%algorithm='brute';kr%algorithm='brute';rc%algorithm='brute';rr%algorithm='brute'
  call get_command_argument(1,guard)
  if(guard=='unfitted_k')then
    call kc%kneighbors(distances=d,indices=ids)
    error stop 'unfitted K query unexpectedly returned'
  else if(guard=='unfitted_radius')then
    rows=rc%radius_neighbors()
    error stop 'unfitted radius query unexpectedly returned'
  end if
  x(:,1)=[0._dp,1._dp,3._dp,7._dp];y=x(:,1);labels=[2,2,5,5];query=3
  s=csr_from_dense(x);q=csr_from_dense(query)
  kc%n_neighbors=1;call kc%fit(x,labels)
  call kc%kneighbors(distances=d,indices=ids)
  call require(all(ids(:,1)==[2,1,2,3]),'classifier implicit query excludes own row')
  call kc%kneighbors(x,d,ids)
  call require(all(ids(:,1)==[1,2,3,4]).and.all(d==0),'explicit training includes own row')
  copy=kc;kc%n_neighbors=2;kc%metric='invalid';kc%p=-1;kc%weights='invalid'
  call kc%kneighbors(query,d,ids)
  call require(size(d,2)==2.and.ids(1,1)==3,'live default k with frozen fitted geometry')
  call copy%kneighbors(q,d,ids)
  call require(size(d,2)==1.and.ids(1,1)==3,'owned classifier copy and CSR query')
  g=copy%kneighbors_graph_csr(q,mode='distance');dense=copy%kneighbors_graph(q,mode='distance')
  call require(g%nnz()==1.and.g%indices(1)==3.and.g%data(1)==0.and.all(dense==0), &
    'CSR graph retains the explicit zero-distance edge')
  kr%n_neighbors=1;call kr%fit(s,y);call kr%kneighbors(query,d,ids)
  call require(ids(1,1)==3.and.d(1,1)==0,'CSR-fitted regressor with dense query')
  g=kr%kneighbors_graph_csr();call require(g%nnz()==4.and.all(g%indices==[2,1,2,3]),'implicit CSR graph')
  rc%radius=1;call rc%fit(x,labels)
  rows=rc%radius_neighbors()
  call require(size(rows)==4.and.size(rows(3)%indices)==0.and.size(rows(4)%indices)==0, &
    'radius query returns allocated empty rows without prediction outlier errors')
  call require(all(rows(1)%indices==[2]).and.all(rows(2)%indices==[1]),'implicit radius self exclusion')
  rows(1)%indices=4;rows=rc%radius_neighbors()
  call require(all(rows(1)%indices==[2]),'ragged query results are owned')
  rc%metric='invalid';rc%p=-1;rc%weights='invalid';rc%radius=0
  g=rc%radius_neighbors_graph(x,mode='distance',sort_results=.true.)
  call require(g%nnz()==4.and.all(g%indices==[1,2,3,4]).and.all(g%data==0), &
    'live radius with frozen dense geometry and explicit zero edges')
  rr%radius=1;call rr%fit(s,y)
  rows=rr%radius_neighbors(q,sort_results=.true.)
  call require(size(rows)==1.and.all(rows(1)%indices==[3]).and.all(rows(1)%distances==0), &
    'CSR radius query preserves distances and indices')
  g=rr%radius_neighbors_graph(mode='connectivity',sort_results=.true.)
  call require(g%nnz()==2.and.all(g%indices==[2,1]).and.all(g%data==1),'radius connectivity graph')
  print *,'Supervised neighbor queries, live defaults, fitted geometry, ragged ownership and facade: PASS'
end program
