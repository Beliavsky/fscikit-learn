program test_sparse_nearest_neighbors
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_neighbors,only:nearest_neighbors,kneighbors_graph
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(nearest_neighbors)::model,saved
  type(csr_matrix)::x,q,raw,empty,graph
  real(dp)::a(7,4),b(3,4),data(63)
  real(dp),allocatable::distance(:,:),dense_graph(:,:)
  integer,allocatable::indices(:,:)
  logical,allocatable::mask(:,:)
  integer::i,j,k,ptr(8),columns(63)
  character(40)::scenario
  a(1,:)=[0._dp,0._dp,1._dp,0._dp];a(2,:)=[1._dp,0._dp,0._dp,2._dp]
  a(3,:)=[0._dp,2._dp,0._dp,1._dp];a(4,:)=[1._dp,1._dp,0._dp,0._dp]
  a(5,:)=a(1,:);a(6,:)=[3._dp,0._dp,2._dp,0._dp];a(7,:)=[0._dp,2._dp,1._dp,1._dp]
  b(1,:)=a(1,:);b(2,:)=[1._dp,1._dp,1._dp,0._dp];b(3,:)=0
  x=csr_from_dense(a);q=csr_from_dense(b);model%n_neighbors=2
  call get_command_argument(1,scenario)
  if(trim(scenario)=='unfitted')call model%kneighbors(q,distance,indices)
  select case(trim(scenario))
  case('fit_precomputed_shape')
    model%metric='precomputed'
  case('fit_minkowski')
    model%p=3
  case('fit_cosine_tree')
    model%metric='cosine';model%algorithm='kd_tree'
  end select
  call model%fit(x)
  select case(trim(scenario))
  case('query_features')
    q%n_cols=5;call model%kneighbors(q,distance,indices)
  case('query_nan')
    q%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%kneighbors(q,distance,indices)
  case('query_structure')
    q%indptr(1)=2;call model%kneighbors(q,distance,indices)
  case('query_empty')
    empty=csr_from_arrays(0,4,[1],[integer::],[real(dp)::]);call model%kneighbors(empty,distance,indices)
  case('query_k')
    call model%kneighbors(q,distance,indices,n_neighbors=8)
  case('query_tree')
    call model%fit(a);call model%kneighbors(q,distance,indices)
  case('radius_negative')
    graph=model%radius_neighbors_graph(q,radius=-1._dp)
  case('precomputed_edges')
    empty=csr_from_arrays(3,3,[1,2,3,4],[1,2,3],[0._dp,0._dp,0._dp])
    model%metric='precomputed';call model%fit(empty)
    call model%kneighbors(distances=distance,indices=indices)
  end select
  call require(len_trim(scenario)==0,'sparse nearest-neighbor guard was not reached')
  call require(model%fit_method_=='brute'.and..not.allocated(model%x_),'sparse fit owns CSR without dense features')
  call require(model%n_features_in_==4.and.model%n_samples_fit_==7,'CSR nearest-neighbor metadata')
  call model%kneighbors(q,distance,indices)
  call require(all(indices(2,:)==[4,1]),'public CSR query matches source nearest indices')
  call model%kneighbors(distances=distance,indices=indices)
  call require(all(indices(:,1)/=[(i,i=1,7)]),'public omitted query excludes self')
  graph=model%kneighbors_graph_csr(q,mode='distance')
  call require(graph%n_rows==3.and.graph%n_cols==7.and.size(graph%data)==6,'public CSR k-neighbor graph')
  dense_graph=model%kneighbors_graph(q,mode='connectivity')
  call require(all(sum(dense_graph,dim=2)==2),'public dense graph adapter from CSR query')
  graph=model%radius_neighbors_graph(q,radius=1._dp,mode='distance',sort_results=.true.)
  mask=model%radius_neighbors(q,radius=1._dp)
  call require(count(mask)==size(graph%data),'public CSR radius mask and graph agree')
  k=1
  do i=1,7
    ptr(i)=k
    do j=4,1,-1
      columns(k:k+1)=j;data(k:k+1)=[.25_dp*a(i,j),.75_dp*a(i,j)];k=k+2
    end do
    columns(k)=1;data(k)=0;k=k+1
  end do
  ptr(8)=k;raw=csr_from_arrays(7,4,ptr,columns,data)
  model%metric='manhattan';call model%fit(raw);saved=model
  call model%kneighbors(b,distance,indices)
  call require(all(indices(:,1)==1).and.all(indices(:,2)==5),'public raw CSR/dense source merge path')
  empty=csr_from_arrays(1,4,[1,1],[integer::],[real(dp)::])
  call model%kneighbors(empty,distance,indices)
  call model%kneighbors(b,distance,indices)
  call require(all(indices(2,:)==[4,1]),'empty CSR query canonicalizes owned fitted storage')
  call saved%kneighbors(b,distance,indices)
  call require(all(indices(2,:)==[1,5]),'assignment owns independent CSR query state')
  graph=kneighbors_graph(saved,2,mode='distance',metric='manhattan',p=2._dp)
  call require(graph%n_rows==7.and.size(graph%data)==14,'functional graph accepts sparse-fitted object')
  call require(all(raw%data==data).and.all(raw%indices==columns).and.all(raw%indptr==ptr), &
    'public sparse fit and queries preserve caller training arrays')
  model%algorithm='brute';model%metric='euclidean';call model%fit(a)
  call require(allocated(model%x_),'dense refit replaces CSR storage')
  call model%kneighbors(q,distance,indices)
  call require(all(indices(2,:)==[4,1]),'CSR query after dense brute fitting')
  print *,'public CSR nearest-neighbor queries: PASS'
end program
