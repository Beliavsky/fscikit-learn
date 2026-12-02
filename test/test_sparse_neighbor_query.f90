program test_sparse_neighbor_query
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_neighbor_sparse_query,only:sparse_kneighbors,sparse_radius_graph,sparse_neighbor_controls
  implicit none
  type(csr_matrix)::x,q,raw,empty,graph,precomputed
  real(dp)::a(7,4),b(3,4),data(63),p(4,4)
  real(dp),allocatable::distance(:,:)
  integer,allocatable::indices(:,:)
  integer::i,j,k,ptr(8),columns(63),expected(3,2)
  character(16)::effective
  a(1,:)=[0._dp,0._dp,1._dp,0._dp];a(2,:)=[1._dp,0._dp,0._dp,2._dp]
  a(3,:)=[0._dp,2._dp,0._dp,1._dp];a(4,:)=[1._dp,1._dp,0._dp,0._dp]
  a(5,:)=a(1,:);a(6,:)=[3._dp,0._dp,2._dp,0._dp];a(7,:)=[0._dp,2._dp,1._dp,1._dp]
  b(1,:)=a(1,:);b(2,:)=[1._dp,1._dp,1._dp,0._dp];b(3,:)=0
  x=csr_from_dense(a);q=csr_from_dense(b)
  call sparse_neighbor_controls(x,'minkowski',2._dp,'auto',30,2,2._dp,effective)
  call require(effective=='euclidean','CSR constructor resolves default Minkowski metric')
  call sparse_kneighbors(x,q,distance,indices,2,effective)
  expected(1,:)=[1,5];expected(2,:)=[4,1];expected(3,:)=[1,5]
  call require(all(indices==expected),'canonical CSR Euclidean query selection')
  call require(maxval(abs(distance(1,:)))==0,'duplicate exact Euclidean neighbors')
  call require(abs(distance(2,1)-1)<1.e-14_dp,'analytic nearest Euclidean distance')
  call sparse_kneighbors(x,distances=distance,indices=indices,k=2,metric='euclidean')
  call require(all(indices(:,1)/=[(i,i=1,7)]),'implicit CSR query excludes each training sample')
  graph=sparse_radius_graph(x,q,1._dp,'euclidean',.true.)
  call require(all(graph%data<=1).and.graph%n_rows==3.and.graph%n_cols==7,'CSR radius graph dimensions and cutoff')
  k=1
  do i=1,7
    ptr(i)=k
    do j=4,1,-1
      columns(k:k+1)=j;data(k:k+1)=[.25_dp*a(i,j),.75_dp*a(i,j)];k=k+2
    end do
    columns(k)=1;data(k)=0;k=k+1
  end do
  ptr(8)=k;raw=csr_from_arrays(7,4,ptr,columns,data)
  call sparse_kneighbors(raw,b,distance,indices,2,'manhattan')
  expected(:,1)=1;expected(:,2)=5
  call require(all(indices==expected),'Source raw CSR/dense Manhattan merge semantics')
  empty=csr_from_arrays(1,4,[1,1],[integer::],[real(dp)::])
  call sparse_kneighbors(raw,empty,distance,indices,2,'manhattan')
  call require(size(raw%data)<size(data),'empty CSR Manhattan query canonicalizes fitted storage')
  call require(all(indices(1,:)==[1,5]).and.all(distance(1,:)==1),'canonical fallback Manhattan neighbors')
  do i=1,4
    do j=1,4
      p(i,j)=real(abs(i-j),dp)
    end do
  end do
  precomputed=csr_from_dense(p)
  call sparse_kneighbors(precomputed,distances=distance,indices=indices,k=2,metric='precomputed')
  call require(all(indices(1,:)==[3,4]),'Source self exclusion with omitted stored diagonal')
  call require(all(distance(1,:)==[2._dp,3._dp]),'precomputed stored edges retain distances')
  ! Source l2 is a generic CSR distance, unlike the euclidean Gram dispatch.
  raw=csr_from_arrays(1,1,[1,3],[1,1],[.25_dp,.75_dp])
  call sparse_kneighbors(raw,reshape([1._dp],[1,1]),distance,indices,1,'l2')
  call require(abs(distance(1,1)-sqrt(1.125_dp))<1.e-15_dp,'raw CSR l2 generic squared-distance kernel')
  graph=sparse_radius_graph(raw,reshape([1._dp],[1,1]),0._dp,'l2',.false.)
  call require(size(graph%data)==0,'l2 raw duplicates do not use the euclidean Gram cancellation')
  graph=sparse_radius_graph(raw,reshape([1._dp],[1,1]),0._dp,'euclidean',.false.)
  call require(size(graph%data)==1,'Source euclidean raw-storage Gram behavior remains distinct')
  print *,'CSR neighbor query kernels: PASS'
end program
