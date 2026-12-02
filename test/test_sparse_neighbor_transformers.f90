program test_sparse_neighbor_transformers
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
  implicit none
  type(kneighbors_transformer)::kn,saved
  type(radius_neighbors_transformer)::rn
  type(csr_matrix)::x,q,g,h,precomputed
  real(dp)::a(7,3),b(3,3),dist(7,7),zero_fit(13,13),tied(1,13)
  character(48),allocatable::names(:)
  integer::i,j
  a(1,:)=[0._dp,0._dp,1._dp];a(2,:)=[1._dp,0._dp,0._dp]
  a(3,:)=[0._dp,2._dp,0._dp];a(4,:)=[1._dp,1._dp,0._dp]
  a(5,:)=a(1,:);a(6,:)=[3._dp,0._dp,2._dp];a(7,:)=0
  b(1,:)=a(1,:);b(2,:)=[1._dp,1._dp,1._dp];b(3,:)=0
  x=csr_from_dense(a);q=csr_from_dense(b)
  kn%n_neighbors=2;g=kn%fit_transform(x)
  call require(g%n_rows==7.and.g%n_cols==7.and.size(g%data)==21,'distance transformer adds one neighbor')
  call require(all(g%indptr(2:)-g%indptr(:7)==3),'distance transformer has three stored entries per row')
  do i=1,7
    call require(any(g%indices(g%indptr(i):g%indptr(i+1)-1)==i),'CSR fit_transform includes self')
  end do
  h=kn%transform()
  do i=1,7
    call require(all(h%indices(h%indptr(i):h%indptr(i+1)-1)/=i),'omitted CSR transformer query excludes self')
  end do
  g=kn%transform(q);h=kn%transform(b)
  call require(size(g%data)==9.and.size(h%data)==9,'mixed-storage distance transformer shapes')
  call require(maxval(abs(g%data-h%data))<1.e-13_dp,'canonical mixed-storage KNN distance values')
  kn%mode='connectivity';g=kn%transform(q)
  call require(size(g%data)==6.and.all(g%data==1),'connectivity transformer does not add a neighbor')
  saved=kn;call kn%fit(a);g=kn%transform(q)
  call require(size(g%data)==6,'CSR query after dense transformer refit')
  h=saved%transform();call require(h%n_rows==7,'assignment preserves owned CSR fitting storage')
  names=kn%get_feature_names_out()
  call require(size(names)==7.and.trim(names(1))=='kneighborstransformer0','CSR transformer feature names')
  rn%radius=0;g=rn%fit_transform(x)
  call require(size(g%data)==9.and.all(g%data==0),'zero-radius fit_transform retains duplicate and diagonal zeros')
  h=rn%transform();call require(size(h%data)==2,'zero-radius omitted query excludes own diagonal')
  rn%radius=2;g=rn%transform(q)
  do i=1,g%n_rows
    do j=g%indptr(i)+1,g%indptr(i+1)-1
      call require(g%data(j)>=g%data(j-1),'radius transformer distance rows are sorted')
    end do
  end do
  rn%mode='connectivity';g=rn%transform(q)
  call require(all(g%data==1),'CSR radius connectivity values')
  rn%metric='cosine';rn%mode='distance';rn%radius=0;g=rn%fit_transform(x)
  do i=1,7
    call require(any(g%indices(g%indptr(i):g%indptr(i+1)-1)==i),'CSR cosine fit_transform preserves identity diagonal')
  end do
  h=rn%transform(x,self_query=.true.)
  call require(all(h%indptr==g%indptr).and.all(h%indices==g%indices),'CSR explicit identity adapter')
  call require(all(x%to_dense()==a),'transformer preserves caller CSR features')
  do i=1,7
    do j=1,7
      dist(i,j)=sqrt(sum((a(i,:)-a(j,:))**2))
    end do
  end do
  precomputed=csr_from_dense(dist,store_zeros=.true.)
  kn%metric='precomputed';kn%mode='distance';g=kn%fit_transform(precomputed)
  call require(size(g%data)==21.and.kn%n_features_in_==7,'CSR precomputed refit remains supported')
  x=csr_from_arrays(1,3,[1,3],[2,2],[.25_dp,.75_dp]*(-.1321048632913019_dp))
  rn%metric='cosine';rn%radius=1;call rn%fit(x)
  g=rn%transform(reshape([-.37756350523280824_dp,-1.0911461176191954_dp,-1.277680166386608_dp],[1,3]))
  call require(size(g%data)==1,'mixed raw CSR cosine graph has its expected edge')
  call require(g%data(1)==.1985339988557594_dp,'Source cosine stored-entry products precede duplicate summation')
  zero_fit=0;tied(1,:)=[4._dp,5._dp,8._dp,0._dp,4._dp,3._dp,7._dp,11._dp,6._dp,2._dp,1._dp,9._dp,10._dp]
  kn%metric='precomputed';kn%mode='connectivity';kn%n_neighbors=13;call kn%fit(zero_fit)
  g=kn%transform(tied)
  call require(all(g%indices==[4,11,10,6,5,1,2,9,7,3,12,13,8]),'Source dense precomputed partition/sort tie order')
  print *,'CSR feature graph transformers, self queries, mixed storage and refits: PASS'
end program
