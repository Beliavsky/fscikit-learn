program test_sparse_neighbor_transformers
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
  implicit none
  type(kneighbors_transformer)::kn,saved
  type(radius_neighbors_transformer)::rn
  type(csr_matrix)::x,q,g,h,precomputed
  real(dp)::a(7,3),b(3,3),dist(7,7),zero_fit(13,13),tied(1,13)
  character(48),allocatable::names(:)
  integer::i,j
  character(40)::case_name
  if(command_argument_count()>0)then
    call get_command_argument(1,case_name);call invalid_input()
  end if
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
  call require(.not.any(g%indices(g%indptr(4):g%indptr(5)-1)==4), &
    'Source CSR fitting copy preserves positive cosine diagonal in fit_transform')
  h=rn%transform(x,self_query=.true.)
  call require(all(h%indptr==g%indptr).and.all(h%indices==g%indices),'CSR explicit training-storage adapter')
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
  precomputed=csr_from_dense(reshape([0._dp,1._dp,2._dp,1._dp,0._dp,.5_dp,2._dp,.5_dp,0._dp],[3,3]), &
    store_zeros=.true.)
  rn%metric='precomputed';rn%mode='connectivity';rn%radius=1;call rn%fit(precomputed)
  g=rn%transform(reshape([.8_dp,.2_dp,.4_dp],[1,3]))
  call require(all(g%indices==[1,2,3]),'dense precomputed connectivity query preserves column order')
  q=csr_from_dense(reshape([.8_dp,.2_dp,.4_dp],[1,3]),store_zeros=.true.);h=rn%transform(q)
  call require(all(h%indices==[2,3,1]),'sparse precomputed connectivity query preserves stored distance order')
  print *,'CSR feature graph transformers, self queries, mixed storage and refits: PASS'
contains
  subroutine invalid_input()
    type(kneighbors_transformer)::model
    type(radius_neighbors_transformer)::radius_model
    type(csr_matrix)::sx,query,result
    real(dp)::dense(3,3)
    dense=0;dense(1,1)=1;dense(2,2)=1;dense(3,3)=1
    sx=csr_from_dense(dense);query=csr_from_dense(reshape([2._dp,2._dp,2._dp],[1,3]))
    model%n_neighbors=1
    if(index(trim(case_name),'query_')==1.or.case_name=='self_k'.or.case_name=='identity_storage')call model%fit(sx)
    select case(trim(case_name))
    case('unfitted')
      result=model%transform(query)
    case('fit_nan')
      sx%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(sx)
    case('fit_empty')
      sx=csr_from_arrays(0,3,[1],[integer::],[real(dp)::]);call model%fit(sx)
    case('fit_no_features')
      sx=csr_from_arrays(3,0,[1,1,1,1],[integer::],[real(dp)::]);call model%fit(sx)
    case('fit_structure')
      sx%indptr(4)=5;call model%fit(sx)
    case('fit_mode')
      model%mode='invalid';call model%fit(sx)
    case('fit_metric')
      model%metric='invalid';call model%fit(sx)
    case('fit_sparse_metric')
      model%p=3;call model%fit(sx)
    case('fit_k')
      model%n_neighbors=0;call model%fit(sx)
    case('fit_p')
      model%p=0;call model%fit(sx)
    case('fit_radius')
      radius_model%radius=-1;call radius_model%fit(sx)
    case('fit_precomp_shape')
      sx%n_cols=4;model%metric='precomputed';call model%fit(sx)
    case('query_features')
      query=csr_from_dense(reshape([1._dp,2._dp],[1,2]));result=model%transform(query)
    case('query_nan')
      query%data(1)=ieee_value(0._dp,ieee_quiet_nan);result=model%transform(query)
    case('query_empty')
      query=csr_from_arrays(0,3,[1],[integer::],[real(dp)::]);result=model%transform(query)
    case('query_k')
      model%n_neighbors=3;result=model%transform(query)
    case('self_k')
      model%mode='connectivity';model%n_neighbors=3;result=model%transform()
    case('identity_storage')
      result=model%transform(query,self_query=.true.)
    end select
    call require(.false.,'unknown or accepted transformer invalid-input case')
  end subroutine
end program
