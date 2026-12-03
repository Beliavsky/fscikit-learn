program test_sparse_bisecting_kmeans
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_bisecting_kmeans,only:bisecting_kmeans
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan
  implicit none
  type(bisecting_kmeans)::model,elkan,refit
  type(csr_matrix)::x,q,saved,wide_sparse
  real(dp)::a(6,2),w(6),wide(6,3)
  real(dp),allocatable::dist(:,:),before(:,:)
  integer,allocatable::labels(:)
  character(40)::mode
  call get_command_argument(1,mode)
  if(mode=='memory')then
    call memory_case();stop
  end if
  a(:,1)=[-3._dp,-2._dp,-1._dp,1._dp,2._dp,3._dp];a(:,2)=0
  w=[1._dp,2._dp,1._dp,1._dp,1._dp,2._dp]
  x=csr_from_dense(a);q=x;saved=x
  model%n_clusters=2;model%n_init=3;model%tol=0
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('unfitted');labels=refit%predict(q)
    case('clusters');model%n_clusters=7;call model%fit(x,w)
    case('iterations');model%max_iter=0;call model%fit(x,w)
    case('restarts');model%n_init=0;call model%fit(x,w)
    case('tol');model%tol=-1;call model%fit(x,w)
    case('init');model%init='bad';call model%fit(x,w)
    case('algorithm');model%algorithm='bad';call model%fit(x,w)
    case('strategy');model%bisecting_strategy='bad';call model%fit(x,w)
    case('weights');call model%fit(x,[1._dp])
    case('zero_weights');call model%fit(x,spread(0._dp,1,6))
    case('nonfinite');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,w)
    case('query_width');call model%fit(x,w);q%n_cols=3;labels=model%predict(q)
    case('query_nonfinite');call model%fit(x,w);q%data(1)=ieee_value(0._dp,ieee_quiet_nan);labels=model%predict(q)
    case('refit_width')
      call model%fit(a,w);wide(:,:2)=a;wide(:,3)=a(:,1)**2;wide_sparse=csr_from_dense(wide)
      call model%fit(wide_sparse,w);labels=model%predict(wide_sparse)
    case default;error stop 'unknown bisecting guard'
    end select
    error stop 'bisecting guard unexpectedly accepted input'
  end if
  dist=model%fit_transform(x,w)
  call require(abs(minval(model%cluster_centers_(:,1))+2)<1.e-12_dp,'CSR bisect weighted negative center')
  call require(abs(maxval(model%cluster_centers_(:,1))-2.25_dp)<1.e-12_dp,'CSR bisect weighted positive center')
  call require(abs(model%inertia_-4.75_dp)<1.e-12_dp,'CSR fitted-label inertia')
  call require(abs(model%score(x,w)+4.75_dp)<1.e-12_dp,'CSR nearest-center scoring')
  call require(model%n_features_in_==2.and.model%node_count_==3,'CSR hierarchy metadata')
  call require(all(model%tree_sample_counts_==[6,3,3]),'CSR tree counts include zero-storage features')
  call require(maxval(abs(dist-model%transform(a)))<1.e-10_dp,'mixed hierarchy distance queries')
  call require(all(model%predict(x)==model%predict(a)),'mixed hierarchy predicted labels')
  call require(all(x%data==saved%data).and.all(x%indices==saved%indices).and. &
    all(x%indptr==saved%indptr),'CSR hierarchy preserves caller storage')
  before=model%cluster_centers_;x%data=999
  call require(all(model%cluster_centers_==before),'CSR fitted centers own their storage')
  x=saved;elkan=model;elkan%algorithm='elkan';call elkan%fit(x,w)
  call require(maxval(abs(elkan%cluster_centers_-before))<1.e-12_dp,'CSR Elkan weighted split')
  model%n_clusters=1;call model%fit(x,w)
  call require(maxval(abs(model%cluster_centers_))<1.e-12_dp,'CSR single cluster uses unweighted root mean')
  model%n_clusters=3;model%init='k-means++';model%algorithm='elkan';a=2;x=csr_from_dense(a)
  labels=model%fit_predict(x)
  call require(all(labels==0).and.all(model%cluster_centers_==2),'CSR duplicate points and empty leaves')
  a(:,1)=[0._dp,1._dp,2._dp,8._dp,9._dp,10._dp];a(:,2)=0;x=csr_from_dense(a)
  refit%n_clusters=2;call refit%fit(a+100);call refit%fit(x)
  labels=refit%predict(x)
  call require(all(labels==labels(1)),'Source stale dense mean retained after CSR refit')
  call require(any(refit%labels_/=labels),'Source refit prediction differs from fitted labels')
  print *, 'CSR bisecting hierarchy, mixed queries, Elkan, empty leaves and refit semantics passed'
contains
  subroutine memory_case()
    integer,parameter::n=50000,p=20000
    type(bisecting_kmeans)::large
    type(csr_matrix)::features,query
    real(dp),allocatable::values(:,:)
    integer::i
    features%n_rows=n;features%n_cols=p
    allocate(features%indptr(n+1),features%indices(n),features%data(n))
    features%indptr=[(i,i=1,n+1)];features%indices=[(1+mod(i-1,p),i=1,n)];features%data=1
    large%n_clusters=4;large%max_iter=3;large%bisecting_strategy='largest_cluster'
    call large%fit(features)
    call require(large%n_features_in_==p.and.large%node_count_==7,'large CSR hierarchy metadata')
    call require(large%tree_sample_counts_(1)==n,'large CSR hierarchy sample counts')
    query%n_rows=4;query%n_cols=p;query%indptr=[1,2,3,4,5];query%indices=[1,2,3,4];query%data=spread(1._dp,1,4)
    values=large%transform(query)
    call require(all(shape(values)==[4,4]).and.all(ieee_is_finite(values)),'large CSR hierarchy query')
    print *, '50000 x 20000 CSR BisectingKMeans passed without dense training storage'
  end subroutine
end program
