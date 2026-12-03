program test_sparse_birch
  use sklearn_cluster,only:birch
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_finite
  implicit none
  type(birch)::model,dense,stream,copy
  type(csr_matrix)::x,q,saved
  real(dp)::a(8,2)
  real(dp),allocatable::d(:,:),centers(:,:)
  integer,allocatable::labels(:)
  character(40)::mode
  integer::i
  call get_command_argument(1,mode)
  if(mode=='memory')then
    call memory_case();stop
  end if
  a(:,1)=[0._dp,.1_dp,.2_dp,.3_dp,5._dp,5.1_dp,5.2_dp,5.3_dp];a(:,2)=0
  x=csr_from_dense(a);q=x;saved=x
  model%threshold=.2_dp;model%branching_factor=2;model%n_clusters=0
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('unfitted');labels=model%predict(q)
    case('unfitted_global');call model%partial_fit()
    case('threshold');model%threshold=0;call model%fit(x)
    case('branching');model%branching_factor=1;call model%fit(x)
    case('clusters');model%n_clusters=-1;call model%fit(x)
    case('nonfinite');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
    case('empty');x%n_rows=0;x%indptr=[1];x%indices=[integer::];x%data=[real(dp)::];call model%fit(x)
    case('query_width');call model%fit(x);q%n_cols=3;labels=model%predict(q)
    case('partial_width');call model%fit(x);q%n_cols=3;call model%partial_fit(q)
    case('query_nonfinite');call model%fit(x);q%data(1)=ieee_value(0._dp,ieee_quiet_nan);d=model%transform(q)
    case('fit_predict_labels');model%compute_labels=.false.;labels=model%fit_predict(x)
    case('changed_controls');call model%fit(x);model%threshold=.3_dp;call model%partial_fit(q)
    case default;error stop 'unknown sparse birch guard'
    end select
    error stop 'sparse birch guard accepted input'
  end if
  d=model%fit_transform(x);dense=model;call dense%fit(a)
  call require(all(model%labels_==dense%labels_),'CSR BIRCH training labels')
  call require(maxval(abs(d-model%transform(a)))<1.e-7_dp,'CSR BIRCH mixed transform')
  call require(all(model%predict(x)==model%predict(a)),'CSR BIRCH mixed predict')
  stream=model;call stream%fit(csr_from_dense(a(:4,:)));call stream%partial_fit(a(5:,:))
  call require(maxval(abs(stream%subcluster_centers_-model%subcluster_centers_))<1.e-12_dp,'mixed CSR streaming')
  call require(size(stream%labels_)==4.and.stream%n_samples_seen_==8,'CSR latest-batch labels and count')
  labels=stream%labels_;stream%n_clusters=2;call stream%partial_fit()
  call require(all(stream%labels_==labels),'CSR global-only clustering retains labels')
  copy=stream;centers=copy%subcluster_centers_;call stream%partial_fit(csr_from_dense(a+20))
  call require(all(copy%subcluster_centers_==centers),'CSR BIRCH copy owns tree')
  call require(all(x%data==saved%data).and.all(x%indices==saved%indices).and. &
    all(x%indptr==saved%indptr),'CSR BIRCH preserves caller storage')
  x=csr_from_arrays(4,1,[1,3,5,7,9],spread(1,1,8),[1._dp,2._dp,3._dp,4._dp,7._dp,8._dp,9._dp,10._dp])
  model%threshold=.01_dp;model%branching_factor=50;model%n_clusters=0
  call model%fit(x)
  call require(all(model%subcluster_centers_(:,1)==[2._dp,4._dp,8._dp,10._dp]),'CSR insertion last duplicate wins')
  labels=model%predict(x)
  call require(all(labels==[0,1,2,2]),'CSR query full-distance zero ties follow first centroid')
  d=model%transform(x)
  call require(d(1,1)==0.and.d(1,2)==0,'CSR stored-norm duplicate clipping')
  model%compute_labels=.false.;call model%fit(x)
  call require(all(model%labels_==labels),'CSR unlabeled refit retains previous labels')
  copy=birch();copy%compute_labels=.false.;call copy%fit(x)
  call require(.not.allocated(copy%labels_),'fresh CSR unlabeled fit has no labels')
  print *,'CSR BIRCH sparse insertion, mixed streaming, owned storage and duplicate query ties passed'
contains
  subroutine memory_case()
    integer,parameter::n=20000,p=20000
    type(csr_matrix)::features,query
    type(birch)::large
    real(dp),allocatable::values(:,:)
    features%n_rows=n;features%n_cols=p;features%indptr=[(i,i=1,n+1)]
    features%indices=spread(1,1,n);features%data=spread(1._dp,1,n)
    large%n_clusters=0;large%compute_labels=.false.;call large%fit(features)
    call require(size(large%subcluster_centers_,1)==1.and.large%n_samples_seen_==n,'large CSR BIRCH metadata')
    query%n_rows=1;query%n_cols=p;query%indptr=[1,2];query%indices=[1];query%data=[1._dp]
    values=large%transform(query)
    call require(all(ieee_is_finite(values)).and.all(values==0),'large CSR BIRCH query')
    print *,'20000 x 20000 CSR BIRCH passed without dense training storage'
  end subroutine
end program
