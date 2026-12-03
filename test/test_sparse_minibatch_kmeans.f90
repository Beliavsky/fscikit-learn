program test_sparse_minibatch_kmeans
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_minibatch_kmeans,only:mini_batch_kmeans
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan
  implicit none
  type(mini_batch_kmeans)::model,stream,reverse,signed_model
  type(csr_matrix)::x,first,last,saved,q
  real(dp)::a(6,2),expected(2,2)
  real(dp),allocatable::dist(:,:)
  integer,allocatable::labels(:)
  character(40)::mode
  call get_command_argument(1,mode)
  if(mode=='memory')then
    call memory_case();stop
  end if
  a(:,1)=[0._dp,1._dp,2._dp,8._dp,9._dp,10._dp];a(:,2)=[0._dp,1._dp,0._dp,0._dp,1._dp,0._dp]
  x=csr_from_dense(a);saved=x;first=csr_from_dense(a(:3,:));last=csr_from_dense(a(4:,:));q=x
  model%n_clusters=2;model%n_init=1;model%max_iter=2;model%batch_size=3
  model%reassignment_ratio=0;model%max_no_improvement=-1
  allocate(model%initial_centers(2,2));model%initial_centers=a([1,4],:)
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('unfitted');labels=stream%predict(q)
    case('neighbors');model%n_clusters=7;call model%fit(x)
    case('batch');model%batch_size=0;call model%fit(x)
    case('iterations');model%max_iter=0;call model%fit(x)
    case('tol');model%tol=-1;call model%fit(x)
    case('ratio');model%reassignment_ratio=-1;call model%fit(x)
    case('weights');call model%fit(x,[1._dp])
    case('nonfinite');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
    case('initial_shape');deallocate(model%initial_centers);allocate(model%initial_centers(1,2));call model%fit(x)
    case('query_width');call model%fit(x);q%n_cols=3;labels=model%predict(q)
    case('query_nonfinite');call model%fit(x);q%data(1)=ieee_value(0._dp,ieee_quiet_nan);labels=model%predict(q)
    case('fit_predict_labels');model%compute_labels=.false.;labels=model%fit_predict(x)
    case default;error stop 'unknown MiniBatchKMeans guard'
    end select
    error stop 'MiniBatchKMeans guard unexpectedly accepted input'
  end if
  call model%fit(x)
  call require(model%n_features_in_==2.and.model%n_steps_==4.and.model%n_iter_==2,'CSR minibatch metadata')
  call require(sum(model%counts_)==12,'CSR minibatch weighted counts')
  call require(all(model%predict(x)==[0,0,0,1,1,1]),'CSR minibatch cluster labels')
  dist=model%transform(x)
  call require(maxval(abs(dist-model%transform(a)))<1.e-10_dp,'mixed minibatch query storage')
  call require(abs(model%score(x)-model%score(a))<1.e-10_dp,'CSR minibatch score')
  call require(all(x%data==saved%data).and.all(x%indices==saved%indices).and. &
    all(x%indptr==saved%indptr),'CSR minibatch preserves caller storage')
  stream%n_clusters=2;stream%reassignment_ratio=0;allocate(stream%initial_centers(2,2))
  stream%initial_centers=a([1,4],:);reverse=stream
  call stream%partial_fit(first);call stream%partial_fit(a(4:,:))
  call reverse%partial_fit(a(:3,:));call reverse%partial_fit(last)
  expected(:,1)=[1._dp,9._dp];expected(:,2)=1._dp/3
  call require(maxval(abs(stream%cluster_centers_-expected))<1.e-12_dp,'CSR to dense streaming update')
  call require(maxval(abs(reverse%cluster_centers_-expected))<1.e-12_dp,'dense to CSR streaming update')
  call require(all(stream%counts_==3).and.stream%n_steps_==2,'mixed streaming counts')
  signed_model%n_clusters=2;signed_model%n_init=1;signed_model%max_iter=1;signed_model%reassignment_ratio=0
  allocate(signed_model%initial_centers(2,2));signed_model%initial_centers=a([1,4],:)
  call signed_model%fit(x,spread(-1._dp,1,6))
  call require(all(signed_model%counts_==0),'signed nonpositive cluster mass keeps centers')
  call require(signed_model%score(x,spread(-1._dp,1,6))>0,'CSR signed-weight inertia scoring')
  print *, 'CSR minibatch fitting, mixed streaming, signed weights and caller storage passed'
contains
  subroutine memory_case()
    integer,parameter::n=50000,p=20000
    type(mini_batch_kmeans)::large
    type(csr_matrix)::features,query
    real(dp),allocatable::values(:,:)
    integer::i
    features%n_rows=n;features%n_cols=p
    allocate(features%indptr(n+1),features%indices(n),features%data(n))
    features%indptr=[(i,i=1,n+1)];features%indices=[(1+mod(i-1,p),i=1,n)];features%data=1
    large%n_clusters=2;large%n_init=1;large%max_iter=1;large%batch_size=64;large%init_size=128
    large%max_no_improvement=-1;large%reassignment_ratio=0;large%compute_labels=.false.
    call large%fit(features)
    call require(large%n_steps_==781.and.large%n_features_in_==p,'large sparse minibatch metadata')
    call require(sum(large%counts_)==49984,'large sparse minibatch counts')
    query%n_rows=4;query%n_cols=p;query%indptr=[1,2,3,4,5];query%indices=[1,2,3,4];query%data=spread(1._dp,1,4)
    values=large%transform(query)
    call require(all(shape(values)==[4,2]).and.all(ieee_is_finite(values)),'large sparse minibatch query')
    print *, '50000 x 20000 CSR MiniBatchKMeans passed without dense training storage'
  end subroutine
end program
