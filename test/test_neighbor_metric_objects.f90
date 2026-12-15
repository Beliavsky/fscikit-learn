program test_neighbor_metric_objects
  use sklearn_common,only:dp,require
  use sklearn_neighbors,only:nearest_neighbors,kneighbors_classifier,kneighbors_regressor, &
    radius_neighbors_classifier,radius_neighbors_regressor
  use sklearn_distance_metrics,only:distance_metric,get_metric
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(nearest_neighbors)::nn
  type(kneighbors_classifier)::kc
  type(kneighbors_regressor)::kr
  type(radius_neighbors_classifier)::rc
  type(radius_neighbors_regressor)::rr
  type(distance_metric)::metric
  type(csr_matrix)::sparse,g
  real(dp)::x(9,3),q(2,3),precision(3,3),asym(3,1),u(1,2),v(1,2)
  real(dp),allocatable::d(:,:),saved(:,:),values(:,:),prediction(:)
  integer,allocatable::ids(:,:),labels(:)
  integer::i,a
  character(32)::guard
  character(16),parameter::algorithms(*)=[character(16)::'auto','brute','ball_tree','kd_tree']
  do i=1,9;x(i,:)=[.2_dp*i,real(mod(i,4),dp),.1_dp*i*i];end do
  q=x(:2,:);precision=0
  precision(1,1)=1;precision(2,2)=.5_dp;precision(3,3)=.25_dp
  call get_command_argument(1,guard)
  nn%metric_object=get_metric('seuclidean',v=[1._dp,2._dp,4._dp]);nn%n_neighbors=2
  if(guard=='kd_covariance')then
    nn%algorithm='kd_tree';call nn%fit(x);error stop 'invalid tree metric accepted'
  else if(guard=='brute_radius')then
    call nn%fit(x);g=nn%radius_neighbors_graph(q);error stop 'object brute radius accepted'
  else if(guard=='empty_csr')then
    call nn%fit(x);q=0;sparse=csr_from_dense(q);call nn%kneighbors(sparse,d,ids)
    error stop 'empty CSR object query accepted'
  else if(guard=='scalar_uniform')then
    kc%metric_object=nn%metric_object;call kc%fit(x,[(mod(i,2),i=1,9)])
    labels=kc%predict(q);error stop 'scalar uniform object classification accepted'
  else if(guard=='radius_classifier')then
    rc%metric_object=nn%metric_object;call rc%fit(x,[(mod(i,2),i=1,9)])
    labels=rc%predict(q);error stop 'brute radius classifier object accepted'
  else if(guard=='radius_regressor')then
    rr%metric_object=nn%metric_object;call rr%fit(x,[(real(i,dp),i=1,9)])
    prediction=rr%predict(q);error stop 'brute radius regressor object accepted'
  end if
  call nn%fit(x);call nn%kneighbors(q,d,ids);saved=d
  call require(nn%fit_method_=='brute'.and.all(ids(:,1)==[1,2]).and.all(d(:,1)==0), &
    'metric object automatic brute query')
  nn%metric_object=get_metric('euclidean');call nn%kneighbors(q,d,ids)
  call require(all(d==saved),'constructor object replacement keeps fitted metric snapshot')
  sparse=csr_from_dense(q);call nn%kneighbors(sparse,d,ids)
  call require(maxval(abs(d-saved))<1.e-14_dp,'object dense-fit CSR queries')
  nn%metric_object=get_metric('mahalanobis',vi=precision);call nn%fit(x);call nn%kneighbors(q,d,ids)
  call require(maxval(abs(d-saved))<1.e-14_dp,'precision matrix object query')
  do a=1,size(algorithms)
    nn%algorithm=algorithms(a);nn%metric_object=get_metric('minkowski',p=3._dp,w=[1._dp,.5_dp,2._dp])
    nn%leaf_size=2;call nn%fit(x);call nn%kneighbors(q,d,ids)
    call require(all(ids(:,1)==[1,2]).and.all(d(:,1)==0),'weighted object query in supported search engines')
    if(a>=3)then
      g=nn%radius_neighbors_graph(q,radius=0._dp,mode='distance')
      call require(g%nnz()==2.and.all(g%data==0),'tree object radius graphs')
    end if
  end do
  kr%metric_object=get_metric('seuclidean',v=[1._dp,2._dp,4._dp]);kr%n_neighbors=3
  call kr%fit(x,[(2._dp,i=1,9)]);prediction=kr%predict(q)
  call require(all(prediction==2),'configured object K regression')
  kc%metric_object=kr%metric_object;kc%weights='distance';kc%n_neighbors=2
  call kc%fit(x,[(2,i=1,9)]);labels=kc%predict(q);values=kc%predict_proba(q)
  call require(all(labels==2).and.all(values==1),'configured object distance-weighted classification')
  nn%metric_object=get_metric('seuclidean',v=[1._dp,2._dp,4._dp])
  nn%algorithm='kd_tree';sparse=csr_from_dense(x);call nn%fit(sparse)
  call nn%kneighbors(q,d,ids);saved=d
  call require(nn%fit_method_=='brute'.and.all(ids(:,1)==[1,2]),'CSR object fit forces brute search')
  sparse=csr_from_dense(q);call nn%kneighbors(sparse,d,ids)
  call require(all(d==saved),'CSR object fit supports sparse and dense queries')
  sparse=csr_from_dense(x);call kr%fit(sparse,[(2._dp,i=1,9)])
  prediction=kr%predict(q);call require(all(prediction==2),'CSR configured object K regression')
  call kc%fit(sparse,[(2,i=1,9)]);labels=kc%predict(q)
  call require(all(labels==2),'CSR configured object distance-weighted classification')
  block
    real(dp)::tiny(2,1),query(1,1)
    tiny(:,1)=[0._dp,1._dp];query=0
    nn%metric_object=get_metric('minkowski',p=2._dp,w=[4._dp])
    nn%algorithm='kd_tree';nn%leaf_size=1;call nn%fit(tiny)
    g=nn%radius_neighbors_graph(query,radius=1.1_dp,mode='distance')
    call require(g%nnz()==2.and.any(g%data==2._dp),'Source weighted-object KD unweighted node bounds')
  end block
  deallocate(nn%metric_object);nn%algorithm='auto';sparse=csr_from_dense(x);call nn%fit(sparse)
  sparse=csr_from_dense(q);call nn%kneighbors(sparse,d,ids)
  call require(all(ids(:,1)==[1,2]).and.all(d(:,1)==0),'ordinary sparse refit clears fitted object')
  deallocate(kr%metric_object);sparse=csr_from_dense(x);call kr%fit(sparse,[(3._dp,i=1,9)])
  prediction=kr%predict(q);call require(all(prediction==3),'ordinary sparse K refit clears search constructor object')
  asym(:,1)=[1._dp,3._dp,5._dp];nn%metric_object=get_metric(asymmetric);nn%algorithm='auto'
  nn%n_neighbors=2;call nn%fit(asym);call nn%kneighbors(distances=d,indices=ids)
  call require(all(d(1,:)==[7._dp,11._dp]).and.all(d(2,:)==[5._dp,13._dp]), &
    'object callback implicit queries do not impose pairwise symmetry')
  metric=get_metric('euclidean');u(1,:)=[0._dp,0._dp];v(1,:)=[3._dp,4._dp]
  values=metric%pairwise(u,v,reduced=.true.)
  call require(all(values==25).and.metric%point_reduced(u(1,:),v(1,:))==25,'unrounded reduced metric keys')
  block
    real(dp),allocatable::training(:,:),query(:,:)
    allocate(training(1024,4),query(1025,4))
    do i=1,1024;training(i,:)=[1._dp,0._dp,1._dp,0._dp];end do
    training(1024,:)=1
    do i=1,1025;query(i,:)=[1._dp,0._dp,0._dp,0._dp];end do
    query(1025,:)=[2._dp,1._dp,1._dp,1._dp]
    nn%metric_object=get_metric('braycurtis');nn%algorithm='brute';nn%n_neighbors=2
    sparse=csr_from_dense(training);call nn%fit(sparse)
    sparse=csr_from_dense(query);call nn%kneighbors(sparse,d,ids)
    call require(all(d(1024,:)==.5_dp),'CSR object query blocks retain next-row kernel storage')
    call nn%kneighbors(query,d,ids)
    call require(all(d(1024,:)==.5_dp),'dense object query blocks retain next-row kernel storage')
  end block
  print *,'Configured DistanceMetric neighbor queries, trees, sparse queries and snapshots PASS'
contains
  function asymmetric(left,right)result(value)
    real(dp),intent(in)::left(:),right(:)
    real(dp)::value
    value=left(1)+2*right(1)
  end function
end program
