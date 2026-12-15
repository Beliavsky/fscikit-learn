program test_neighbor_fallback_metrics
  use sklearn_common,only:dp,require
  use sklearn_neighbors,only:nearest_neighbors,kneighbors_classifier,kneighbors_regressor, &
    radius_neighbors_classifier,radius_neighbors_regressor
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
  implicit none
  character(16),parameter::metrics(*)=[character(16)::'correlation','yule','nan_euclidean']
  type(nearest_neighbors)::nn
  type(kneighbors_classifier)::kc
  type(kneighbors_regressor)::kr
  type(radius_neighbors_classifier)::rc
  type(radius_neighbors_regressor)::rr
  type(csr_matrix)::graph,sparse
  real(dp)::x(3,3),q(1,3),missing(4,3),queries(2,3),nan
  real(dp),allocatable::d(:,:),y(:),prob(:,:)
  integer,allocatable::ids(:,:),labels(:)
  integer::i
  character(32)::guard
  nan=ieee_value(0._dp,ieee_quiet_nan)
  x(1,:)=[.1_dp,.1_dp,.2_dp];x(2,:)=[.3_dp,.2_dp,.1_dp];x(3,:)=[.8_dp,.4_dp,.2_dp]
  q(1,:)=[.2_dp,.1_dp,.4_dp]
  call get_command_argument(1,guard)
  if(guard=='infinity')then
    x(1,1)=ieee_value(0._dp,ieee_positive_inf)
    nn%metric='nan_euclidean';call nn%fit(x)
    error stop 'infinity accepted'
  else if(guard=='nan_nonmissing')then
    x(1,1)=nan;nn%metric='correlation';call nn%fit(x)
    error stop 'NaN accepted with finite-only metric'
  else if(guard=='sparse')then
    sparse=csr_from_dense(x);nn%metric='nan_euclidean';call nn%fit(sparse)
    error stop 'unsupported sparse fit accepted'
  else if(guard=='mutable_reject')then
    x(1,1)=nan;nn%metric='nan_euclidean';call nn%fit(x)
    nn%metric='euclidean';q(1,1)=nan;call nn%kneighbors(q,d,ids,n_neighbors=1)
    error stop 'live finite-only tag accepted NaN'
  else if(guard=='bad_tree')then
    nn%metric='nan_euclidean';nn%algorithm='ball_tree';call nn%fit(x)
    error stop 'unsupported tree accepted'
  end if
  do i=1,size(metrics)
    nn%metric=metrics(i);nn%n_neighbors=3;call nn%fit(x)
    call require(nn%fit_method_=='brute','fallback metric selects brute engine')
    call nn%kneighbors(q,d,ids)
    call require(all(shape(d)==[1,3]).and..not.any(ieee_is_nan(d)),'fallback metric query')
    kc%metric=metrics(i);kc%n_neighbors=3;call kc%fit(x,[2,2,5])
    labels=kc%predict(q);prob=kc%predict_proba(q)
    call require(all(labels==2).and.maxval(abs(prob(1,:)-[2._dp/3,1._dp/3]))<1.e-14_dp, &
      'fallback metric K prediction/probabilities')
    kr%metric=metrics(i);kr%n_neighbors=3;call kr%fit(x,[1._dp,3._dp,8._dp])
    y=kr%predict(q);call require(all(abs(y-4)<1.e-14_dp),'fallback metric K regression')
    rc%metric=metrics(i);rc%radius=4;call rc%fit(x,[2,2,5])
    labels=rc%predict(q);prob=rc%predict_proba(q)
    call require(all(labels==2).and.maxval(abs(prob(1,:)-[2._dp/3,1._dp/3]))<1.e-14_dp, &
      'fallback metric radius prediction/probabilities')
    rr%metric=metrics(i);rr%radius=4;call rr%fit(x,[1._dp,3._dp,8._dp])
    y=rr%predict(q);call require(all(abs(y-4)<1.e-14_dp),'fallback metric radius regression')
  end do
  missing(1,:)=[1._dp,nan,3._dp];missing(2,:)=[nan,2._dp,3._dp]
  missing(3,:)=[1._dp,2._dp,nan];missing(4,:)=nan
  queries(1,:)=[1._dp,2._dp,3._dp];queries(2,:)=nan
  kr%metric='nan_euclidean';kr%n_neighbors=3;call kr%fit(missing,[1._dp,4._dp,7._dp,10._dp])
  y=kr%predict(queries);call require(abs(y(1)-4)<1.e-14_dp,'missing-feature K prediction')
  rc%metric='nan_euclidean';rc%radius=.01_dp;rc%outlier_mode='most_frequent'
  call rc%fit(missing,[2,2,5,2]);prob=rc%predict_proba(queries);labels=rc%predict(queries)
  call require(maxval(abs(prob(1,:)-[2._dp/3,1._dp/3]))<1.e-14_dp.and.all(prob(2,:)==[1._dp,0._dp]) &
    .and.all(labels==2),'missing-feature radius and all-missing outlier probabilities')
  kc%metric='nan_euclidean';kc%weights='distance';kc%n_neighbors=1
  call kc%fit(missing,[5,2,2,2]);labels=kc%predict(queries(2:2,:));prob=kc%predict_proba(queries(2:2,:))
  call require(all(labels==2).and.all(ieee_is_nan(prob)), &
    'weighted_mode NaN counts retain the first fitted class even when absent from selected labels')
  call kc%fit(missing,[2,5,5,5]);labels=kc%predict(queries(2:2,:))
  call require(all(labels==2),'weighted_mode keeps initial class when its count is NaN')
  nn%metric='nan_euclidean';nn%n_neighbors=2;call nn%fit(missing);call nn%kneighbors(queries,d,ids)
  call require(all(d(1,:)==0).and.all(ieee_is_nan(d(2,:))),'all-missing query preserves NaN distances')
  nn%metric='euclidean';call nn%fit(x);nn%metric='nan_euclidean'
  call nn%kneighbors(queries(2:2,:),d,ids,n_neighbors=1)
  call require(all(d==0),'live missing-value tag preserves fitted optimized Euclidean kernel')
  graph=nn%radius_neighbors_graph(queries(2:2,:),radius=.01_dp,mode='distance')
  call require(graph%nnz()==3.and.all(graph%data==0),'live missing-value tag radius dispatch')
  kc%metric='euclidean';kc%n_neighbors=3;call kc%fit(x,[2,2,5]);kc%metric='nan_euclidean'
  labels=kc%predict(queries(2:2,:));call require(all(labels==2),'supervised live NaN validation tag')
  print *,'Correlation, Yule and nan_euclidean neighbor queries and predictions PASS'
end program
