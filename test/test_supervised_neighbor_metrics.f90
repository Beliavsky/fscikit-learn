program test_supervised_neighbor_metrics
  use sklearn_common,only:dp,require
  use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier, &
    radius_neighbors_regressor
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  implicit none
  character(16),parameter::metrics(*)=[character(16)::'haversine','braycurtis','canberra','hamming', &
    'dice','jaccard','rogerstanimoto','russellrao','sokalmichener','sokalsneath']
  type(kneighbors_classifier)::kc
  type(kneighbors_regressor)::kr
  type(radius_neighbors_classifier)::rc
  type(radius_neighbors_regressor)::rr
  type(csr_matrix)::s,g,query_sparse
  real(dp)::x(3,2),q(1,2),bad(3,3),bray_training(2,4)
  real(dp),allocatable::prediction(:),proba(:,:),d(:,:)
  integer,allocatable::labels(:),ids(:,:)
  integer::i
  character(32)::guard
  x=reshape([.1_dp,.3_dp,.8_dp,.1_dp,.2_dp,.4_dp],[3,2]);q=.2_dp
  rc%algorithm='brute';rr%algorithm='brute'
  call get_command_argument(1,guard)
  if(guard=='sparse')then
    s=csr_from_dense(x);kc%metric='canberra';call kc%fit(s,[2,2,5])
    error stop 'unsupported sparse metric accepted'
  else if(guard=='haversine_dimensions')then
    bad=.1_dp;kr%metric='haversine';kr%n_neighbors=1;call kr%fit(bad,[1._dp,3._dp,8._dp])
    prediction=kr%predict(bad)
    error stop 'invalid haversine query dimensions accepted'
  end if
  do i=1,size(metrics)
    kc%metric=metrics(i);kc%n_neighbors=3;call kc%fit(x,[2,2,5])
    labels=kc%predict(q);proba=kc%predict_proba(q)
    call require(all(labels==2).and.maxval(abs(proba(1,:)-[2._dp/3,1._dp/3]))<1.e-14_dp, &
      'extended metric K classification probabilities')
    call kc%kneighbors(q,d,ids)
    call require(all(d>=0).and.all(shape(ids)==[1,3]),'extended metric fitted query')
    if(i<=3)then
      query_sparse=csr_from_dense(q);call kc%kneighbors(query_sparse,d,ids)
      call require(all(d>=0).and.all(shape(ids)==[1,3]),'extended metric dense-fit CSR query')
      labels=kc%predict(query_sparse);call require(all(labels==2),'extended metric mixed classifier prediction')
    end if
    kr%metric=metrics(i);kr%n_neighbors=3;call kr%fit(x,[1._dp,3._dp,8._dp])
    prediction=kr%predict(q);call require(all(abs(prediction-4)<1.e-14_dp),'extended metric K regression')
    rc%metric=metrics(i);rc%radius=3;call rc%fit(x,[2,2,5])
    labels=rc%predict(q);proba=rc%predict_proba(q)
    call require(all(labels==2).and.maxval(abs(proba(1,:)-[2._dp/3,1._dp/3]))<1.e-14_dp, &
      'extended metric radius classification probabilities')
    rr%metric=metrics(i);rr%radius=3;call rr%fit(x,[1._dp,3._dp,8._dp])
    prediction=rr%predict(q);call require(all(abs(prediction-4)<1.e-14_dp),'extended metric radius regression')
    g=rr%radius_neighbors_graph(q,mode='distance');call require(g%nnz()==3,'extended metric radius graph')
  end do
  bray_training=0;bray_training(:,1)=[1._dp,2._dp]
  query_sparse=csr_from_arrays(2,4,[1,2,6],[1,1,2,3,4],[1._dp,1._dp,1._dp,1._dp,1._dp])
  kc%metric='braycurtis';kc%n_neighbors=1;call kc%fit(bray_training,[2,5])
  call kc%kneighbors(query_sparse,d,ids)
  call require(ids(1,1)==1.and.abs(d(1,1)-.6_dp)<1.e-14_dp, &
    'pinned Bray-Curtis exhausted-row traversal remains inside allocated CSR data')
  rc%metric='haversine';rc%radius=.001_dp;rc%outlier_mode='most_frequent';call rc%fit(x,[2,2,5])
  proba=rc%predict_proba(q);labels=rc%predict(q)
  call require(all(proba==0).and.all(labels==2),'pinned uniform ClassMode outlier probability contract')
  print *,'Ten extended supervised neighbor metrics: fitted queries, graphs, predictions and probabilities PASS'
end program
