program test_bernoulli_vector
  use sklearn_naive_bayes, only: bernoulli_nb
  use sklearn_common, only: dp,require
  use sklearn_sparse, only: csr_matrix,csr_from_dense
  implicit none
  type(bernoulli_nb) :: model,copy
  type(csr_matrix) :: sparse
  real(dp) :: x(6,2),expected(2,2),before(2,2)
  real(dp), allocatable :: dense(:,:),compressed(:,:)
  integer :: c
  x(1,:)=[1._dp,0._dp];x(2,:)=[0._dp,1._dp];x(3,:)=0
  x(4,:)=[1._dp,0._dp];x(5,:)=[0._dp,1._dp];x(6,:)=0
  model%alpha_per_feature=[.2_dp,.4_dp];sparse=csr_from_dense(x)
  call model%fit(x,[-3,-3,-3,7,7,7])
  do c=1,2
    expected(c,:)=log(1+model%alpha_per_feature)-log(3+2*model%alpha_per_feature(c))
  end do
  call require(maxval(abs(model%feature_log_prob_-expected))<1.e-14_dp,'source class-axis alpha denominator')
  dense=model%predict_proba(x);compressed=model%predict_proba(sparse)
  call require(maxval(abs(dense-compressed))<1.e-13_dp,'vector alpha dense/CSR prediction')
  copy=model;before=model%feature_count_
  model%alpha_per_feature=[.7_dp,.1_dp]
  call model%partial_fit(sparse,[-3,-3,-3,7,7,7],sample_weight=spread(0._dp,1,6))
  call require(all(model%feature_count_==before),'zero-weight smoothing update preserves raw counts')
  call require(any(abs(model%feature_log_prob_-copy%feature_log_prob_)>1.e-4_dp),'updated vector recomputes probabilities')
  model%alpha_per_feature=[0._dp,1.e-12_dp];model%force_alpha=.false.
  call model%fit(sparse,[-3,-3,-3,7,7,7])
  call require(all(model%alpha_per_feature==[0._dp,1.e-12_dp]),'alpha floor preserves input vector')
  call require(maxval(abs(model%feature_log_prob_-log((1+1.e-10_dp)/(3+2.e-10_dp))))<1.e-14_dp, &
    'alpha floor applies before source broadcast')
  x=0;model%alpha_per_feature=[.2_dp,.4_dp];call model%fit(x,spread(-3,1,6))
  call require(all(shape(model%feature_log_prob_)==[2,2]),'single-class source expands probability rows')
  sparse=csr_from_dense(x);dense=model%predict_proba(x);compressed=model%predict_proba(sparse)
  call require(all(shape(dense)==[6,2]),'single-class source expands output columns')
  call require(maxval(abs(dense-compressed))<1.e-13_dp,'expanded dense/CSR probability parity')
  deallocate(model%alpha_per_feature);call model%fit(x,spread(-3,1,6))
  call require(all(shape(model%feature_log_prob_)==[1,2]),'scalar reset restores one class row')
  print *, 'Bernoulli vector smoothing: PASS'
end program
