program test_sparse_chains
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_stateless_preprocessing,only:sorted_sparse
  use sklearn_multioutput,only:regressor_chain,classifier_chain
  use sklearn_linear_model,only:linear_regression,ridge
  use sklearn_sgd,only:sgd_classifier
  use sklearn_naive_bayes,only:multinomial_nb,gaussian_nb
  use sklearn_model_selection,only:index_split
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(regressor_chain)::reg,saved
  type(classifier_chain)::clf,clf_saved
  type(linear_regression)::ols
  type(ridge)::rr
  type(sgd_classifier)::base,head
  type(multinomial_nb)::mn
  type(gaussian_nb)::unsupported
  type(csr_matrix)::x,raw,canonical,q
  character(40)::scenario
  type(index_split)::folds(2)
  real(dp)::a(12,1),y(12,2),weights(12),data(36)
  real(dp),allocatable::prediction(:,:),probability(:,:),decision(:,:),first_probability(:,:)
  integer::cy(12,2),i,ptr(13),indices(36)
  integer,allocatable::labels(:,:),template(:),first_labels(:)
  a(:,1)=[(real(i-6,dp),i=1,12)]
  y(:,1)=2*a(:,1)+1;y(:,2)=-3*a(:,1)+4
  cy(:,1)=[0,0,0,0,0,0,1,1,1,1,1,1]
  cy(:,2)=[0,0,0,1,1,1,1,1,1,0,0,0]
  weights=[(real(mod(i,5),dp)/3,i=1,12)]
  x=csr_from_dense(a)
  do i=1,12
    ptr(i)=3*i-2;indices(3*i-2:3*i)=1
    data(3*i-2:3*i)=[.25_dp*a(i,1),.75_dp*a(i,1),0._dp]
  end do
  ptr(13)=37;raw=csr_from_arrays(12,1,ptr,indices,data);canonical=sorted_sparse(raw,.true.)
  call get_command_argument(1,scenario)
  select case(trim(scenario))
  case('unfitted')
    prediction=reg%predict(raw)
  case('nan')
    raw%data(1)=ieee_value(0._dp,ieee_quiet_nan);call reg%fit(raw,y,ols)
  case('targets')
    call reg%fit(raw,y(:11,:),ols)
  case('features')
    call reg%fit(raw,y,ols);q=raw;q%n_cols=2;prediction=reg%predict(q)
  case('order')
    reg%order=[1,1];call reg%fit(raw,y,ols)
  case('cv')
    reg%cv=1;call reg%fit(raw,y,ols)
  case('response')
    clf%chain_method='decision_function';call clf%fit(raw,cy,mn)
  case('unsupported')
    call clf%fit(raw,cy,unsupported)
  end select
  call require(len_trim(scenario)==0,'CSR chain guard was not reached')
  call ols%fit(x,0*y(:,1));reg%order=[2,1]
  call reg%fit(raw,y,ols,weights);prediction=reg%predict(raw)
  call require(maxval(abs(prediction-y))<1.e-10_dp,'CSR chain restores target order')
  call require(all(ols%coef_==0),'CSR chain preserves pretrained prototype')
  call require(all(reg%order_==[2,1]),'CSR explicit chain order')
  do i=1,2
    select type(model=>reg%estimators_(i)%estimator_)
    type is(linear_regression)
      call require(size(model%coef_)==i,'CSR augmented head widths')
    end select
  end do
  call require(abs(reg%score(raw,y,weights)-1)<1.e-14_dp,'CSR chain weighted R2')
  saved=reg;rr%alpha=.7_dp;reg%cv=2
  call reg%fit(raw,y,rr,weights);prediction=reg%predict(raw)
  folds(1)%train=[7,8,9,10,11,12];folds(1)%test=[1,2,3,4,5,6]
  folds(2)%train=folds(1)%test;folds(2)%test=folds(1)%train
  reg%cv=0;call reg%fit(raw,y,rr,weights,folds)
  call require(maxval(abs(reg%predict(raw)-prediction))<1.e-13_dp,'CSR explicit and integer KFold agree')
  call require(maxval(abs(saved%predict(raw)-y))<1.e-10_dp,'CSR chain assignment owns fitted state')
  deallocate(reg%order);reg%random_order=.true.;reg%random_state=0
  call reg%fit(raw,y,ols)
  call require(all(reg%order_==[2,1]),'CSR random order follows legacy RNG')
  base%loss='log_loss';base%learning_rate='constant';base%eta0=.02_dp
  base%max_iter=4;base%tol=-1;base%shuffle=.false.
  call base%fit(x,cy(:,1));template=base%predict(x)
  clf%order=[2,1];clf%chain_method='predict_proba'
  call clf%fit(raw,cy,base,weights)
  labels=clf%predict(raw);probability=clf%predict_proba(raw);decision=clf%decision_function(raw)
  head=sgd_classifier();head%loss=base%loss;head%learning_rate=base%learning_rate
  head%eta0=base%eta0;head%max_iter=base%max_iter;head%tol=base%tol;head%shuffle=base%shuffle
  call head%fit(canonical,cy(:,2),weights)
  first_labels=head%predict(canonical);first_probability=head%predict_proba(canonical)
  call require(all(labels(:,2)==first_labels),'CSR classifier first head uses canonical owned storage')
  call require(maxval(abs(probability(:,2)-first_probability(:,2)))<1.e-13_dp,'CSR positive-class response')
  call require(all(base%predict(x)==template),'CSR classifier preserves fitted prototype')
  call require(clf%score(raw,labels,weights)==1,'CSR classifier chain weighted subset score')
  call require(all(shape(decision)==[12,2]),'CSR classifier decision shape')
  clf_saved=clf;clf%cv=3;call clf%fit(raw,cy,base,weights)
  call require(clf%chain_method_=='predict_proba','CSR selected chain response metadata')
  call require(all(clf_saved%predict(raw)==labels),'CSR classifier assignment owns fitted state')
  clf%cv=0;call clf%fit(raw,cy,base,weights,folds)
  call require(all(shape(clf%predict(raw))==[12,2]),'CSR classifier explicit-fold fit')
  call require(all(raw%data==data).and.all(raw%indices==indices).and.all(raw%indptr==ptr), &
    'CSR chain preserves original duplicate input')
  print *,'CSR regressor and classifier chains: PASS'
end program
