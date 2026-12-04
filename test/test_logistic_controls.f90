program test_logistic_controls
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:logistic_regression,logistic_regression_cv
  use sklearn_class_weight,only:class_weight_map
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(logistic_regression)::model,binary,reference
  type(logistic_regression_cv)::cv
  type(class_weight_map)::mapping
  real(dp)::x(45,3),weight(45),heads(45,3)
  real(dp),allocatable::prob(:,:),other(:,:)
  integer::y(45),target(45),labels(3),i,j
  labels=[-7,4,19]
  do i=1,45
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,4),dp)]
    j=1;if(i>20)j=2
    if(i>35)j=3
    y(i)=labels(j);weight(i)=.2_dp+.05_dp*i
  end do
  model%solver='lbfgs';model%multi_class='ovr';model%tol=1.e-10_dp;model%c=.7_dp
  call model%set_class_weight('balanced');call model%fit(x,y,weight)
  call require(size(model%n_iter_per_class_)==3.and.all(model%converged_per_class_),'OvR reports every independent fit')
  call require(model%n_iter_==maxval(model%n_iter_per_class_),'OvR scalar iteration summary')
  binary%solver='lbfgs';binary%tol=model%tol;binary%c=model%c
  call binary%set_class_weight('balanced')
  do j=1,3
    target=merge(1,0,y==labels(j));call binary%fit(x,target,weight)
    call require(maxval(abs(binary%coef_(1,:)-model%coef_(j,:)))<1.e-8_dp,'balanced OvR equals separately balanced binary fit')
    other=binary%predict_proba(x);heads(:,j)=other(:,2)
  end do
  do i=1,45
    heads(i,:)=heads(i,:)/sum(heads(i,:))
  end do
  prob=model%predict_proba(csr_from_dense(x))
  call require(maxval(abs(prob-heads))<1.e-9_dp,'OvR probability normalization')
  target=merge(1,0,y==labels(1));call model%set_class_weight('none');model%multi_class='multinomial'
  call model%fit(x,target,weight)
  call binary%set_class_weight('none');binary%c=2*model%c;call binary%fit(x,target,weight)
  call require(maxval(abs(2*model%coef_-binary%coef_))<1.e-7_dp,'binary multinomial doubled-logit regularization identity')
  prob=model%predict_proba(x);other=binary%predict_proba(x)
  call require(maxval(abs(prob-other))<1.e-8_dp,'binary multinomial probabilities use both logits')
  call require(size(model%n_iter_per_class_)==1.and.model%multi_class_used_=='multinomial','refit resets old OvR diagnostics')
  mapping%labels=labels;mapping%weights=[.4_dp,1._dp,2._dp]
  call model%set_class_weight(mapping);model%multi_class='auto';call model%fit(csr_from_dense(x),y,weight)
  reference%solver='lbfgs';reference%tol=model%tol;reference%c=model%c
  do i=1,45
    do j=1,3
      if(y(i)==labels(j))weight(i)=weight(i)*mapping%weights(j)
    end do
  end do
  call reference%fit(csr_from_dense(x),y,weight)
  call require(maxval(abs(reference%coef_-model%coef_))<1.e-10_dp,'custom class map equals sample-weight multiplication')
  cv%class_weight_balanced=.true.;cv%class_weight=[.4_dp,1._dp,2._dp]
  call cv%set_class_weight('none')
  call require(.not.cv%class_weight_balanced.and..not.allocated(cv%class_weight),'CV setter replaces legacy choices')
  call cv%set_class_weight(mapping);cv%solver='lbfgs';cv%cs=[.1_dp,1._dp];cv%cv=3
  call cv%fit(x,y)
  call require(all(cv%class_weight_==mapping%weights),'CV typed original-label mapping')
  print *,'Logistic class weighting, OvR, binary multinomial and diagnostics: PASS'
end program
