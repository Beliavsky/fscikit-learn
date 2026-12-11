program test_recursive_log_proba
  use sklearn,only:dp,rfe,rfecv,logistic_regression,ridge_classifier,ridge,gaussian_nb, &
    decision_tree_classifier,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,pipeline
  use sklearn_common,only:require
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(rfe)::model,copy
  type(rfecv)::cv
  type(logistic_regression)::lr
  type(ridge_classifier)::rc
  type(ridge)::reg
  type(gaussian_nb)::nb
  type(decision_tree_classifier)::tree
  type(csr_matrix)::a,q
  type(csc_matrix)::c,cq
  type(pipeline)::chain
  real(dp)::x(48,4),z(6,4),yr(48)
  real(dp),allocatable::logs(:,:),prob(:,:),other(:,:)
  integer::i,j,yi(48)
  character(32)::mode
  do i=1,48
    do j=1,4;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  yr=x(:,2)-.6_dp*x(:,4);yi=merge(9,-4,yr>0)
  z=x(:6,:);a=csr_from_dense(x);q=csr_from_dense(z);c=csc_from_csr(a);cq=csc_from_csr(q)
  model%n_features_to_select=2;lr%solver='lbfgs';lr%max_iter=500;lr%tol=1.e-10_dp
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('unfitted');logs=model%predict_log_proba(z);error stop 'unfitted logs accepted'
  case('regression');call model%fit(x,yr,reg);logs=model%predict_log_proba(z);error stop 'regression logs accepted'
  case('unsupported');call model%fit(a,yi,rc);logs=model%predict_log_proba(q);error stop 'ridge logs accepted'
  case('bad_shape');call model%fit(x,yi,lr);logs=model%predict_log_proba(z(:,:3));error stop 'bad width accepted'
  end select
  call model%fit(c,yi,lr);logs=model%predict_log_proba(z);prob=model%predict_proba(z)
  call require(maxval(abs(exp(logs)-prob))<1.e-13_dp,'RFE dense log probabilities')
  other=model%predict_log_proba(q);call require(maxval(abs(logs-other))<1.e-13_dp,'RFE CSR log probabilities')
  other=model%predict_log_proba(cq);call require(maxval(abs(logs-other))<1.e-13_dp,'RFE CSC log probabilities')
  copy=model;call model%fit(x,yi,tree);logs=model%predict_log_proba(z);prob=model%predict_proba(z)
  call require(any(.not.ieee_is_finite(logs)).and.all(exp(logs)==prob),'zero tree probabilities remain negative infinity')
  other=copy%predict_log_proba(q);call require(all(ieee_is_finite(other)),'copied selector retains fitted classifier')
  allocate(cv%estimator,source=lr);cv%cv=3;call cv%fit(a,yi)
  logs=cv%predict_log_proba(cq);prob=cv%predict_proba(z)
  call require(maxval(abs(exp(logs)-prob))<1.e-13_dp,'inherited RFECV log probabilities')
  allocate(chain%steps(1));chain%steps(1)%name='select';allocate(chain%steps(1)%model,source=cv)
  call chain%fit(a,real(yi,dp));logs=chain%predict_log_proba(q)
  select type(tail=>chain%steps(1)%model)
  type is(rfecv);other=tail%predict_log_proba(cq)
  class default;error stop 'RFECV tail type changed'
  end select
  call require(maxval(abs(logs-other))<1.e-13_dp,'Pipeline and direct selector responses agree')
  model=rfe();model%n_features_to_select=4;call model%fit(x,yi,nb)
  z=1.e4_dp;logs=model%predict_log_proba(z);prob=model%predict_proba(z)
  call require(all(ieee_is_finite(logs)).and.minval(logs)<-700,'Gaussian log probabilities retain underflowed classes')
  call require(any(prob==0._dp),'Gaussian probability underflow fixture')
  call require(maxval(abs(exp(logs)-prob))<1.e-13_dp,'Gaussian native log-response delegation')
  print *,'Recursive log probabilities: PASS'
end program
