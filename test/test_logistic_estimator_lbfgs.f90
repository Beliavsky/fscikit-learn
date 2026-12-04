program test_logistic_estimator_lbfgs
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:logistic_regression,logistic_regression_cv
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(logistic_regression)::model,weighted,sparse,unpenalized
  type(logistic_regression_cv)::cv
  real(dp)::x(48,3),weight(48)
  integer::y(48),i
  real(dp),allocatable::prob(:,:),other(:,:)
  do i=1,48
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,4),dp)]
    y(i)=mod(i,3);weight(i)=.2_dp+.1_dp*i
  end do
  model%solver='lbfgs';model%tol=1.e-10_dp;model%max_iter=200
  weighted=model;sparse=model
  call model%fit(x,y)
  call require(model%solver_used_=='lbfgs'.and.model%converged_,'LogisticRegression actual L-BFGS solver')
  weight=1
  call weighted%fit(x,y,weight)
  call require(maxval(abs(weighted%coef_-model%coef_))<1.e-10_dp,'Source logistic weighted/unweighted regularization scaling')
  call sparse%fit(csr_from_dense(x),y)
  call require(maxval(abs(sparse%coef_-model%coef_))<1.e-7_dp,'Source logistic dense/CSR fit')
  prob=model%predict_proba(x);other=sparse%predict_proba(csr_from_dense(x))
  call require(maxval(abs(prob-other))<1.e-8_dp,'Source logistic dense/CSR probabilities')
  call require(abs(model%score(x,y)-sparse%score(csr_from_dense(x),y))<1.e-14_dp,'Source logistic dense/CSR scores')
  call require(maxval(abs(sum(prob,dim=2)-1))<1.e-14_dp,'Source logistic probabilities normalize')
  y=mod([(i,i=1,48)],2)
  call model%fit(x,y)
  call sparse%fit(csr_from_dense(x),y)
  call require(size(model%coef_,1)==1.and.size(model%classes_)==2,'Source binary logistic coefficient layout')
  call require(all(model%predict(x)==sparse%predict(csr_from_dense(x))),'Source binary logistic mixed storage predictions')
  unpenalized%solver='lbfgs';unpenalized%penalty='none';unpenalized%c=.001_dp
  call unpenalized%fit(x,y);weighted=unpenalized;weighted%c=100
  call weighted%fit(x,y)
  call require(maxval(abs(weighted%coef_-unpenalized%coef_))<1.e-10_dp,'unpenalized logistic ignores C')
  cv%solver='lbfgs';cv%cs=[.1_dp,1._dp];cv%cv=3;cv%tol=1.e-9_dp;cv%max_iter=200
  call cv%fit(x,y)
  call require(cv%solver_used_=='lbfgs'.and.all(cv%n_iter_path_>0),'LogisticRegressionCV inherits Source L-BFGS route')
  print *,'LogisticRegression L-BFGS estimator, dense/CSR, penalties and inherited CV: PASS'
end program
