program test_logistic_lbfgs_wide
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_linear_model,only:logistic_regression
  implicit none
  type(csr_matrix)::x
  type(logistic_regression)::model
  integer,parameter::n=64,p=200000
  integer::target(n),i
  real(dp),allocatable::prob(:,:)
  x%n_rows=n;x%n_cols=p
  allocate(x%indptr(n+1),x%indices(2*n),x%data(2*n))
  do i=1,n
    target(i)=mod(i,2)
    x%indptr(i)=2*i-1;x%indices(2*i-1:2*i)=[1,p]
    x%data(2*i-1:2*i)=[real(2*target(i)-1,dp),.1_dp]
  end do
  x%indptr(n+1)=2*n+1
  model%solver='lbfgs';model%tol=1.e-7_dp;model%max_iter=30
  call model%fit(x,target)
  call require(model%converged_.and.size(model%coef_,2)==p,'wide CSR logistic L-BFGS fit')
  prob=model%predict_proba(x)
  call require(all(model%predict(x)==target).and.maxval(abs(sum(prob,dim=2)-1))<1.e-14_dp,'wide CSR logistic predictions')
  print *,'Wide CSR logistic:',n,p,size(x%data),'PASS'
end program
