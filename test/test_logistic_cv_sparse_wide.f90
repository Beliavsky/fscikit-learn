program test_logistic_cv_sparse_wide
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_linear_model,only:logistic_regression_cv
  implicit none
  type(csr_matrix)::x
  type(logistic_regression_cv)::model
  integer,parameter::n=512,p=200000
  integer::target(n),i
  x%n_rows=n;x%n_cols=p
  allocate(x%indptr(n+1),x%indices(2*n),x%data(2*n))
  do i=1,n
    target(i)=mod(i,2);x%indptr(i)=2*i-1
    x%indices(2*i-1:2*i)=[p,1];x%data(2*i-1:2*i)=[.1_dp,real(2*target(i)-1,dp)]
  end do
  x%indptr(n+1)=2*n+1
  model%solver='lbfgs';model%cs=[.1_dp,1._dp];model%cv=3;model%tol=1.e-7_dp;model%max_iter=40
  call model%fit(x,target)
  call require(model%converged_.and.model%n_features_in_==p,'wide CSR CV fit and refit')
  call require(all(model%predict(x)==target).and.model%score(x,target)==1,'wide CSR CV prediction/scoring')
  call require(all(shape(model%coefs_paths_)==[1,3,2,p+1]),'wide CSR coefficient path dimensions')
  print *,'Wide CSR logistic CV:',n,p,size(x%data),'PASS'
end program
