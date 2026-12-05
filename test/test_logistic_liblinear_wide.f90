program test_logistic_liblinear_wide
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_linear_model,only:logistic_regression
  implicit none
  type(csr_matrix)::x
  type(logistic_regression)::model
  integer::y(128),i,mode
  x%n_rows=size(y);x%n_cols=200000
  allocate(x%indptr(size(y)+1),x%indices(2*size(y)),x%data(2*size(y)))
  do i=1,size(y)
    x%indptr(i)=2*i-1;x%indices(2*i-1:2*i)=[x%n_cols,1]
    x%data(2*i-1:2*i)=[sin(.3_dp*i),cos(.7_dp*i)];y(i)=mod(i,3)
  end do
  x%indptr(size(y)+1)=2*size(y)+1
  do mode=1,3
    model%solver='liblinear';model%penalty='l2';if(mode==2)model%penalty='l1'
    model%dual=mode==3;model%random_state=17;model%intercept_scaling=3;model%max_iter=1000
    model%tol=1.e-6_dp;model%warm_start=.true.;call model%fit(x,y)
    call require(model%converged_.and.size(model%coef_,2)==x%n_cols,'wide sparse LIBLINEAR logistic fitting')
    call require(all(model%coef_(:,2:x%n_cols-1)==0),'unused wide features remain zero')
    call model%fit(x,y)
    call require(model%converged_.and.model%score(x,y)>=0,'wide LIBLINEAR cold refit despite warm flag')
  end do
  print *,'Wide CSR logistic LIBLINEAR: PASS'
end program
