program test_logistic_newton_cg_wide
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_linear_model,only:logistic_regression
  implicit none
  type(csr_matrix)::x
  type(logistic_regression)::model
  integer::y(256),i
  x%n_rows=size(y);x%n_cols=200000
  allocate(x%indptr(size(y)+1),x%indices(2*size(y)),x%data(2*size(y)))
  do i=1,size(y)
    x%indptr(i)=2*i-1;x%indices(2*i-1:2*i)=[x%n_cols,1]
    x%data(2*i-1:2*i)=[sin(.3_dp*i),cos(.7_dp*i)];y(i)=mod(i,3)
  end do
  x%indptr(size(y)+1)=2*size(y)+1
  model%solver='newton-cg';model%warm_start=.true.;model%max_iter=10
  call model%fit(x,y);model%c=.3_dp;call model%fit(x,y)
  call require(model%converged_.and.model%score(x,y)>=0,'wide matrix-free sparse Newton-CG warm fitting')
  model%multi_class='ovr';call model%fit(x,y)
  call require(model%converged_.and.size(model%n_iter_per_class_)==3,'wide OvR CG uses sparse weighted-row caches')
  print *,'Wide CSR logistic Newton-CG:',model%score(x,y)
end program
