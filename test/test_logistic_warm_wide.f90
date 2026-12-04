program test_logistic_warm_wide
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_linear_model,only:logistic_regression
  implicit none
  type(csr_matrix)::x
  type(logistic_regression)::model
  integer::y(256),i,step
  real(dp)::accuracy
  x%n_rows=size(y);x%n_cols=200000
  allocate(x%indptr(size(y)+1),x%indices(2*size(y)),x%data(2*size(y)))
  do i=1,size(y)
    x%indptr(i)=2*i-1;x%indices(2*i-1:2*i)=[x%n_cols,1]
    x%data(2*i-1:2*i)=[sin(.3_dp*i),cos(.7_dp*i)];y(i)=mod(i,2)
  end do
  x%indptr(size(y)+1)=2*size(y)+1
  model%solver='lbfgs';model%multi_class='multinomial';model%warm_start=.true.;model%max_iter=2
  do step=1,3
    model%c=.2_dp*step;call model%fit(x,y)
    accuracy=model%score(x,y)
    call require(accuracy>=0.and.accuracy<=1.and.size(model%coef_,2)==x%n_cols,'wide warm CSR fit/query')
  end do
  print *,'Wide CSR logistic warm:',accuracy
end program
