program tall_sparse
 use sklearn,only:dp,logistic_regression,csr_matrix
 use sklearn_common,only:require
 implicit none
 type(csr_matrix)::x
 type(logistic_regression)::model
 integer,parameter::n=100000,p=256
 integer::y(n),i
 x%n_rows=n;x%n_cols=p
 allocate(x%indptr(n+1),x%indices(2*n),x%data(2*n))
 do i=1,n
  x%indptr(i)=2*i-1;x%indices(2*i-1:2*i)=[mod(i,p)+1,mod(i+71,p)+1]
  x%data(2*i-1:2*i)=[sin(.3_dp*i),cos(.7_dp*i)];y(i)=mod(i,3)
 end do
 x%indptr(n+1)=2*n+1
 model%solver='newton-cholesky';model%warm_start=.true.;model%max_iter=30
 call model%fit(x,y);model%c=.3_dp;call model%fit(x,y)
 call require(model%converged_,'tall sparse multinomial warm fit')
 model%multi_class='ovr';call model%fit(x,y)
 call require(model%converged_.and.size(model%n_iter_per_class_)==3,'tall sparse OvR warm fit')
 print *,'Tall CSR logistic Newton-Cholesky:',model%score(x,y)
end program
