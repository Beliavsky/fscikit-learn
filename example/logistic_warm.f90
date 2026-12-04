program logistic_warm_example
  use sklearn,only:dp,logistic_regression,csr_from_dense
  implicit none
  type(logistic_regression)::model
  real(dp)::x(60,2)
  integer::y(60),i
  do i=1,60
    x(i,:)=[sin(.2_dp*i),cos(.3_dp*i)];y(i)=merge(1,0,x(i,1)+x(i,2)>0)
  end do
  model%solver='lbfgs';model%warm_start=.true.;model%max_iter=2
  call model%fit(x,y)
  print *,'Warm logistic first iterations:',model%n_iter_
  model%max_iter=200;call model%fit(csr_from_dense(x),y)
  print *,'Warm logistic CSR accuracy:',model%score(csr_from_dense(x),y)
end program
