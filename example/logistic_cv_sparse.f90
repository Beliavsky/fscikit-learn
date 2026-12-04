program logistic_cv_sparse
  use sklearn,only:dp,logistic_regression_cv,csr_from_dense
  implicit none
  type(logistic_regression_cv)::model
  real(dp)::x(72,3)
  integer::y(72),i
  do i=1,72
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),0._dp];y(i)=mod(i,3)
  end do
  model%solver='lbfgs';model%multi_class='ovr';model%cs=[.03_dp,.3_dp,1._dp];model%cv=3
  call model%fit(csr_from_dense(x),y)
  print *,'Sparse CV selected C: ',model%c_
  print *,'Sparse CV accuracy: ',model%score(csr_from_dense(x),y)
end program
