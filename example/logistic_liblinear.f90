program logistic_liblinear_example
  use sklearn,only:dp,logistic_regression,logistic_regression_cv,csr_from_dense
  implicit none
  type(logistic_regression)::model
  type(logistic_regression_cv)::cv
  real(dp)::x(60,3)
  integer::y(60),i
  do i=1,60
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5];y(i)=mod(i,3)
  end do
  model%solver='liblinear';model%penalty='l1';model%random_state=17;model%max_iter=1000
  model%intercept_scaling=3;call model%fit(csr_from_dense(x),y)
  print *,'LIBLINEAR L1 accuracy:',model%score(x,y)
  cv%solver='liblinear';cv%dual=.true.;cv%random_state=17;cv%max_iter=1000
  cv%cs=[.03_dp,.3_dp,1._dp];cv%cv=3;call cv%fit(csr_from_dense(x),y)
  print *,'LIBLINEAR CV accuracy:',cv%score(x,y)
end program
