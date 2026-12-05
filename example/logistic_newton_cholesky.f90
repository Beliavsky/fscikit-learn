program logistic_newton_cholesky_example
  use sklearn, only: dp, logistic_regression, logistic_regression_cv, csr_from_dense
  implicit none
  type(logistic_regression)::model
  type(logistic_regression_cv)::cv
  real(dp)::x(60,3)
  integer::y(60),i
  do i=1,60
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5]
    y(i)=mod(i,3)
  end do
  model%solver='newton-cholesky'
  model%tol=1.e-8_dp
  model%max_iter=100
  call model%fit(csr_from_dense(x),y)
  print *, 'Training accuracy:',model%score(x,y)
  cv%solver='newton-cholesky'
  cv%cs=[.1_dp,1._dp,10._dp]
  cv%cv=3
  cv%max_iter=100
  call cv%fit(x,y)
  print *, 'CV training accuracy:',cv%score(x,y)
end program
