program logistic_newton_cg_example
  use sklearn,only:dp,logistic_regression,logistic_regression_cv,csr_from_dense
  implicit none
  type(logistic_regression)::model
  type(logistic_regression_cv)::cv
  real(dp)::x(60,3)
  integer::y(60),i
  do i=1,60
    x(i,:)=[sin(.2_dp*i),cos(.3_dp*i),sin(.7_dp*i)]
    y(i)=mod(i,3)
  end do
  model%solver='newton-cg';call model%fit(csr_from_dense(x),y)
  print *,'Newton-CG iterations:',model%n_iter_
  cv%solver='newton-cg';cv%cs=[.03_dp,.3_dp,1._dp];cv%cv=3
  call cv%fit(csr_from_dense(x),y)
  print *,'Newton-CG CV accuracy:',cv%score(csr_from_dense(x),y)
end program
