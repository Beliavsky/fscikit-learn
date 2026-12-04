program logistic_lbfgs
  use sklearn,only:dp,logistic_regression,csr_from_dense
  implicit none
  type(logistic_regression)::model
  real(dp)::x(48,2)
  integer::y(48),i
  do i=1,48
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i)]
    y(i)=merge(1,0,x(i,1)+x(i,2)>0)
  end do
  model%solver='lbfgs'
  call model%fit(csr_from_dense(x),y)
  print *,'Logistic solver: ',trim(model%solver_used_)
  print *,'Training accuracy: ',model%score(csr_from_dense(x),y)
end program
