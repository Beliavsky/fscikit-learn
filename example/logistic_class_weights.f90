program logistic_class_weights
  use sklearn,only:dp,logistic_regression,csr_from_dense
  implicit none
  type(logistic_regression)::model
  real(dp)::x(60,2)
  integer::y(60),i
  do i=1,60
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i)]
    y(i)=0;if(i>35)y(i)=1
    if(i>50)y(i)=2
  end do
  model%solver='lbfgs';model%multi_class='ovr'
  call model%set_class_weight('balanced')
  call model%fit(csr_from_dense(x),y)
  print *,'Logistic multiclass mode: ',trim(model%multi_class_used_)
  print *,'Iterations per binary fit: ',model%n_iter_per_class_
end program
