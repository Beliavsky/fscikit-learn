program logistic_cv_multiclass
  use sklearn,only:dp,logistic_regression_cv
  implicit none
  type(logistic_regression_cv)::model
  real(dp)::x(72,2)
  integer::y(72),i
  do i=1,72
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i)];y(i)=mod(i,3)
  end do
  model%solver='lbfgs';model%multi_class='ovr';model%cs=[.03_dp,.3_dp,1._dp];model%cv=3
  call model%fit(x,y)
  print *,'C selected per class: ',model%c_
  print *,'Score path dimensions: ',shape(model%score_paths_)
end program
