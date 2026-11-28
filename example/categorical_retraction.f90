program categorical_retraction
  use sklearn_categorical_nb,only:categorical_nb
  use sklearn_common,only:dp,require
  implicit none
  type(categorical_nb)::model,reference
  real(dp)::x(6,2)
  integer::labels(6),j
  x(1,:)=[0._dp,0._dp];x(2,:)=[0._dp,1._dp];x(3,:)=[1._dp,0._dp]
  x(4,:)=[2._dp,2._dp];x(5,:)=[2._dp,1._dp];x(6,:)=[1._dp,2._dp]
  labels=[-3,-3,-3,9,9,9]
  call model%fit(x,labels)
  call model%partial_fit(x(:2,:),labels(:2),sample_weight=[-1._dp,-1._dp])
  call reference%fit(x(3:,:),labels(3:))
  do j=1,2
    call require(all(model%category_count_(j)%values==reference%category_count_(j)%values),'categorical retraction table')
  end do
  call require(maxval(abs(model%predict_proba(x)-reference%predict_proba(x)))<1.e-13_dp,'categorical retraction predictions')
  print *,'Remaining class counts:',model%class_count_
  print *,'Accuracy:',model%score(x,labels)
  print *,'Categorical document retraction: PASS'
end program
