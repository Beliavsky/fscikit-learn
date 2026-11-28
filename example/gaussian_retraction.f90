program gaussian_retraction
  use sklearn_naive_bayes,only:gaussian_nb
  use sklearn_common,only:dp,require
  implicit none
  type(gaussian_nb)::model,reference
  real(dp)::x(8,2)
  integer::labels(8)
  x(1,:)=[-3._dp,-3._dp];x(2,:)=[-2._dp,-1._dp]
  x(3,:)=[-1._dp,-2._dp];x(4,:)=[0._dp,0._dp]
  x(5,:)=[1._dp,1._dp];x(6,:)=[2._dp,3._dp]
  x(7,:)=[3._dp,2._dp];x(8,:)=[4._dp,4._dp]
  labels=[-4,-4,-4,-4,7,7,7,7]
  model%var_smoothing=0;reference%var_smoothing=0
  call model%fit(x,labels)
  call model%partial_fit(x(:2,:),labels(:2),sample_weight=[-1._dp,-1._dp])
  call reference%fit(x(3:,:),labels(3:))
  call require(all(model%class_count_==reference%class_count_),'Gaussian retraction class counts')
  call require(maxval(abs(model%theta_-reference%theta_))<1.e-13_dp,'Gaussian retraction means')
  call require(maxval(abs(model%var_-reference%var_))<1.e-13_dp,'Gaussian retraction variances')
  call require(maxval(abs(model%predict_proba(x)-reference%predict_proba(x)))<1.e-13_dp,'Gaussian retraction predictions')
  print *,'Remaining Gaussian class counts:',model%class_count_
  print *,'Gaussian moment retraction: PASS'
end program
