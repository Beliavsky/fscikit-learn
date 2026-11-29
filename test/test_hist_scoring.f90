program test_hist_scoring
  use sklearn_common, only: dp,require
  use sklearn_hist_gradient_boosting
  implicit none
  type(hist_gradient_boosting_regressor) :: reg
  type(hist_gradient_boosting_classifier) :: clf
  real(dp) :: x(4,1),y(4),w(4)
  real(dp), allocatable :: big(:,:),target(:)
  integer :: labels(4),i
  x=0;y=[0._dp,0._dp,0._dp,4._dp];w=[1._dp,1._dp,1._dp,3._dp]
  reg%early_stopping=.true.;reg%validation_fraction=0;reg%scoring='neg_mean_squared_error'
  reg%max_iter=6;reg%n_iter_no_change=2;reg%tol=0
  call reg%fit(x,y)
  call require(reg%n_iter_==2.and.size(reg%train_score_)==3,'constant regressor score stopping')
  call require(all(abs(reg%train_score_+3)<1e-14_dp),'negative MSE baseline and tree scores')
  call require(abs(reg%score(x,y,w)+.25_dp)<1e-14_dp,'weighted public regression score')
  call reg%fit(x,y,w)
  call require(all(abs(reg%train_score_+4)<1e-14_dp),'weighted negative MSE scores')
  labels=[0,0,0,1]
  clf%early_stopping=.true.;clf%validation_fraction=0;clf%scoring='accuracy'
  clf%max_iter=6;clf%n_iter_no_change=2;clf%tol=0
  call clf%fit(x,labels)
  call require(clf%n_iter_==2.and.all(clf%train_score_==.75_dp),'classification accuracy stopping')
  call require(clf%score(x,labels,w)==.5_dp,'weighted public classification score')
  clf%scoring='balanced_accuracy';call clf%fit(x,labels)
  call require(all(clf%train_score_==.5_dp),'balanced accuracy baseline and tree scores')
  clf%scoring='roc_auc';call clf%fit(x,labels)
  call require(all(clf%train_score_==.5_dp),'raw-margin AUC baseline and tree scores')
  reg%early_stopping_mode='auto';reg%scoring='default'
  call reg%fit(x,y)
  call require(.not.reg%do_early_stopping_.and.size(reg%train_score_)==0,'auto ignores explicit true on small data')
  call require(reg%n_iter_==6,'auto small data fits all iterations')
  allocate(big(10001,1),target(10001));big=0
  target=real([(mod(i,2),i=1,10001)],dp)
  call reg%fit(big(:10000,:),target(:10000))
  call require(.not.reg%do_early_stopping_,'auto boundary excludes 10000 rows')
  call reg%fit(big,target)
  call require(reg%do_early_stopping_.and.reg%n_iter_==2,'auto boundary includes 10001 rows')
  call require(size(reg%train_score_)==3,'auto named scorer history')
  print *,'histogram scoring tests passed'
end program
