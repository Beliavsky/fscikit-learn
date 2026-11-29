program hist_scoring_invalid_driver
  use sklearn_common, only: dp
  use sklearn_hist_gradient_boosting
  implicit none
  type(hist_gradient_boosting_regressor) :: reg
  type(hist_gradient_boosting_classifier) :: clf
  real(dp) :: x(9,1),y(9),w(9)
  integer :: labels(9),i
  character(48) :: name
  call get_command_argument(1,name)
  x(:,1)=real([(i,i=1,9)],dp);y=x(:,1);w=1;labels=[0,1,2,0,1,2,0,1,2]
  reg%early_stopping=.true.;reg%validation_fraction=0;reg%max_iter=1
  clf%early_stopping=.true.;clf%validation_fraction=0;clf%max_iter=1
  select case(trim(name))
  case('unknown');reg%scoring='unknown';call reg%fit(x,y)
  case('mode');reg%early_stopping_mode='yes';call reg%fit(x,y)
  case('warm')
    reg%early_stopping=.false.;call reg%fit(x,y)
    reg%early_stopping=.true.;reg%warm_start=.true.;reg%max_iter=2;reg%scoring='r2'
    call reg%fit(x,y)
  case('classification');reg%scoring='neg_log_loss';call reg%fit(x,y)
  case('roc_multiclass');clf%scoring='roc_auc';call clf%fit(x,labels)
  case('log_oneclass');clf%scoring='neg_log_loss';call clf%fit(x,labels*0)
  case('max_weights');reg%scoring='neg_max_error';call reg%fit(x,y,w)
  end select
  error stop 'invalid case unexpectedly returned'
end program
