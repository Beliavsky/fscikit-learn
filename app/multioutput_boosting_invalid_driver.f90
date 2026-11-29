program multioutput_boosting_invalid_driver
  use sklearn_common, only: dp
  use sklearn_multioutput
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting, only: gradient_boosting_regressor,gradient_boosting_classifier
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(multi_output_regressor) :: reg
  type(multi_output_classifier) :: clf
  type(regressor_chain) :: rchain
  type(classifier_chain) :: cchain
  type(hist_gradient_boosting_regressor) :: hr
  type(hist_gradient_boosting_classifier) :: hc
  type(gradient_boosting_regressor) :: gr
  type(gradient_boosting_classifier) :: gc
  type(multioutput_probability), allocatable :: probs(:)
  real(dp) :: x(24,4),y(24,2),w(24)
  real(dp), allocatable :: prediction(:,:)
  integer :: cy(24,2),i
  character(64) :: mode
  call get_command_argument(1,mode)
  do i=1,24
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp),real(i,dp)/24]
    y(i,:)=[x(i,1)+x(i,2),2*x(i,1)-x(i,2)]
    cy(i,:)=[merge(1,0,x(i,1)>0),merge(1,0,x(i,2)>0)]
  end do
  w=1;hr%max_iter=2;hc%max_iter=2;hr%min_samples_leaf=3;hc%min_samples_leaf=3
  gr%n_estimators=2;gc%n_estimators=2;gr%max_depth=1;gc%max_depth=1
  select case(trim(mode))
  case('hist_reg_partial');call reg%partial_fit(x,y,estimator=hr)
  case('classic_reg_partial');call reg%partial_fit(x,y,estimator=gr)
  case('hist_clf_partial');call clf%partial_fit(x,cy,estimator=hc)
  case('classic_clf_partial');call clf%partial_fit(x,cy,estimator=gc)
  case('hist_rchain_nan')
    x(1,1)=ieee_value(0._dp,ieee_quiet_nan);call rchain%fit(x,y,hr)
  case('hist_cchain_nan')
    x(1,1)=ieee_value(0._dp,ieee_quiet_nan);call cchain%fit(x,cy,hc)
  case('hist_rchain_inf_query')
    call rchain%fit(x,y,hr);x(1,1)=ieee_value(0._dp,ieee_positive_inf);prediction=rchain%predict(x)
  case('hist_cchain_inf_query')
    call cchain%fit(x,cy,hc);x(1,1)=ieee_value(0._dp,ieee_positive_inf);prediction=cchain%predict_proba(x)
  case('classic_reg_nan')
    x(1,1)=ieee_value(0._dp,ieee_quiet_nan);call reg%fit(x,y,gr)
  case('classic_clf_nan')
    x(1,1)=ieee_value(0._dp,ieee_quiet_nan);call clf%fit(x,cy,gc)
  case('reg_target_nan')
    y(1,1)=ieee_value(0._dp,ieee_quiet_nan);call reg%fit(x,y,hr)
  case('hist_reg_weight');call reg%fit(x,y,hr,w(:23))
  case('hist_clf_weight');call clf%fit(x,cy,hc,w(:23))
  case('hist_monotonic_chain')
    hr%monotonic_cst=[1,0,0,-1];call rchain%fit(x,y,hr)
  case('hist_mask_chain')
    hc%categorical_features=[.false.,.false.,.true.,.false.];call cchain%fit(x,cy,hc)
  case('hist_log_chain')
    cchain%chain_method='predict_log_proba';call cchain%fit(x,cy,hc)
  case('hist_cv_probability_missing')
    cy(:,1)=0;cy(1,1)=1;cchain%cv=2;cchain%chain_method='predict_proba';call cchain%fit(x,cy,hc)
  case('hist_cv_decision_missing')
    cy(:,1)=0;cy(1,1)=1;cchain%cv=2;cchain%chain_method='decision_function';call cchain%fit(x,cy,hc)
  case('hist_category_inf')
    hc%categorical_indices=[3];call clf%fit(x,cy,hc)
    x(1,3)=ieee_value(0._dp,ieee_positive_inf);probs=clf%predict_proba(x)
  case('classic_single_class');cy(:,1)=0;call clf%fit(x,cy,gc)
  end select
end program
