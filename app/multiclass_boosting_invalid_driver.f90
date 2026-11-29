program multiclass_boosting_invalid_driver
  use sklearn_common, only: dp
  use sklearn_multiclass
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_classifier,hist_gradient_boosting_regressor
  use sklearn_classic_gradient_boosting, only: gradient_boosting_classifier,gradient_boosting_regressor
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(one_vs_rest_classifier) :: ovr
  type(one_vs_one_classifier) :: ovo
  type(output_code_classifier) :: code
  type(hist_gradient_boosting_classifier) :: hc
  type(hist_gradient_boosting_regressor) :: hr
  type(gradient_boosting_classifier) :: gc
  type(gradient_boosting_regressor) :: gr
  real(dp) :: x(24,4),weights(24)
  real(dp), allocatable :: result(:,:)
  integer :: y(24),i
  character(64) :: mode
  call get_command_argument(1,mode)
  do i=1,24
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp),real(i,dp)/24]
    y(i)=mod(i-1,3)
  end do
  weights=1
  hc%max_iter=2;hr%max_iter=2;hc%min_samples_leaf=3;hr%min_samples_leaf=3
  gc%n_estimators=2;gr%n_estimators=2;gc%max_depth=1;gr%max_depth=1
  select case(trim(mode))
  case('hist_ovr_partial');call ovr%partial_fit(x,y,estimator=hc,classes=[0,1,2])
  case('hist_ovo_partial');call ovo%partial_fit(x,y,estimator=hc,classes=[0,1,2])
  case('classic_ovr_partial');call ovr%partial_fit(x,y,estimator=gc,classes=[0,1,2])
  case('classic_ovo_partial');call ovo%partial_fit(x,y,estimator=gc,classes=[0,1,2])
  case('hist_reg_partial');call ovr%partial_fit(x,y,estimator=hr,classes=[0,1,2])
  case('classic_reg_partial');call ovr%partial_fit(x,y,estimator=gr,classes=[0,1,2])
  case('hist_reg_ecoc');call code%fit(x,y,hr)
  case('classic_reg_ecoc');call code%fit(x,y,gr)
  case('hist_reg_proba');call ovr%fit(x,y,hr);result=ovr%predict_proba(x)
  case('hist_reg_decision');call ovr%fit(x,y,hr);result=ovr%decision_function(x)
  case('classic_reg_proba');call ovr%fit(x,y,gr);result=ovr%predict_proba(x)
  case('classic_reg_decision');call ovr%fit(x,y,gr);result=ovr%decision_function(x)
  case('classic_nan_fit')
    x(1,1)=ieee_value(0._dp,ieee_quiet_nan);call ovr%fit(x,y,gc)
  case('classic_inf_predict')
    call ovo%fit(x,y,gc);x(1,1)=ieee_value(0._dp,ieee_positive_inf);result=ovo%decision_function(x)
  case('hist_category_inf_fit')
    hc%categorical_indices=[3];x(1,3)=ieee_value(0._dp,ieee_positive_inf);call ovr%fit(x,y,hc)
  case('hist_category_inf_query')
    hc%categorical_indices=[3];call ovr%fit(x,y,hc)
    x(1,3)=ieee_value(0._dp,ieee_positive_inf);result=ovr%predict_proba(x)
  case('hist_query_columns');call ovr%fit(x,y,hc);result=ovr%predict_proba(x(:,:3))
  case('hist_weight_length');call ovr%fit(x,y,hc,weights(:23))
  case('classic_weight_nan')
    weights(1)=ieee_value(0._dp,ieee_quiet_nan);call code%fit(x,y,gc,weights)
  end select
end program
