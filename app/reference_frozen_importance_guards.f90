program reference_frozen_importance_guards
 use sklearn,only:dp,ridge,frozen_estimator,select_from_model,pipeline,transformed_target_regressor
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(ridge),target::reg
 type(frozen_estimator)::frozen
 type(select_from_model)::selector
 type(pipeline),target::chain
 type(transformed_target_regressor),target::target_reg
 real(dp)::x(24,5),y(24)
 real(dp),allocatable::z(:,:)
 logical,allocatable::support(:)
 integer::i,j
 character(32)::mode
 call get_command_argument(1,mode)
 do j=1,5
 do i=1,24
 x(i,j)=sin(i*j*.3_dp)+cos(i*(j+1)*.17_dp)
 enddo
 enddo
 y=2*x(:,1)-3*x(:,3)
 if(mode/='unfitted')call reg%fit(x,y)
 call frozen%set_params(reg)
 select case(trim(mode))
 case('auto_path');selector%importance_getter='estimator.auto'
 case('callback_path');selector%importance_getter='estimator.callback'
 case('empty');selector%importance_getter='estimator.'
 case('unknown');selector%importance_getter='unknown'
 case('double_leaf');selector%importance_getter='estimator.estimator.coef_'
 case('bare_path')
  selector%importance_getter='estimator.coef_';call selector%fit(x,y,reg)
  support=selector%get_support();print *,'unexpected acceptance';stop
 case('auto_pipeline','pipeline_auto','pipeline_callback')
  allocate(chain%steps(1));chain%steps(1)%name='reg';allocate(chain%steps(1)%model,source=reg)
  call chain%fit(x,y);call frozen%set_params(chain)
  if(mode=='pipeline_auto')selector%importance_getter='named_steps.reg.auto'
  if(mode=='pipeline_callback')selector%importance_getter='named_steps.reg.callback'
 case('auto_target','target_auto','target_callback')
  allocate(target_reg%regressor,source=reg);call target_reg%fit(x,y);call frozen%set_params(target_reg)
  if(mode=='target_auto')selector%importance_getter='regressor_.auto'
  if(mode=='target_callback')selector%importance_getter='regressor_.callback'
 end select
 call selector%fit(x,y,frozen);support=selector%get_support()
 if(mode=='nan')then
  x(1,1)=ieee_value(0._dp,ieee_quiet_nan);z=selector%transform(x)
 endif
 print *,'unexpected guard acceptance'
end program
