program reference_target_importance_guards
 use sklearn,only:dp,pipeline,transformed_target_regressor,select_from_model,rfe,ridge,standard_scaler
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(transformed_target_regressor)::target
 type(select_from_model)::model
 type(rfe)::recursive
 type(pipeline)::flow
 type(ridge)::base
 type(standard_scaler)::scale
 real(dp)::x(24,4),y(24)
 real(dp),allocatable::scores(:),z(:,:)
 integer::i,j
 character(32)::mode
 do i=1,24
 do j=1,4;x(i,j)=sin(real(i*j,dp)*.71_dp)+cos(real(i+j,dp)*.3_dp);enddo
 y(i)=2*x(i,1)-x(i,3)
 enddo
 base%solver='lsqr';base%tol=1.e-12_dp
 allocate(target%regressor,source=base);allocate(target%transformer,source=scale)
 model%importance_getter='regressor_.coef_'
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('double_path');model%importance_getter='regressor_.regressor_.coef_'
 case('recursive_double_path')
  recursive%importance_getter='regressor_.regressor_.coef_';recursive%n_features_to_select=2
  call recursive%fit(x,y,target)
 case('bare_path')
  call model%fit(x,y,base);scores=model%feature_importances()
  print *,'unexpected guard acceptance';stop
 case('recursive_bare_path')
  recursive%importance_getter='regressor_.coef_';recursive%n_features_to_select=2
  call recursive%fit(x,y,base)
  print *,'unexpected guard acceptance';stop
 case('auto_model');model%importance_getter='auto'
 case('auto_recursive');recursive%n_features_to_select=2;call recursive%fit(x,y,target)
 case('attribute');model%importance_getter='regressor_.feature_importances_'
 case('empty_path');model%importance_getter='regressor_.'
 case('unfitted');model%prefit=.true.;call model%fit(x,estimator=target)
 case('feature_transform')
  allocate(flow%steps(2));flow%steps(1)%name='target';allocate(flow%steps(1)%model,source=target)
  flow%steps(2)%name='reg';allocate(flow%steps(2)%model,source=base);call flow%fit(x,y)
 end select
 if(trim(mode)=='weights')then
  call model%fit(x,y,target,sample_weight=[1._dp])
 else
  call model%fit(x,y,target)
 endif
 if(trim(mode)=='nan')then
  x(1,1)=ieee_value(0._dp,ieee_quiet_nan);z=model%transform(x)
 else
  scores=model%feature_importances()
 endif
 print *,'unexpected guard acceptance'
end program
