program reference_model_selector_svm_guards
 use sklearn,only:dp,select_from_model,linear_svc,svc
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(select_from_model)::model
 type(linear_svc)::linear
 type(svc)::kernel
 real(dp)::x(24,4),y(24)
 real(dp),allocatable::importance(:)
 character(32)::mode
 integer::i,j
 do i=1,24
 do j=1,4;x(i,j)=sin(real(i*j,dp)*.71_dp);enddo
 y(i)=real(mod(i,2),dp)
 enddo
 linear%dual='false'
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('rbf')
  call model%fit(x,y,kernel)
 case('multioutput')
  call model%fit(x,spread(y,2,2),linear)
 case('nan')
  x(1,1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,y,linear)
 case('feature_getter')
  model%importance_getter='feature_importances_';call model%fit(x,y,linear)
 case('prefit')
  model%prefit=.true.;call model%fit(x,estimator=linear)
 end select
 importance=model%feature_importances()
 print *,'unexpected guard acceptance'
end program
