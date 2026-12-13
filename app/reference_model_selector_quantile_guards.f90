program reference_model_selector_quantile_guards
 use sklearn,only:dp,select_from_model,quantile_regressor
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(select_from_model)::model
 type(quantile_regressor)::base
 real(dp)::x(24,4),y(24)
 real(dp),allocatable::importance(:)
 character(32)::mode
 integer::i,j
 do i=1,24
 do j=1,4;x(i,j)=sin(real(i*j,dp)*.71_dp);enddo
 y(i)=2*x(i,1)-x(i,3)
 enddo
 base%alpha=.02_dp
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('multioutput');call model%fit(x,spread(y,2,2),base)
 case('nan');x(1,1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,y,base)
 case('weight_count');call model%fit(x,y,base,sample_weight=[1._dp])
 case('level');base%quantile=0;call model%fit(x,y,base)
 case('prefit');model%prefit=.true.;call model%fit(x,estimator=base)
 end select
 importance=model%feature_importances()
 print *,'unexpected guard acceptance'
end program
