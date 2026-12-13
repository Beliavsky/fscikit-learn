program test_model_selector_pipeline
 use sklearn,only:dp,pipeline,select_from_model,ridge,standard_scaler
 use sklearn_common,only:require
 implicit none
 type(pipeline)::model,inner
 type(select_from_model)::selector
 type(ridge)::base
 type(standard_scaler)::scale
 real(dp)::x(24,3),y(24)
 real(dp),allocatable::z(:,:)
 integer::i
 character(32)::mode
 do i=1,24
 x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)/24];y(i)=2*x(i,1)-3*x(i,3)
 enddo
 scale%with_mean=.false.;base%alpha=.7_dp;base%solver='cholesky'
 allocate(inner%steps(2));inner%steps(1)%name='scale';allocate(inner%steps(1)%model,source=scale)
 inner%steps(2)%name='reg';allocate(inner%steps(2)%model,source=base)
 allocate(model%steps(1));model%steps(1)%name='inner';allocate(model%steps(1)%model,source=inner)
 selector%importance_getter='named_steps.inner.named_steps.reg.coef_'
 call model%fit(x,y)
 call get_command_argument(1,mode)
 if(trim(mode)=='prefit')then
  selector%prefit=.true.;call selector%fit(x(:1,:2),estimator=model);z=selector%transform(x)
 else
  z=selector%fit_transform(x,y,model)
 endif
 call require(size(z,1)==24.and.size(z,2)>0,'Pipeline selector must retain features')
 call require(selector%n_features_in_==3,'Pipeline selector fitted input width')
 print *,'Pipeline selector smoke passed'
end program
