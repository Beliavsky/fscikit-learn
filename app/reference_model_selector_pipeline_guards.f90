program reference_model_selector_pipeline_guards
 use sklearn,only:dp,pipeline,select_from_model,ridge,standard_scaler,pca,csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(pipeline)::prototype
 type(select_from_model)::selector
 type(ridge)::reg
 type(standard_scaler)::scale
 type(pca)::reduction
 real(dp)::x(24,4),y(24)
 real(dp),allocatable::importance(:),z(:,:)
 character(32)::mode
 integer::i,j
 do i=1,24
 do j=1,4;x(i,j)=sin(real(i*j,dp)*.71_dp)+cos(real(i+j,dp)*.3_dp);enddo
 y(i)=2*x(i,1)-x(i,3)
 enddo
 scale%with_mean=.false.;reg%solver='cholesky';reduction%n_components=2
 allocate(prototype%steps(2));prototype%steps(1)%name='scale';allocate(prototype%steps(1)%model,source=scale)
 prototype%steps(2)%name='reg';allocate(prototype%steps(2)%model,source=reg)
 selector%importance_getter='named_steps.reg.coef_'
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('auto');selector%importance_getter='auto'
 case('unknown');selector%importance_getter='named_steps.missing.coef_'
 case('malformed');selector%importance_getter='named_steps.reg'
 case('attribute');selector%importance_getter='named_steps.reg.feature_importances_'
 case('width')
  deallocate(prototype%steps(1)%model);allocate(prototype%steps(1)%model,source=reduction)
 case('prefit')
  selector%prefit=.true.;call selector%fit(x,estimator=prototype)
 end select
 if(trim(mode)=='sparse_solver')then
  call selector%fit(csr_from_dense(x),y,prototype)
 else if(trim(mode)=='weights')then
  call selector%fit(x,y,prototype,sample_weight=[1._dp])
 else if(trim(mode)/='prefit')then
  call selector%fit(x,y,prototype)
 endif
 if(trim(mode)=='nan')then
  x(1,1)=ieee_value(0._dp,ieee_quiet_nan);z=selector%transform(x)
 else if(trim(mode)=='width')then
  z=selector%transform(x)
 else
  importance=selector%feature_importances()
 endif
 print *,'unexpected guard acceptance'
end program
