program test_recursive_pipeline
 use sklearn,only:dp,pipeline,rfe,rfecv,ridge,standard_scaler
 use sklearn_common,only:require
 implicit none
 type(pipeline)::model,inner
 type(ridge)::base
 type(standard_scaler)::scale
 class(rfe),allocatable::selector
 real(dp)::x(36,5),y(36)
 real(dp),allocatable::prediction(:)
 integer::i,j
 character(32)::mode
 do i=1,36
 do j=1,5;x(i,j)=sin(real(i*j,dp)*.71_dp)+cos(real(i+j,dp)*.13_dp);enddo
 y(i)=2*x(i,1)-3*x(i,3)
 enddo
 scale%with_mean=.false.;base%alpha=.7_dp;base%solver='lsqr';base%tol=1.e-12_dp
 allocate(inner%steps(2));inner%steps(1)%name='scale';allocate(inner%steps(1)%model,source=scale)
 inner%steps(2)%name='reg';allocate(inner%steps(2)%model,source=base)
 allocate(model%steps(1));model%steps(1)%name='inner';allocate(model%steps(1)%model,source=inner)
 call get_command_argument(1,mode)
 if(trim(mode)=='cv')then
  allocate(rfecv::selector)
  select type(selector)
  type is(rfecv);selector%cv=3
  end select
 else
  allocate(rfe::selector);selector%n_features_to_select=2
 endif
 selector%importance_getter='named_steps.inner.named_steps.reg.coef_'
 call selector%fit(x,y,model)
 prediction=selector%predict(x)
 call require(size(prediction)==36.and.selector%score(x,y)>.9_dp,'Recursive Pipeline fit and score')
 print *,'Recursive Pipeline smoke passed'
end program
