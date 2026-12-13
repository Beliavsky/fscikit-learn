program test_target_importance
 use sklearn,only:dp,transformed_target_regressor,select_from_model,rfe,rfecv,ridge,standard_scaler
 use sklearn_common,only:require
 implicit none
 type(transformed_target_regressor)::target
 type(select_from_model)::selector
 type(rfe)::recursive
 type(rfecv)::cv
 type(ridge)::base
 type(standard_scaler)::scale
 real(dp)::x(36,5),y(36)
 real(dp),allocatable::z(:,:)
 integer::i,j
 character(32)::mode
 do i=1,36
 do j=1,5;x(i,j)=sin(real(i*j,dp)*.71_dp)+cos(real(i+j,dp)*.13_dp);enddo
 y(i)=2*x(i,1)-3*x(i,3)
 enddo
 base%alpha=.7_dp;base%solver='lsqr';base%tol=1.e-12_dp
 allocate(target%regressor,source=base);allocate(target%transformer,source=scale)
 selector%importance_getter='regressor_.coef_';z=selector%fit_transform(x,y,target)
 call require(size(z,2)>0.and.selector%n_features_in_==5,'target wrapper model selection')
 recursive%importance_getter='regressor_.coef_';recursive%n_features_to_select=2
 call recursive%fit(x,y,target)
 call require(recursive%score(x,y)>.9_dp,'target wrapper recursive fit')
 call get_command_argument(1,mode)
 if(trim(mode)=='cv')then
  cv%importance_getter='regressor_.coef_';cv%cv=3;call cv%fit(x,y,target)
  call require(cv%score(x,y)>.9_dp,'target wrapper recursive CV')
 endif
 print *,'Target-wrapper importance smoke passed'
end program
