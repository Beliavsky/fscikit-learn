program test_frozen_importance
 use sklearn,only:dp,ridge,select_from_model,frozen_estimator
 use sklearn_common,only:require
 implicit none
 type(ridge),target::base
 type(frozen_estimator),target::inner
 type(frozen_estimator)::frozen
 type(select_from_model)::selector
 real(dp)::x(24,4),y(24)
 real(dp),allocatable::before(:),after(:),z(:,:)
 integer::i,j
 do j=1,4
 do i=1,24
 x(i,j)=sin(real(i*j,dp)*.31_dp)+cos(real(i+j,dp)*.71_dp)
 enddo
 enddo
 y=2*x(:,1)-3*x(:,3);base%alpha=.7_dp;call base%fit(x,y)
 before=base%predict(x);call inner%set_params(base);call frozen%set_params(inner)
 selector%importance_getter='estimator.coef_';selector%threshold='median'
 call selector%fit(x,-y,frozen);z=selector%transform(x);after=base%predict(x)
 call require(all(before==after),'Frozen selector refitted its base')
 call require(size(z,2)==2.and.selector%n_features_in_==4,'Frozen selector support/width')
 print *,'Frozen importance smoke passed'
end program
