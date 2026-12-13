program test_model_selector_quantile
 use sklearn,only:dp,select_from_model,quantile_regressor
 use sklearn_common,only:require
 implicit none
 type(select_from_model)::model
 type(quantile_regressor)::base
 real(dp)::x(24,3),y(24)
 real(dp),allocatable::z(:,:)
 integer::i
 do i=1,24
 x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)/24];y(i)=2*x(i,1)-3*x(i,3)+.1*cos(real(i*2,dp))
 enddo
 base%alpha=.02_dp
 z=model%fit_transform(x,y,base)
 call require(size(z,1)==24.and.size(z,2)>0,'Quantile selector must retain features')
 print *,'Quantile selector smoke passed'
end program
