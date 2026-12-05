program sparse_svm_gamma
 use sklearn,only:dp,svc,nu_svc,svr,nu_svr,one_class_svm,csr_from_dense
 implicit none
 type(svc)::classifier
 type(nu_svc)::nu_classifier
 type(svr)::regressor
 type(nu_svr)::nu_regressor
 type(one_class_svm)::detector
 real(dp)::x(6,2),y(6)
 x(:,1)=[-2._dp,-1._dp,-.5_dp,.5_dp,1._dp,2._dp];x(:,2)=0;y=x(:,1)
 call classifier%fit(csr_from_dense(x),[0,0,0,1,1,1])
 nu_classifier%nu=.35_dp;call nu_classifier%fit(csr_from_dense(x),[0,0,0,1,1,1])
 call regressor%fit(csr_from_dense(x),y);call nu_regressor%fit(csr_from_dense(x),y);call detector%fit(csr_from_dense(x))
 print *,'Shared sparse SVM gamma:',classifier%gamma_,nu_classifier%gamma_,regressor%gamma_,nu_regressor%gamma_,detector%gamma_
end program
