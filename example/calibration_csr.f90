program calibration_csr
 use sklearn,only:dp,svc,calibrated_classifier_cv,csr_from_dense
 implicit none
 type(svc)::base
 type(calibrated_classifier_cv)::model
 real(dp)::x(12,2),q(2,2)
 real(dp),allocatable::probability(:,:)
 integer::y(12),i
 do i=1,12
  y(i)=merge(-7,11,i<=6)
  x(i,:)=[real(i,dp)/12,real(mod(i,3),dp)/10]
 end do
 q(1,:)=[.2_dp,.1_dp];q(2,:)=[.8_dp,.1_dp]
 base%gamma=1;model%cv=3
 call model%fit(csr_from_dense(x),y,base)
 probability=model%predict_proba(csr_from_dense(q))
 print *,'CSR calibrated probability:',probability(1,:)
 print *,'CSR weighted accuracy:',model%score(csr_from_dense(q),[-7,11],[1._dp,2._dp])
end program
