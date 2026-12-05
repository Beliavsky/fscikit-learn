program nusvc_probability
 use sklearn,only:nu_svc,dp
 implicit none
 type(nu_svc)::model
 real(dp)::x(6,1),query(3,1)
 real(dp),allocatable::probability(:,:)
 integer::i
 x(:,1)=[-2._dp,-1._dp,0._dp,1._dp,2._dp,3._dp];query(:,1)=[-.5_dp,1._dp,2.5_dp]
 model%probability=.true.;model%random_state=17
 call model%fit(x,[0,0,0,1,1,1]);probability=model%predict_proba(query)
 print *,'NuSVC calibrated probabilities:'
 do i=1,size(query,1)
  print *,query(i,1),probability(i,:)
 end do
end program
