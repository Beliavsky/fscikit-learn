program nusvc_composition
 use sklearn,only:dp,nu_svc,voting_classifier,voting_estimator,calibrated_classifier_cv
 implicit none
 type(nu_svc)::base
 type(voting_classifier)::vote
 type(voting_estimator)::heads(1)
 type(calibrated_classifier_cv)::calibration
 real(dp)::x(12,1)
 real(dp),allocatable::p(:,:)
 integer::i
 x(:,1)=[(real(i,dp)/4,i=1,12)];base%nu=.2_dp;base%probability=.true.;base%random_state=17
 heads(1)%name='nu';allocate(heads(1)%estimator,source=base);vote%voting='soft'
 call vote%fit(x,[0,0,0,0,0,0,1,1,1,1,1,1],heads);p=vote%predict_proba(x)
 print *,'NuSVC voting probability:',p(1,:)
 calibration%cv=3;calibration%method='isotonic';call calibration%fit(x,[0,0,0,0,0,0,1,1,1,1,1,1],base)
 p=calibration%predict_proba(x);print *,'NuSVC calibrated probability:',p(1,:)
end program
