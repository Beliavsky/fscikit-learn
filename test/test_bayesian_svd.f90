program test_bayesian_svd
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:bayesian_ridge
 use sklearn_bayesian_svd,only:bayesian_economy_svd
 use,intrinsic::ieee_exceptions
 implicit none
 type(bayesian_ridge)::model
 real(dp)::x(3,7),saved(3,7),y(3),q(7,7),weight(3)
 real(dp),allocatable::s(:),u(:,:),vt(:,:),reconstructed(:,:),std(:)
 logical::modes(size(ieee_all)),after(size(ieee_all)),flags(size(ieee_all)),post(size(ieee_all))
 integer::i
 x=0;q=0
 do i=1,3
  x(i,i)=1
 enddo
 do i=1,7
  q(i,i)=1
 enddo
 saved=x;y=[1._dp,2._dp,-1._dp];weight=[1._dp,.5_dp,2._dp]
 call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
 call bayesian_economy_svd(x,s,u,vt)
 call ieee_get_halting_mode(ieee_all,after);call ieee_get_flag(ieee_all,post)
 call require(all(modes.eqv.after).and.all(flags.eqv.post),'Bayesian SVD preserves IEEE status')
 call require(all(shape(u)==[3,3]).and.all(shape(vt)==[3,7]).and.size(s)==3,'Bayesian SVD economy shapes')
 reconstructed=matmul(u*spread(s,1,3),vt)
 call require(maxval(abs(reconstructed-x))<1.e-14_dp.and.all(x==saved),'Bayesian SVD reconstruction and input preservation')
 model%fit_intercept=.false.;model%compute_score=.true.;model%max_iter=1;model%alpha_init=2;model%lambda_init=.3_dp
 call model%fit(x,reshape(y,[3,1]),weight);std=model%predict_std(q)
 call require(size(model%scores_)==2.and.all(shape(model%sigma_)==[7,7]),'Bayesian public covariance and history')
 call require(all(model%sigma_(4:,:)==0).and.all(model%sigma_(:,4:)==0),'Source thin covariance omits unused null-space directions')
 call require(maxval(abs(std(4:)**2-1/model%alpha_))<1.e-13_dp,'unused feature uncertainty follows Source noise-only convention')
 call require(all(x==saved),'weighted public fitting preserves design')
 print *,'Bayesian economy SVD, posterior covariance and uncertainty: PASS'
end program
