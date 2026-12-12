program test_gp_composition
 use sklearn,only:dp,gaussian_process_classifier,gaussian_process_regressor,pipeline,standard_scaler, &
  calibrated_classifier_cv,frozen_estimator,bagging_classifier,bagging_regressor,sequential_feature_selector,csr_from_dense
 use sklearn_base_dispatch,only:base_supported,base_fitted,base_weighted,base_decision,base_proba, &
  train_classifier,train_regressor,labels,regression,probabilities
 use sklearn_sgd_clone,only:reset_sgd_fit
 use sklearn_common,only:require
 use sklearn_gp_clone,only:clone_gp_parameters
 use sklearn_recursive_bases,only:recursive_train
 implicit none
 type(gaussian_process_classifier),target::gpc
 type(gaussian_process_regressor),target::gpr
 type(gaussian_process_classifier)::c
 type(gaussian_process_regressor)::r
 type(pipeline)::pipe
 type(standard_scaler)::scale
 type(calibrated_classifier_cv)::cal
 type(frozen_estimator)::frozen
 type(bagging_classifier)::bagc
 type(bagging_regressor)::bagr
 type(sequential_feature_selector)::selector
 real(dp)::x(24,3),yr(24),w(24)
 integer::y(24),i
 real(dp),allocatable::p(:,:),before(:,:),pred(:),z(:,:)
 character(32)::mode
 ! Preserve this fixture's optimizer configuration.
 c%optimizer='none'
 gpc%optimizer='none'
 gpr%optimizer='none'
 r%optimizer='none'
 do i=1,24
  y(i)=merge(-7,11,mod(i,2)==0)
  x(i,:)=[sin(i*.7_dp)+merge(.5_dp,0._dp,y(i)==11),cos(i*.31_dp),sin(i*.23_dp)]
  yr(i)=sin(x(i,1))+.2_dp*x(i,2);w(i)=1+.1_dp*mod(i,4)
 enddo
 call get_command_argument(1,mode)
 select case(mode)
 case('weights_c');call train_classifier(gpc,x,y,w);error stop 'GPC weights accepted'
 case('weights_r');call train_regressor(gpr,x,yr,w);error stop 'GPR weights accepted'
 case('sparse');call recursive_train(gpc,stored=csr_from_dense(x),yi=y);error stop 'GPC sparse fit accepted'
 end select
 call require(base_supported(gpc,.true.).and..not.base_supported(gpc,.false.),'GPC classifier registry')
 call require(base_supported(gpr,.false.).and..not.base_supported(gpr,.true.),'GPR regressor registry')
 call require(.not.base_weighted(gpc).and..not.base_weighted(gpr).and..not.base_decision(gpc), &
  'GP sample weight and response capabilities')
 call require(.not.base_fitted(gpc).and..not.base_fitted(gpr),'unfitted GP registry')
 gpc%warm_start=.true.;gpc%max_iter_predict=35;call train_classifier(gpc,x,y)
 call train_regressor(gpr,x,yr);p=probabilities(gpc,x);before=p;pred=regression(gpr,x)
 call require(base_fitted(gpc).and.base_fitted(gpr).and.base_proba(gpc),'fitted GP registry')
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp.and.maxval(abs(pred-yr))<1.e-5_dp,'GP responses')
 c=clone_gp_parameters(gpc);r=clone_gp_parameters(gpr)
 call require(.not.base_fitted(c).and..not.base_fitted(r).and.c%warm_start.and.c%max_iter_predict==35, &
  'GP cloning keeps controls and discards fitted arrays')
 call require(base_fitted(gpc).and.base_fitted(gpr),'GP clone preserves caller fit')
 frozen%estimator=>gpc;p=frozen%predict_proba(x)
 call require(frozen%bridge_features()==3.and.all(p==before),'Frozen GPC features and responses')
 frozen%estimator=>gpr;pred=frozen%predict(x)
 call require(frozen%bridge_features()==3.and.maxval(abs(pred-yr))<1.e-5_dp,'Frozen GPR features and responses')
 cal%cv=3;call cal%fit(x,y,gpc,w);p=cal%predict_proba(x)
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'GPC calibration-only sample weights')
 p=gpc%predict_proba(x);call require(all(p==before),'GP calibration preserves fitted caller')
 pipe=pipeline();allocate(pipe%steps(2));pipe%steps(1)%name='scale';allocate(pipe%steps(1)%model,source=scale)
 pipe%steps(2)%name='gpc';allocate(pipe%steps(2)%model,source=gpc);call pipe%fit(x,y);p=pipe%predict_proba(x)
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'Pipeline GPC responses')
 pipe=pipeline();allocate(pipe%steps(2));pipe%steps(1)%name='scale';allocate(pipe%steps(1)%model,source=scale)
 pipe%steps(2)%name='gpr';allocate(pipe%steps(2)%model,source=gpr);call pipe%fit(x,yr);pred=pipe%predict(x)
 call require(maxval(abs(pred-yr))<1.e-5_dp,'Pipeline GPR responses')
 bagc%n_estimators=3;bagc%random_state=17;call bagc%fit(x,y,gpc);p=bagc%predict_proba(x)
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'Bagging GPC responses')
 bagr%n_estimators=3;bagr%random_state=17;call bagr%fit(x,yr,gpr);pred=bagr%predict(x)
 call require(size(pred)==24,'Bagging GPR responses')
 selector%n_features_to_select=1;selector%cv=3;call selector%fit(x,y,gpc)
 call require(count(selector%get_support())==1,'GPC sequential feature selection')
 call selector%fit(x,yr,gpr);call require(count(selector%get_support())==1,'GPR sequential feature selection')
 call reset_sgd_fit(gpc);call reset_sgd_fit(gpr)
 call require(.not.base_fitted(gpc).and..not.base_fitted(gpr),'composition clone hook resets GP state')
 print *,'Gaussian-process compositions: PASS'
end program
