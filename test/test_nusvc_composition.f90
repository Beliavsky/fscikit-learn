program test_nusvc_composition
 use sklearn_common,only:dp,require
 use sklearn_svm,only:nu_svc
 use sklearn_nu_classification,only:reset_nu_svc_fit
 use sklearn_base_dispatch,only:base_supported,base_weighted,base_proba,base_decision,base_fitted,train_classifier,probabilities
 use sklearn_voting,only:voting_classifier,voting_estimator
 use sklearn_calibrated_classifier,only:calibrated_classifier_cv
 use sklearn_multiclass,only:one_vs_rest_classifier,one_vs_one_classifier
 use sklearn_sparse,only:csr_from_dense
 use sklearn_search,only:grid_search_cv,parameter_set,parameter_item,param
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 implicit none
 type(nu_svc)::base,copy
 type(voting_classifier)::vote
 type(voting_estimator)::heads(2)
 type(calibrated_classifier_cv)::calibration
 type(one_vs_rest_classifier)::ovr
 type(one_vs_one_classifier)::ovo
 type(grid_search_cv)::search
 type(parameter_set)::parameters
 real(dp)::x(48,3),w(48)
 real(dp),allocatable::p(:,:),before(:,:),after(:,:)
 integer::y(48),i
 integer,allocatable::prediction(:)
 character(32)::mode
 do i=1,48
  y(i)=4;if(mod(i,3)==0)y(i)=-7
  if(mod(i,3)==2)y(i)=11
  x(i,:)=[sin(real(i,dp)),cos(real(2*i,dp)),real(mod(i,3),dp)];w(i)=1+real(mod(i,2),dp)/10
 end do
 base%nu=.2_dp;base%probability=.true.;base%random_state=17;base%tol=1.e-6_dp
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('prefit_unfitted');calibration%prefit=.true.;call calibration%fit(x,y,base)
 case('invalid_param');parameters%items=[parameter_item('C',param(1._dp))];call set_search_params(base,parameters)
 case('streaming');call ovr%partial_fit(csr_from_dense(x),y,base,classes=[-7,4,11])
 case('ovo_ties_predict');base%decision_function_shape='ovo';base%break_ties=.true.;call base%fit(x,y);prediction=base%predict(x)
 case('soft_no_proba')
  base%probability=.false.;heads(1)%name='nu';allocate(heads(1)%estimator,source=base);vote%voting='soft'
  call vote%fit(x,y,heads(:1));p=vote%predict_proba(x)
 end select
 call require(base_supported(base,.true.).and..not.base_supported(base,.false.),'NuSVC classifier registry')
 call require(base_weighted(base).and.base_proba(base).and.base_decision(base),'NuSVC weighted/probability/margin capabilities')
 call base%fit(x,y,w);before=base%predict_proba(x);copy=base;call reset_search_clone(copy)
 call require(.not.base_fitted(copy).and..not.allocated(copy%probA_),'NuSVC clone drops fitted/calibration state')
 call require(copy%nu==base%nu.and.copy%tol==base%tol.and.copy%probability.and.copy%random_state==17,'NuSVC clone retains controls')
 call train_classifier(copy,x,y,w);p=probabilities(copy,x);call require(maxval(abs(p-before))<1.e-12_dp,'NuSVC shared fit/probability dispatch')
 heads(1)%name='a';heads(2)%name='b';allocate(heads(1)%estimator,source=base);copy=base;copy%nu=.1_dp;allocate(heads(2)%estimator,source=copy)
 vote%voting='soft';vote%weights=[1._dp,2._dp];call vote%fit(x,y,heads,w);p=vote%predict_proba(x)
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'NuSVC soft voting normalized')
 calibration%cv=3;calibration%method='isotonic';call calibration%fit(x,y,base,w);p=calibration%predict_proba(x)
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'NuSVC cross-fitted calibration normalized')
 copy=base;copy%decision_function_shape='ovo';copy%break_ties=.true.;call copy%fit(x,y,w)
 calibration%ensemble=.false.;call calibration%fit(x,y,copy,w);p=calibration%predict_proba(x)
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'NuSVC OVO margins calibrate independently of predict ties')
 call ovr%fit(csr_from_dense(x),y,base,w);p=ovr%predict_proba(csr_from_dense(x))
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'NuSVC sparse OVR probability routing')
 call ovo%fit(x,y,base,w);prediction=ovo%predict(x);call require(size(prediction)==48,'NuSVC dense OVO routing')
 allocate(search%estimator,source=base);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
 search%param_grid(1)%axes(1)%name='nu';search%param_grid(1)%axes(1)%values=[param(.1_dp),param(.2_dp)]
 search%param_grid(1)%axes(2)%name='gamma';search%param_grid(1)%axes(2)%values=[param('scale'),param('auto')]
 search%cv=3;call search%fit(x,y,w);p=search%predict_proba(x)
 call require(size(search%cv_results_%params)==4.and.maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'NuSVC parameter search and refit')
 after=base%predict_proba(x);call require(all(after==before),'NuSVC wrappers preserve fitted caller prototype')
 print *,'NuSVC composition: clone, voting, calibration, multiclass and parameter search: PASS'
end program
