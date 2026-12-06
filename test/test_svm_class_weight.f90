program test_svm_class_weight
 use sklearn,only:dp,svc,nu_svc,csr_matrix,csr_from_dense,class_weight_map
 use sklearn_common,only:require
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_search,only:grid_search_cv,parameter_set,parameter_item,param
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_calibrated_classifier,only:calibrated_classifier_cv
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan,ieee_is_finite
 implicit none
 type(svc)::c,legacy,copy
 type(nu_svc)::nu,ncopy
 type(class_weight_map)::mapping,bad
 type(parameter_set)::parameters
 type(grid_search_cv)::search
 type(one_vs_rest_classifier)::ovr
 type(calibrated_classifier_cv)::calibration
 type(csr_matrix)::wide,wq
 real(dp)::x(36,3),q(7,3),w(36)
 real(dp),allocatable::before(:,:),after(:,:),wanted(:,:)
 integer::y(36),pattern(6),i,family
 character(32)::mode
 pattern=[11,-7,-7,-7,4,4]
 do i=1,36
  y(i)=pattern(mod(i-1,6)+1)
  x(i,:)=[real(y(i),dp)/7,sin(real(i,dp)),cos(real(i,dp))]
 end do
 q=x([2,5,9,13,18,24,31],:)+.03_dp;w=1;w(1)=0
 mapping%labels=[11,-7,4];mapping%weights=[2._dp,.7_dp,1.3_dp]
 c%gamma=.4_dp;c%tol=1.e-6_dp;c%probability=.true.;c%random_state=17
 nu%gamma=.4_dp;nu%nu=.2_dp;nu%tol=1.e-6_dp;nu%probability=.true.;nu%random_state=17
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('invalid_svc_mode');call c%set_class_weight('custom')
 case('invalid_nu_mode');call nu%set_class_weight('bad')
 case('malformed');bad%labels=[-7];call c%set_class_weight(bad);call c%fit(x,y)
 case('duplicate');bad%labels=[-7,-7];bad%weights=[1._dp,2._dp];call c%set_class_weight(bad);call c%fit(x,y)
 case('unknown');bad%labels=[99];bad%weights=[2._dp];call nu%set_class_weight(bad);call nu%fit(x,y)
 case('mixed_unknown');bad%labels=[-7,99];bad%weights=[2._dp,3._dp];call c%set_class_weight(bad);call c%fit(x,y)
 case('legacy_conflict');call c%set_class_weight(mapping);call c%fit(x,y,class_weight=[1._dp,1._dp,1._dp])
 case('nonfinite_model')
  bad%labels=[-7,4,11];bad%weights=[0._dp,1._dp,1._dp];call c%set_class_weight(bad);call c%fit(x,y)
 end select
 legacy=c;legacy%class_weight_balanced=.true.
 call c%set_class_weight('balanced');call c%fit(x,y,w);call legacy%fit(x,y,w)
 call require(maxval(abs(c%class_weight_-[2._dp/3,1._dp,2._dp]))<1.e-14_dp,'balanced uses full unweighted label counts')
 before=c%predict_proba(q);wanted=legacy%predict_proba(q)
 call require(all(before==wanted),'persistent balanced and legacy balanced controls agree')
 legacy%class_weight_balanced=.false.
 call c%set_class_weight(mapping);call c%fit(x,y,w)
 call legacy%fit(x,y,w,class_weight=[.7_dp,1.3_dp,2._dp])
 before=c%predict_proba(q);wanted=legacy%predict_proba(q)
 call require(all(before==wanted),'persistent label map agrees with legacy positive vector')
 call require(all(c%class_weight_==[.7_dp,1.3_dp,2._dp]),'fitted class weights align sorted labels')
 copy=c;call reset_search_clone(copy)
 call require(.not.allocated(copy%classes_).and..not.allocated(copy%models_).and..not.allocated(copy%class_weight_),'SVC clone drops fitted state')
 call require(copy%class_weight_mode=='custom'.and.all(copy%class_weights%labels==mapping%labels),'SVC clone retains weight map')
 call copy%fit(csr_from_dense(x),y,w);after=copy%predict_proba(csr_from_dense(q))
 call require(maxval(abs(after-before))<3.e-8_dp,'constructor clone and CSR refit preserve weights')
 copy%class_weights%weights(1)=9
 call require(c%class_weights%weights(1)==2,'SVC clone owns weight-map storage')
 parameters%items=[parameter_item('class_weight',param('balanced'))];call set_search_params(copy,parameters)
 call require(copy%class_weight_mode=='balanced'.and..not.allocated(copy%class_weights%labels),'search balanced clears custom map')
 parameters%items=[parameter_item('class_weight',param())];call set_search_params(copy,parameters)
 call require(copy%class_weight_mode=='none','search None restores uniform mode')
 call nu%fit(x,y,w);before=nu%predict_proba(q)
 bad%labels=[-7,4,11];bad%weights=[ieee_value(0._dp,ieee_quiet_nan),-2._dp,ieee_value(0._dp,ieee_positive_inf)]
 call nu%set_class_weight(bad);call nu%fit(x,y,w);after=nu%predict_proba(q)
 call require(all(before==after),'NuSVC ignores class weights in optimization and probability folds')
 call require(ieee_is_nan(nu%class_weight_(1)).and.nu%class_weight_(2)==-2.and..not.ieee_is_finite(nu%class_weight_(3)),'NuSVC retains Source nonfinite metadata')
 ncopy=nu;call reset_search_clone(ncopy)
 call require(.not.allocated(ncopy%class_weight_).and.ncopy%class_weight_mode=='custom','NuSVC clone preserves configuration only')
 call require(ieee_is_nan(ncopy%class_weights%weights(1)),'NuSVC clone preserves IEEE map values')
 call c%set_class_weight('balanced');call nu%set_class_weight('balanced')
 call ovr%fit(csr_from_dense(x),y,c,w);after=ovr%predict_proba(csr_from_dense(q))
 call require(maxval(abs(sum(after,dim=2)-1))<1.e-12_dp,'persistent balanced SVC multiclass wrapper')
 calibration%method='isotonic';calibration%cv=3;call calibration%fit(csr_from_dense(x),y,c,w)
 after=calibration%predict_proba(csr_from_dense(q))
 call require(maxval(abs(sum(after,dim=2)-1))<1.e-12_dp,'persistent class weights through calibration clones')
 do family=0,1
  search=grid_search_cv()
  if(family==0)allocate(search%estimator,source=c)
  if(family==1)allocate(search%estimator,source=nu)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='class_weight';search%param_grid(1)%axes(1)%values=[param(),param('balanced')]
  search%cv=3;call search%fit(x,y,w);after=search%predict_proba(q)
  call require(size(search%cv_results_%params)==2.and.maxval(abs(sum(after,dim=2)-1))<1.e-12_dp,'class-weight search and refit')
 end do
 bad%labels=[-7,4,11];bad%weights=spread(0._dp,1,3)
 call c%set_class_weight(bad);call c%fit(csr_from_dense(x),y,w)
 call require(size(c%support_)==0.and.all(c%intercept_==0).and.c%converged_,'Source all-zero class weights yield empty SVC')
 call require(all(c%predict(csr_from_dense(q))==maxval(y)),'empty weighted SVC vote convention')
 bad%weights=-1;call c%set_class_weight(bad);call c%fit(x,y,w)
 call require(size(c%support_)==0.and.all(c%class_weight_==-1),'Source all-negative class weights yield empty SVC')
 wide=csr_from_dense(x);wide%n_cols=50000000;wq=csr_from_dense(q);wq%n_cols=50000000
 call c%set_class_weight(mapping);call c%fit(wide,y,w);after=c%predict_proba(wq)
 call require(c%n_features_in_==50000000.and..not.allocated(c%x_fit_),'wide weighted SVC stays sparse')
 call require(maxval(abs(sum(after,dim=2)-1))<1.e-12_dp,'wide persistent-map probabilities')
 call c%set_class_weight('none')
 call require(.not.allocated(c%class_weights%weights).and..not.c%class_weight_balanced,'uniform setter clears persistent and legacy configuration')
 print *,'Persistent SVC/NuSVC class weights, Source edge states, cloning and search: PASS'
end program
