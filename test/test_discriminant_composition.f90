program test_discriminant_composition
 use sklearn,only:dp,linear_discriminant_analysis,quadratic_discriminant_analysis,pipeline,standard_scaler,calibrated_classifier_cv,frozen_estimator,select_from_model,rfe,csr_from_dense
 use sklearn_base_dispatch,only:base_supported,base_fitted,base_decision,base_proba,base_weighted,base_classes,train_classifier,labels,probabilities,decisions
 use sklearn_discriminant_analysis,only:lda_classifier_coefficients
 use sklearn_common,only:require
 use sklearn_recursive_bases,only:recursive_train
 implicit none
 class(*),allocatable,target::base
 type(linear_discriminant_analysis)::single,selected
 type(quadratic_discriminant_analysis)::qda
 type(pipeline)::pipe
 type(standard_scaler)::scale
 type(calibrated_classifier_cv)::cal
 type(frozen_estimator)::frozen
 type(select_from_model)::selector
 type(rfe)::eliminate
 real(dp)::x(40,4),w(40)
 real(dp),allocatable::p(:,:),d(:,:),raw(:,:),before(:,:),after(:,:),coef(:,:),importance(:)
 integer::y(40),i,family,solver
 character(32)::mode
 do i=1,40
  y(i)=merge(-7,11,mod(i,2)==0);w(i)=1+mod(i,5)*.2_dp
  x(i,:)=[sin(i*.7_dp)+merge(.4_dp,0._dp,y(i)==11),cos(i*.31_dp),sin(i*.23_dp),cos(i*.53_dp)]
 enddo
 call get_command_argument(1,mode)
 if(mode=='weights')then
  allocate(linear_discriminant_analysis::base);call train_classifier(base,x,y,w);error stop 'discriminant weights accepted'
 else if(mode=='sparse')then
  allocate(quadratic_discriminant_analysis::base);call recursive_train(base,stored=csr_from_dense(x),yi=y);error stop 'discriminant sparse input accepted'
 else if(mode=='qda_importance')then
  allocate(selector%estimator,source=qda);call selector%fit(x,y);importance=selector%feature_importances();error stop 'QDA coefficient importance accepted'
 endif
 do family=1,4
  if(family==4)then
   qda%reg_param=.2_dp;allocate(base,source=qda)
  else
   single=linear_discriminant_analysis()
   select case(family)
   case(1);single%solver='lsqr';single%shrinkage=.15_dp
   case(2);single%solver='svd'
   case(3);single%solver='eigen';single%shrinkage=.15_dp
   end select
   allocate(base,source=single)
  endif
  call require(base_supported(base,.true.).and..not.base_supported(base,.false.),'discriminant classifier tags')
  call require(.not.base_fitted(base).and..not.base_weighted(base),'discriminant fit and weight capabilities')
  call train_classifier(base,x,y);p=probabilities(base,x);d=decisions(base,x)
  call require(base_fitted(base).and.base_proba(base).and.base_decision(base),'fitted discriminant responses')
  call require(all(base_classes(base)==[-7,11]).and.size(d,2)==1,'Source binary margin and classes')
  select type(base)
  class is(quadratic_discriminant_analysis)
   raw=base%decision_function(x);call require(maxval(abs(d-(raw(:,2:2)-raw(:,1:1))))<1.e-11_dp,'Source discriminant binary score difference')
  end select
  call require(maxval(abs(sum(p,dim=2)-1))<1.e-13_dp,'discriminant probabilities sum to one')
  before=p;frozen%estimator=>base
  call require(frozen%bridge_features()==4,'Frozen discriminant input width')
  p=frozen%predict_proba(x);call require(all(before==p),'Frozen discriminant probabilities')
  cal=calibrated_classifier_cv();cal%cv=3;call cal%fit(x,y,base,w);p=cal%predict_proba(x)
  call require(maxval(abs(sum(p,dim=2)-1))<1.e-13_dp,'calibration with unweighted discriminant fitting')
  after=probabilities(base,x);call require(all(before==after),'caller discriminant remains fitted and unchanged')
  pipe=pipeline();allocate(pipe%steps(2));pipe%steps(1)%name='scale';allocate(pipe%steps(1)%model,source=scale)
  pipe%steps(2)%name='clf';allocate(pipe%steps(2)%model,source=base);call pipe%fit(x,y)
  p=pipe%predict_proba(x);d=pipe%decision_function(x)
  call require(size(d,2)==1.and.maxval(abs(sum(p,dim=2)-1))<1.e-13_dp,'Pipeline discriminant response shape')
  deallocate(base)
 enddo
 do solver=1,3
  single=linear_discriminant_analysis()
  select case(solver)
  case(1);single%solver='lsqr'
  case(2);single%solver='svd'
  case(3);single%solver='eigen'
  end select
  call single%fit(x,0*y);p=single%predict_proba(x);d=decisions(single,x)
  call require(size(d,2)==1.and.all(p==1),'single-class LDA fit and responses')
  call require(all(single%predict(x)==0),'single-class LDA labels')
  call single%fit(x,[y(:39),19]);call require(size(single%classes_)==3,'LDA singleton training class')
 enddo
 selected%solver='lsqr';selected%shrinkage=.15_dp;allocate(selector%estimator,source=selected)
 call selector%fit(x,y);importance=selector%feature_importances()
 eliminate%n_features_to_select=2;call eliminate%fit(x,y,selected)
 call require(eliminate%n_features_==2.and.size(importance)==4,'LDA feature selection uses Source coefficients')
 print *,'Discriminant classifier composition: PASS'
end program
