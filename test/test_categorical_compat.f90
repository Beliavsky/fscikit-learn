program test_categorical_compat
 use sklearn_common,only:dp,require
 use sklearn_naive_bayes,only:categorical_nb
 use sklearn_base_dispatch,only:base_supported,base_weighted,base_proba,base_fitted,base_decision
 use sklearn_voting,only:voting_classifier,voting_estimator
 use sklearn_self_training,only:self_training_classifier
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_threshold,only:fixed_threshold_classifier,tuned_threshold_classifier_cv
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 implicit none
 type(categorical_nb)::cat,other,unknown
 type(voting_classifier)::vote
 type(voting_estimator)::bases(2)
 type(self_training_classifier)::self
 type(select_from_model)::selector
 type(fixed_threshold_classifier)::fixed
 type(tuned_threshold_classifier_cv)::tuned
 real(dp)::x(6,2),q(3,2),stream(4,1)
 real(dp),allocatable::prob(:,:),expected(:,:),logs(:,:)
 integer::y(6)=[-3,-3,7,7,7,-3],partial(6),i
 x(1,:)=[-.9_dp,.2_dp];x(2,:)=[.9_dp,1.8_dp];x(3,:)=[1.9_dp,.4_dp]
 x(4,:)=[1.2_dp,1.99_dp];x(5,:)=[2.8_dp,2.2_dp];x(6,:)=[2.1_dp,2.8_dp]
 q(1,:)=[-.8_dp,.99_dp];q(2,:)=[1.7_dp,1.1_dp];q(3,:)=[2.999_dp,2.9_dp]
 call require(base_supported(cat,.true.).and.base_weighted(cat).and.base_proba(cat), &
  'categorical classifier dispatch must advertise fit/probability/weight support')
 call require(.not.base_fitted(cat).and..not.base_decision(cat),'categorical availability before fitting')
 cat%alpha=.4_dp;cat%min_categories=3;other%alpha=1.1_dp;other%min_categories=3
 call cat%fit(x,y);call other%fit(x,y)
 call require(base_fitted(cat),'categorical fit availability')
 call require(all(cat%n_categories_==3).and.all(cat%class_count_==3),'fractional feature casting metadata')
 call require(all(cat%category_count_(1)%values(1,:)==[2._dp,0._dp,1._dp]),'class -3 category counts after truncation')
 call require(all(cat%category_count_(1)%values(2,:)==[0._dp,2._dp,1._dp]),'class 7 category counts after truncation')
 bases(1)%name='first';bases(2)%name='second'
 allocate(bases(1)%estimator,source=cat);allocate(bases(2)%estimator,source=other)
 vote%voting='soft';vote%weights=[.3_dp,.7_dp];call vote%fit(x,y,bases)
 prob=vote%predict_proba(q);expected=.3_dp*cat%predict_proba(q)+.7_dp*other%predict_proba(q)
 call require(maxval(abs(prob-expected))<1.e-14_dp,'categorical soft voting must use independent encoded-class fits')
 call require(all(cat%classes_==[-3,7]).and.all(cat%class_count_==3),'voting mutated its fitted categorical prototype')
 partial=y;partial(3:4)=-1;self%threshold=0
 call self%fit(x,partial,cat);prob=self%predict_proba(q);logs=self%predict_log_proba(q)
 call require(self%n_iter_==1.and.self%termination_condition_=='all_labeled','categorical self-training fit')
 call require(maxval(abs(exp(logs)-prob))<1.e-14_dp,'categorical self-training log probabilities')
 stream(:,1)=[-.9_dp,1.9_dp,4.2_dp,4.8_dp]
 call unknown%partial_fit(stream,[-3,-3,9,9],classes=[-3,7])
 call require(all(unknown%class_count_==[4._dp,0._dp]),'undeclared binary labels must enter the negative class')
 call require(all(unknown%category_count_(1)%values(1,:)==[1._dp,1._dp,0._dp,0._dp,2._dp]), &
  'binary indicator category counts')
 unknown=categorical_nb();call unknown%partial_fit(stream,[-3,7,9,9],classes=[-3,7])
 call require(all(unknown%class_count_==1),'multiclass batches must drop undeclared labels')
 call require(unknown%n_categories_(1)==5.and.sum(unknown%category_count_(1)%values)==2, &
  'dropped labels still determine feature table width')
 unknown=categorical_nb();call unknown%partial_fit(stream,[7,9,11,13],classes=[-3])
 call require(all(unknown%class_count_==4),'one declared class must receive every row')
 selector%importance_getter='callback';selector%importance_func=>importance
 allocate(selector%estimator,source=cat)
 call selector%partial_fit(x(:2,:),y(:2),classes=[-3,7])
 select type(child=>selector%estimator_)
 type is(categorical_nb)
  call require(sum(child%class_count_)==2,'selector must discard fitted prototype counts')
  call require(child%alpha==.4_dp.and.child%min_categories==3,'selector must retain categorical constructor controls')
 end select
 call selector%partial_fit(x(3:4,:),y(3:4))
 select type(child=>selector%estimator_)
 type is(categorical_nb)
  call require(sum(child%class_count_)==4,'selector must retain previous incremental counts')
 end select
 call require(all(cat%class_count_==3),'incremental selector mutated categorical prototype')
 unknown=categorical_nb();unknown%class_prior=[0._dp,0._dp];unknown%min_categories=3
 call fixed%fit(x,y,unknown);partial(:3)=fixed%predict(q);prob=fixed%predict_proba(q)
 call require(all(partial(:3)==-3).and.all(ieee_is_nan(prob)),'fixed threshold must preserve undefined probabilities')
 tuned%cv=3;tuned%n_thresholds=5;tuned%store_cv_results=.true.
 call tuned%fit(x,y,unknown);partial(:3)=tuned%predict(q)
 call require(all(partial(:3)==-3).and.ieee_is_nan(tuned%best_threshold_), &
  'tuned threshold must preserve undefined response grids')
 call require(ieee_is_nan(tuned%best_score_).and.all(ieee_is_nan(tuned%mean_test_score_)), &
  'tuned threshold must preserve undefined interpolated scores')
 print *,'categorical compatibility and classifier dispatch tests passed'
contains
 subroutine importance(base,values,matrix)
  class(*),intent(in)::base
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  integer::k
  matrix=.true.
  select type(base)
  type is(categorical_nb)
   allocate(values(size(base%classes_),base%n_features_in_))
   do k=1,base%n_features_in_;values(:,k)=sum(base%feature_log_prob_(k)%values,dim=2);end do
  end select
 end subroutine
end program
