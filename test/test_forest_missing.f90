program test_forest_missing
 use sklearn,only:dp,random_forest_classifier,random_forest_regressor,extra_trees_classifier,extra_trees_regressor
 use sklearn_common,only:require
 use sklearn_sparse,only:csr_matrix
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_finite
 implicit none
 type(random_forest_classifier)::classifier
 type(random_forest_regressor)::regressor
 type(extra_trees_classifier)::extra_classifier
 type(extra_trees_regressor)::extra_regressor
 type(csr_matrix)::path
 real(dp)::x(6,1),y(6),w(6),query(1,1),nan,multi_y(6,2)
 real(dp),allocatable::prediction(:),multi_prediction(:,:)
 integer::labels(6),multi_labels(6,2),seeds(3)
 integer,allocatable::answer(:),multi_answer(:,:),leaves(:,:),offsets(:),samples(:,:)
 character(32)::action
 nan=ieee_value(0._dp,ieee_quiet_nan)
 x(:,1)=[0._dp,1._dp,2._dp,3._dp,nan,nan];labels=[0,0,1,1,0,0]
 y=2*real(labels,dp);w=1;query=nan
 classifier%n_estimators=3;regressor%n_estimators=3
 extra_classifier%n_estimators=3;extra_regressor%n_estimators=3
 call get_command_argument(1,action)
 if(len_trim(action)>0)then
  select case(trim(action))
  case('absolute_rf');regressor%criterion='absolute_error';call regressor%fit(x,y)
  case('absolute_extra');extra_regressor%criterion='absolute_error';call extra_regressor%fit(x,y)
  case('infinity');x(1,1)=ieee_value(0._dp,ieee_positive_inf);call classifier%fit(x,labels)
  case('overflow');x(1,1)=1.e40_dp;call regressor%fit(x,y)
  case('target');y(1)=nan;call regressor%fit(x,y)
  case('weights');w(1)=nan;call classifier%fit(x,labels,w)
  case('weight_shape');call regressor%fit(x,y,w(:5))
  case('empty');call classifier%fit(x(:0,:),labels(:0))
  case('oob');call classifier%set_bootstrap(.false.);classifier%oob_score=.true.;call classifier%fit(x,labels)
  case('warm_absolute')
   call regressor%fit(x,y);regressor%warm_start=.true.;regressor%criterion='absolute_error'
   call regressor%fit(x,y)
  case('warm_infinity')
   call classifier%fit(x,labels);classifier%warm_start=.true.;x(1,1)=ieee_value(0._dp,ieee_positive_inf)
   call classifier%fit(x,labels)
  case('warm_overflow')
   call regressor%fit(x,y);regressor%warm_start=.true.;x(1,1)=1.e40_dp;call regressor%fit(x,y)
  case default;error stop 'unknown missing forest guard'
  end select
  error stop 'missing forest guard unexpectedly accepted'
 end if
 call classifier%set_bootstrap(.false.);call classifier%fit(x,labels)
 answer=classifier%predict(query);call require(answer(1)==0,'forest learns missing-left prediction')
 call require(all(classifier%estimators_%node_count_==3),'forest fits full missing-aware component trees')
 seeds=classifier%estimators_%random_state
 classifier%warm_start=.true.;classifier%n_estimators=5;call classifier%fit(x,labels)
 call require(all(classifier%estimators_(:3)%random_state==seeds),'warm forests retain component seeds')
 leaves=classifier%apply(query);path=classifier%decision_path(query,offsets)
 call require(leaves(1,1)==2.and.path%indices(2)==3,'learned apply and NaN-right path retain Source distinction')
 call require(size(offsets)==6.and.path%n_cols==15,'forest concatenates missing-query paths')
 classifier%warm_start=.false.;multi_labels(:,1)=labels;multi_labels(:,2)=labels+2
 call classifier%fit(x,multi_labels);multi_answer=classifier%predict_multi(query)
 call require(all(multi_answer(1,:)==[0,2]),'multioutput forest missing prediction')
 call regressor%set_bootstrap(.false.);call regressor%fit(x,y)
 prediction=regressor%predict(query);call require(prediction(1)==0,'regression forest missing prediction')
 multi_y(:,1)=y;multi_y(:,2)=3*y+1;call regressor%fit(x,multi_y)
 multi_prediction=regressor%predict_multi(query)
 call require(all(multi_prediction(1,:)==[0._dp,1._dp]),'multioutput regression forest missing prediction')
 call extra_classifier%fit(x,labels);call extra_regressor%fit(x,y)
 prediction=extra_regressor%predict(query)
 call require(all(ieee_is_finite(prediction)),'ExtraTrees missing prediction')
 call regressor%set_bootstrap(.true.);regressor%n_estimators=9;regressor%oob_score=.true.
 call regressor%fit(x,y);samples=regressor%estimators_samples()
 call require(all(shape(samples)==[6,9]).and.all(ieee_is_finite(regressor%oob_prediction_)), &
              'bootstrap samples and OOB prediction support missing training values')
 print *,'Forest missing training, scalar/multioutput predictions, warm fits, paths, bootstrap and OOB: PASS'
end program
