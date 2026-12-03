program test_tree_missing
 use sklearn,only:dp,decision_tree_classifier,decision_tree_regressor,extra_tree_classifier,extra_tree_regressor
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan,ieee_is_finite
 implicit none
 type(decision_tree_classifier)::classifier
 type(decision_tree_regressor)::regressor
 type(extra_tree_classifier)::extra_classifier
 type(extra_tree_regressor)::extra_regressor
 real(dp)::x(6,1),y(6),w(6),nan,query(1,1),prediction(1)
 real(dp)::multi_x(9,3),two_y(6,2)
 integer::labels(6),answer(1),multi_labels(9),i
 character(32)::action
 nan=ieee_value(0._dp,ieee_quiet_nan)
 x(:,1)=[0._dp,1._dp,2._dp,3._dp,nan,nan];labels=[0,0,1,1,0,0]
 y=real(labels,dp);w=1;query=nan
 call get_command_argument(1,action)
 if(len_trim(action)>0)then
  select case(trim(action))
  case('absolute');regressor%criterion='absolute_error';call regressor%fit(x,y)
  case('random_absolute')
   regressor%criterion='absolute_error';regressor%random_thresholds=.true.;call regressor%fit(x,y)
  case('extra_absolute');extra_regressor%criterion='absolute_error';call extra_regressor%fit(x,y)
  case('empty');call regressor%fit(x(:0,:),y(:0))
  case('alpha');regressor%ccp_alpha=-1;call regressor%fit(x,y)
  case('multi_target');two_y(:,1)=y;two_y(:,2)=y;two_y(1,2)=nan;call regressor%fit(x,two_y)
  case('infinity');x(1,1)=ieee_value(0._dp,ieee_positive_inf);call regressor%fit(x,y)
  case('overflow');x(1,1)=1.e40_dp;call regressor%fit(x,y)
  case('target');y(1)=nan;call regressor%fit(x,y)
  case('weights');w(1)=nan;call regressor%fit(x,y,w)
  case('weight_shape');call regressor%fit(x,y,w(:5))
  case('poisson');regressor%criterion='poisson';y(1)=-1;call regressor%fit(x,y)
  case default;error stop 'unknown missing tree guard'
  end select
  error stop 'missing tree guard unexpectedly accepted'
 end if
 call classifier%fit(x,labels)
 call require(classifier%nodes_(1)%missing_go_left,'CART learns missing-left routing')
 call require(classifier%nodes_(1)%threshold==1.5_dp,'CART missing-aware threshold')
 answer=classifier%predict(query);call require(answer(1)==0,'classifier missing query')
 call regressor%fit(x,y)
 call require(regressor%nodes_(1)%missing_go_left,'regression learns missing-left routing')
 prediction=regressor%predict(query);call require(prediction(1)==0,'regressor missing query')
 call classifier%fit(x,reshape(labels,[6,1]))
 call regressor%fit(x,reshape(y,[6,1]))
 call require(classifier%nodes_(1)%missing_go_left.and.regressor%nodes_(1)%missing_go_left, &
              'one-column multioutput overloads learn missing routing')
 labels=[0,0,0,0,1,1];call classifier%fit(x,labels)
 call require(.not.ieee_is_finite(classifier%nodes_(1)%threshold),'missing-only separation uses infinity')
 call require(.not.classifier%nodes_(1)%missing_go_left,'missing-only separation sends NaNs right')
 do i=1,9
  multi_x(i,:)=real(i-1,dp);multi_labels(i)=(i-1)/3
 end do
 multi_x(1,:)=nan;classifier%max_depth=2;classifier%random_state=42
 call classifier%fit(multi_x,multi_labels)
 call require(ieee_is_nan(classifier%nodes_(1)%threshold),'pinned missing-mask quirk retains NaN threshold')
 call require(classifier%nodes_(1)%feature==3,'pinned missing-mask feature ordering')
 multi_x(1,:)=0;call classifier%fit(multi_x,multi_labels)
 call require(ieee_is_finite(classifier%nodes_(1)%threshold),'finite refit clears missing threshold')
 call extra_classifier%fit(x,labels)
 call extra_regressor%fit(x,y)
 classifier%random_thresholds=.true.;call classifier%fit(x,labels)
 regressor%random_thresholds=.true.;call regressor%fit(x,y)
 answer=extra_classifier%predict(query);prediction=extra_regressor%predict(query)
 call require(ieee_is_finite(prediction(1)),'randomized missing-value prediction remains finite')
 print *,'CART missing training, routing, infinity split, refits and reference mask behavior: PASS'
end program
