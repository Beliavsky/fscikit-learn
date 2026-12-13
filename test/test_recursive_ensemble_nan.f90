program test_recursive_ensemble_nan
 use sklearn_common,only:dp,require
 use sklearn_recursive_selection,only:rfe,rfecv
 use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_sparse,only:csr_from_dense
 use sklearn_bagging,only:bagging_regressor,bagging_classifier
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan,ieee_positive_inf
 implicit none
 type(rfe)::selector
 type(rfecv)::cv
 type(hist_gradient_boosting_regressor)::hist
 type(bagging_regressor)::bag
 type(decision_tree_regressor)::tree
 real(dp)::x(48,5),q(48,5),y(48)
 real(dp),allocatable::mapped(:,:),prediction(:)
 integer::i,j
 character(32)::mode
 do i=1,48
 do j=1,5;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
 enddo
 y=3*x(:,4)-2*x(:,5);q=x
 do j=1,5
 do i=j+3,48,j+3;x(i,j)=ieee_value(0._dp,ieee_quiet_nan);enddo
 enddo
 hist%max_iter=3;hist%min_samples_leaf=3;hist%max_leaf_nodes=7
 bag%n_estimators=3;bag%random_state=7
 selector%n_features_to_select=2;selector%importance_getter='callback';selector%importance_function=>importance
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('hgb_sparse');call selector%fit(csr_from_dense(q),y,hist);error stop 'sparse histogram input accepted'
 case('bag_sparse_nan');call selector%fit(csr_from_dense(x),y,bag);error stop 'sparse tree missing values accepted'
 case('bag_inf');q(:,1)=ieee_value(0._dp,ieee_positive_inf);call selector%fit(q,y,bag);error stop 'infinity accepted'
 case('hgb_auto');selector%importance_getter='auto';call selector%fit(q,y,hist);error stop 'histogram auto importance accepted'
 case('bag_auto');selector%importance_getter='auto';call selector%fit(q,y,bag);error stop 'bagging auto importance accepted'
 case('strict_tag')
  tree%criterion='absolute_error';allocate(bag%estimator,source=tree);call selector%fit(q,y,bag)
  mapped=selector%transform(x);error stop 'strict bagging transform accepted missing values'
 case('dynamic_bag_tag')
  allocate(selector%estimator,source=bag);call selector%fit(q,y)
  select type(base=>selector%estimator)
  type is(bagging_regressor);tree%criterion='absolute_error';allocate(base%estimator,source=tree)
  end select
  mapped=selector%transform(x);error stop 'changed bagging criterion accepted missing values'
 end select
 if(trim(mode)=='bagging')then
  bag%warm_start=.true.;call bag%fit(q,y)
  call selector%fit(x,y,bag)
 else
  hist%warm_start=.true.;call hist%fit(q,y)
  call selector%fit(x,y,hist)
 endif
 mapped=selector%transform(x)
 call require(any(ieee_is_nan(mapped)),'ensemble selector preserves allowed missing values')
 prediction=selector%predict(x)
 call require(size(prediction)==48,'ensemble selector predicts with missing features')
 print *,'recursive ensemble missing-value adapters passed'
 contains
 subroutine importance(model,raw)
 class(*),intent(in)::model
 real(dp),allocatable,intent(out)::raw(:,:)
 integer::p,j
 p=0
 select type(model)
 type is(hist_gradient_boosting_regressor);p=model%n_features_in_
 type is(hist_gradient_boosting_classifier);p=model%n_features_in_
 type is(bagging_regressor);p=model%n_features_in_
 type is(bagging_classifier);p=model%n_features_in_
 end select
 allocate(raw(1,p));raw(1,:)=[(real(j,dp),j=1,p)]
 end subroutine
end program
