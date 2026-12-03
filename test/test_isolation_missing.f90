program test_isolation_missing
 use sklearn,only:dp,isolation_forest
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_negative_inf,ieee_is_finite
 implicit none
 type(isolation_forest)::model
 real(dp)::x(6,3),query(2,3),w(6),nan
 real(dp),allocatable::scores(:)
 integer,allocatable::labels(:)
 integer::i
 character(32)::action
 nan=ieee_value(0._dp,ieee_quiet_nan)
 do i=1,6;x(i,:)=real(i-1,dp);end do
 x(1,:)=nan;w=1;query=0;query(1,:)=nan
 model%n_estimators=3;model%random_state=7
 call get_command_argument(1,action)
 if(len_trim(action)>0)then
  select case(trim(action))
  case('empty');call model%fit(x(:0,:))
  case('weights');w(1)=nan;call model%fit(x,w)
  case('weight_shape');call model%fit(x,w(:5))
  case('fraction');model%max_samples_fraction=1.1_dp;call model%fit(x)
  case('contamination');model%contamination=.6_dp;call model%fit(x)
  case('features');model%max_features=4;call model%fit(x)
  case('unfitted');scores=model%score_samples(query)
  case('query_width');call model%fit(x);scores=model%score_samples(query(:,:2))
  case('empty_query');call model%fit(x);scores=model%score_samples(query(:0,:))
  case('warm_features')
   model%max_features=1;call model%fit(x);model%warm_start=.true.;model%n_estimators=5;model%max_features=0
   call model%fit(x);scores=model%score_samples(query)
  case('warm_decrease');call model%fit(x);model%warm_start=.true.;model%n_estimators=2;call model%fit(x)
  case default;error stop 'unknown IsolationForest missing guard'
  end select
  error stop 'IsolationForest missing guard unexpectedly accepted'
 end if
 call model%fit(x)
 call require(all(model%estimators_%node_count_==1),'IsolationForest retains unchecked null missing mask')
 scores=model%score_samples(query)
 call require(all(abs(scores+.5_dp)<1.e-14_dp),'unchecked missing features retain reference path scores')
 x(1,1)=ieee_value(0._dp,ieee_positive_inf);x(1,2)=ieee_value(0._dp,ieee_negative_inf)
 x(1,3)=1.e40_dp;query(2,:)=x(1,:);w(2)=-.1_dp
 labels=model%fit_predict(x,w);scores=model%score_samples(query)
 call require(all(ieee_is_finite(scores)),'infinite/overflowing features and signed weights yield path scores')
 call require(all(labels==model%predict(x)),'missing-feature fit_predict agrees with predict')
 model%warm_start=.true.;model%n_estimators=5;call model%fit(x,w)
 call require(size(model%estimators_)==5,'missing-feature warm growth')
 call model%fit(x,w)
 call require(all(ieee_is_finite(model%score_samples(query))),'no-growth warm scoring')
 print *,'IsolationForest unchecked missing features, infinity conversion, signed weights and warm scoring: PASS'
end program
