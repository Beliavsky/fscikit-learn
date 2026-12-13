program test_frozen_ensemble_selection
 use sklearn,only:dp
 use sklearn_common,only:require
 use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor
 use sklearn_tree,only:decision_tree_regressor
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sequential_selection,only:sequential_feature_selector
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
 implicit none
 type(hist_gradient_boosting_regressor),target::base
 type(decision_tree_regressor),target::tree
 type(frozen_estimator)::frozen
 type(sequential_feature_selector)::selector
 real(dp)::x(36,4),q(36,4),y(36)
 real(dp),allocatable::mapped(:,:),before(:),after(:)
 integer::i,j
 character(32)::mode
 do i=1,36
 do j=1,4;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
 enddo
 y=3*x(:,3)-2*x(:,4);q=x
 call get_command_argument(1,mode)
 if(trim(mode)/='width')then
  do j=1,4
  do i=j+3,36,j+3;x(i,j)=ieee_value(0._dp,ieee_quiet_nan);enddo
  enddo
 endif
 base%max_iter=3;base%min_samples_leaf=3;base%max_leaf_nodes=7;base%random_state=7
 call base%fit(x(:,3:3),y);before=base%predict(x(:,3:3));call frozen%set_params(base)
 if(trim(mode)=='direct_width')then
  before=frozen%predict(x);error stop 'direct frozen query accepted the wrong width'
 endif
 if(trim(mode)=='methods')then
  call require(frozen%bridge_features()==1.and.frozen%bridge_allows_nan(),'frozen histogram feature/tag metadata')
  call require(.not.frozen%has_method('predict_log_proba'),'frozen histogram must not invent log-probability support')
  print *,'frozen ensemble method metadata passed';stop
 endif
 if(trim(mode)=='dynamic_tag')then
  tree%max_depth=4;tree%random_state=7;call tree%fit(q(:,3:3),y);call frozen%set_params(tree)
  selector%cv=3;selector%n_features_to_select=1;allocate(selector%estimator,source=frozen)
  call selector%fit(q,y);tree%criterion='absolute_error';mapped=selector%transform(x)
  error stop 'frozen estimator failed to relay a changed strict tag'
 endif
 selector%cv=3;selector%n_features_to_select=1
 if(trim(mode)=='width')selector%n_features_to_select=2
 allocate(selector%estimator,source=frozen);call selector%fit(x,y);mapped=selector%transform(x)
 after=base%predict(x(:,3:3));call require(all(before==after),'frozen selector must preserve fitted predictions')
 call require(size(mapped,2)==selector%n_features_to_select,'frozen selector output width')
 print *,'frozen ensemble selector passed'
end program
