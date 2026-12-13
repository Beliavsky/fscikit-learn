program test_sequential_ensemble_nan
 use sklearn_common,only:dp,require
 use sklearn_sequential_selection,only:sequential_feature_selector
 use sklearn_bagging,only:bagging_regressor
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_linear_model,only:ridge
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_regressor
 use sklearn_tree,only:decision_tree_regressor
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan,ieee_is_finite
 implicit none
 type(sequential_feature_selector)::selector
 type(bagging_regressor)::bag
 type(decision_tree_regressor)::tree
 type(ridge)::reg
 type(csr_matrix)::selected
 type(pipeline)::chain
 type(standard_scaler)::scale
 type(hist_gradient_boosting_regressor)::hist
 real(dp)::x(36,4),q(36,4),y(36)
 real(dp),allocatable::mapped(:,:)
 integer::i,j
 character(32)::mode
 do i=1,36
 do j=1,4;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
 enddo
 y=3*x(:,3)-2*x(:,4);q=x
 selector%n_features_to_select=2;selector%cv=3
 bag%n_estimators=3;bag%random_state=7;tree%max_depth=4;tree%random_state=7
 call get_command_argument(1,mode)
 do j=1,4
 do i=j+3,36,j+3;x(i,j)=ieee_value(0._dp,ieee_quiet_nan);enddo
 enddo
 select case(trim(mode))
 case('strict_fit');allocate(bag%estimator,source=reg);call selector%fit(x,y,bag);error stop 'strict bagging fit accepted NaNs'
 case('sparse_nan');call selector%fit(csr_from_dense(x),y,bag);error stop 'sparse tree fit accepted NaNs'
 case('pipeline_nan')
  allocate(chain%steps(2));chain%steps(1)%name='scale';chain%steps(2)%name='hist'
  allocate(chain%steps(1)%model,source=scale);allocate(chain%steps(2)%model,source=hist)
  call selector%fit(x,y,chain);error stop 'Pipeline tag accepted NaNs'
 case('dynamic_strict','dynamic_allow')
  if(trim(mode)=='dynamic_allow')tree%criterion='absolute_error'
  allocate(selector%estimator,source=tree);call selector%fit(q,y)
  select type(base=>selector%estimator)
  type is(decision_tree_regressor)
   base%criterion='absolute_error'
   if(trim(mode)=='dynamic_allow')base%criterion='squared_error'
  end select
  mapped=selector%transform(x)
  if(trim(mode)=='dynamic_strict')error stop 'mutated strict tag accepted NaNs'
  call require(any(ieee_is_nan(mapped)),'mutated permissive tag preserves NaNs')
  print *,'dynamic sequential tag passed';stop
 case('inverse_nan')
  call selector%fit(q,y,tree);mapped=selector%transform(q);mapped(1,1)=ieee_value(0._dp,ieee_quiet_nan)
  mapped=selector%inverse_transform(mapped);error stop 'dense inverse accepted NaNs'
 case('override')
  allocate(selector%estimator,source=reg);call selector%fit(x,y,tree);mapped=selector%transform(x)
  call require(any(ieee_is_nan(mapped)),'fit-time override supplies its tag')
  print *,'sequential fit-time override tag passed';stop
 end select
 if(trim(mode)=='transform_inf')then
  call selector%fit(q,y,tree)
  q=ieee_value(0._dp,ieee_positive_inf);mapped=selector%transform(q)
  call require(all(.not.ieee_is_finite(mapped)),'permissive transform preserves infinity')
  selected=selector%transform(csr_from_dense(q))
  call require(all(.not.ieee_is_finite(selected%data)),'permissive CSR transform preserves infinity')
 else
  call selector%fit(x,y,bag);mapped=selector%transform(x)
  call require(any(ieee_is_nan(mapped)),'sequential bagging preserves missing values')
 endif
 print *,'sequential ensemble missing-value contracts passed'
end program
