program test_ransac_theil
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:theil_sen_regressor,ransac_regressor,regressor_prediction_rank
 use sklearn_sparse,only:csr_from_dense
 use sklearn_csc,only:csc_from_dense
 use sklearn_search_adapters,only:set_search_params
 use sklearn_parameter_space,only:parameter_set,param
 implicit none
 type(theil_sen_regressor)::base
 type(ransac_regressor)::model
 type(parameter_set)::params
 real(dp)::x(36,3),y(36),before(36),first(36)
 real(dp),allocatable::prediction(:)
 integer::i,j,checked
 do j=1,3
 do i=1,36
  x(i,j)=sin(.31_dp*i*j)
 enddo
 enddo
 y=.7_dp*x(:,1)-.2_dp*x(:,3)+.5_dp;y(5::5)=y(5::5)+8
 base%max_subpopulation=7;base%random_state=999
 call base%fit(x,2*y);before=base%predict(x)
 ! Constructor cloning must discard inherited storage not touched by a new fit.
 base%coef_matrix_=reshape([1._dp,2._dp,3._dp],[1,3]);base%singular_=[1._dp]
 base%random_state=-17
 allocate(model%base_estimator,source=base);call model%set_min_samples(8)
 allocate(params%items(1));params%items(1)%name='estimator__tol';params%items(1)%value=param(1.e-6_dp)
 call set_search_params(model,params)
 model%residual_threshold=.3_dp;model%max_trials=40;model%random_state=42
 model%is_estimator_valid=>valid;checked=0
 call model%fit(x,y);first=model%predict(x)
 call require(checked>0.and.count(model%inlier_mask_)>=25,'TheilSen direct RANSAC consensus')
 call require(regressor_prediction_rank(model)==1,'TheilSen RANSAC has vector response')
 prediction=model%predict(csr_from_dense(x));call require(maxval(abs(prediction-first))<1.e-13_dp,'RANSAC TheilSen CSR query')
 prediction=model%predict(csc_from_dense(x));call require(maxval(abs(prediction-first))<1.e-13_dp,'RANSAC TheilSen CSC query')
 select type(prototype=>model%base_estimator)
 type is(theil_sen_regressor)
  call require(all(prototype%predict(x)==before),'RANSAC does not refit TheilSen prototype')
  prototype%random_state=123
 end select
 call model%fit(x,y);call require(all(model%predict(x)==first),'RANSAC overrides TheilSen constructor seed with shared stream')
 select type(fitted=>model%base_estimator_)
 type is(theil_sen_regressor)
  call require(fitted%tol==1.e-6_dp.and.fitted%max_subpopulation==7,'TheilSen RANSAC clone preserves constructor controls')
 class default;call require(.false.,'RANSAC preserves fitted TheilSen dynamic type')
 end select
 print *,'Direct TheilSen RANSAC shared streams and cloning: PASS'
contains
 logical function valid(candidate,values,target)result(ok)
  class(*),intent(in)::candidate
  real(dp),intent(in)::values(:,:),target(:,:)
  checked=checked+1;ok=.false.
  select type(candidate)
  type is(theil_sen_regressor)
   call require(.not.allocated(candidate%coef_matrix_).and..not.allocated(candidate%singular_),'TheilSen constructor clone clears inherited fit')
   ok=allocated(candidate%coef_).and.allocated(candidate%subsets_)
  end select
 end function
end program
