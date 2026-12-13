program reference_ransac_bases_guards
 use sklearn,only:dp,ransac_regressor,ridge,standard_scaler,frozen_estimator
 use sklearn_search_adapters,only:set_search_params,reset_search_clone
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_common,only:require
 implicit none
 type(ransac_regressor),target::model
 type(ransac_regressor)::legacy
 type(ridge)::reg
 type(standard_scaler)::scale
 type(frozen_estimator)::frozen
 type(parameter_set)::parameters
 real(dp)::x(24,3),y(24),bad_weight(2)
 integer::i,j
 character(32)::mode
 call get_command_argument(1,mode)
 do j=1,3
 do i=1,24
 x(i,j)=sin(i*j*.31_dp)+cos(i*(j+1)*.17_dp)
 enddo
 enddo
 y=2*x(:,1)-1.5*x(:,3)+.5_dp
 reg%solver='lsqr';reg%tol=1.e-12_dp;reg%alpha=.05_dp
 if(mode=='transformer')then
 allocate(model%base_estimator,source=scale)
 else
 allocate(model%base_estimator,source=reg)
 endif
 if(mode/='missing_min')call model%set_min_samples(8)
 model%residual_threshold=.35_dp;model%max_trials=60
 if(mode=='metadata')then
 call legacy%set_min_samples(8);legacy%residual_threshold=.35_dp;call legacy%fit(x,y)
 call require(allocated(legacy%singular_),'RANSAC switch probe did not fit default OLS')
 allocate(legacy%base_estimator,source=reg);call legacy%fit(x,y)
 call require(.not.allocated(legacy%singular_).and.legacy%rank_==0,'configured RANSAC retained stale OLS diagnostics')

 allocate(parameters%items(1));parameters%items(1)%name='estimator__alpha';parameters%items(1)%value=param(.2_dp)
 call set_search_params(model,parameters)
 select type(base=>model%base_estimator)
 type is(ridge);call require(base%alpha==.2_dp,'RANSAC nested parameter was not forwarded')
 end select
 call model%fit(x,y);call frozen%set_params(model)
 call require(frozen%is_fitted().and.frozen%bridge_features()==3,'configured RANSAC frozen fitted metadata')
 call reset_search_clone(model)
 call require(.not.allocated(model%base_estimator_).and..not.allocated(model%inlier_mask_),'search clone retained fitted RANSAC payload')
 call require(allocated(model%base_estimator).and..not.frozen%is_fitted(),'search reset lost constructor or stale frozen fit flag')
 print *,'RANSAC nested parameter and clone metadata passed';stop
 endif
 if(mode=='weight_length')then
 bad_weight=1;call model%fit(x,y,bad_weight)
 else
 call model%fit(x,y)
 endif
 print *,'unexpected guard acceptance'
end program
