program test_theil_search
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:theil_sen_regressor
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,reset_search_clone,fit_search_native
 use sklearn_matrix_models,only:matrix_model_set_params
 use sklearn_matrix_regression,only:reset_matrix_regressor_clone
 use sklearn_feature_composition,only:clone_model
 use sklearn_pipeline,only:pipeline
 implicit none
 type(theil_sen_regressor)::model
 type(parameter_set)::params
 type(pipeline)::chain
 class(*),allocatable::fresh
 real(dp)::x(18,2),y(18),weights(18)
 real(dp),allocatable::pred(:)
 integer::i,route
 character(40)::mode
 call get_command_argument(1,mode)
 do i=1,18
  x(i,:)=[real(i,dp)/7,sin(real(i,dp))];y(i)=.7_dp+x(i,1)-2*x(i,2)
 enddo
 y(1)=y(1)+9;weights=1
 allocate(params%items(6))
 params%items(1)%name='fit_intercept';params%items(1)%value=param(.false.)
 params%items(2)%name='n_subsamples';params%items(2)%value=param(4)
 params%items(3)%name='max_subpopulation';params%items(3)%value=param(13)
 params%items(4)%name='max_iter';params%items(4)%value=param(17)
 params%items(5)%name='tol';params%items(5)%value=param(.002_dp)
 params%items(6)%name='random_state';params%items(6)%value=param(42)
 call matrix_model_set_params(model,params)
 call require(.not.model%fit_intercept.and.model%n_subsamples==4.and.model%max_subpopulation==13, &
  'TheilSen typed matrix setter preserves constructor')
 call require(model%max_iter==17.and.model%tol==.002_dp.and.model%random_state==42,'remaining TheilSen parameters')
 do route=1,3
  call model%fit(x,y)
  ! All inherited storage must be removed too, even if left by a previous adapter.
  model%coef_matrix_=reshape([1._dp,2._dp],[1,2]);model%intercepts_=[3._dp];model%singular_=[4._dp]
  model%lsqr_iterations_=[5];model%lsqr_stop_code_=[6];model%matrix_target_=.true.
  model%least_squares_solver_='dirty';model%rank_=99
  select case(route)
  case(1)
   call clone_model(model,fresh)
   select type(m=>fresh)
   type is(theil_sen_regressor);call check_fresh(m)
    if(mode=='unfitted')pred=m%predict(x)
   class default;call require(.false.,'TheilSen clone dynamic type')
   end select
   call require(allocated(model%subsets_).and.model%rank_==99,'clone leaves original learned state untouched')
   deallocate(fresh);call reset_search_clone(model)
  case(2);call reset_search_clone(model)
  case(3);call reset_matrix_regressor_clone(model)
  end select
  call check_fresh(model)
 enddo
 allocate(chain%steps(1));chain%steps(1)%name='model';allocate(chain%steps(1)%model,source=model)
 call chain%fit(x,y);call clone_model(chain,fresh)
 select type(m=>fresh)
 type is(pipeline)
  select type(leaf=>m%steps(1)%model)
  type is(theil_sen_regressor);call check_fresh(leaf)
  class default;call require(.false.,'nested TheilSen clone dynamic type')
  end select
 end select
 deallocate(fresh)
 params%items=params%items(2:2);params%items(1)%value=param()
 call set_search_params(model,params);call require(model%n_subsamples==0,'None resets automatic subset size')
 if(mode=='zero')then
  params%items(1)%value=param(0);call set_search_params(model,params)
 endif
 if(mode=='float_subsamples')then
  params%items(1)%value=param(4._dp);call set_search_params(model,params)
 endif
 if(mode=='unknown')then
  params%items(1)%name='positive';params%items(1)%value=param(.true.);call set_search_params(model,params)
 endif
 if(mode=='weighted')call fit_search_native(model,x,yr=y,sample_weight=weights)
 if(mode=='negative_seed')then
  params%items(1)%name='random_state';params%items(1)%value=param(-1);call set_search_params(model,params)
  call model%fit(x,y)
 endif
 call model%fit(x,y);call require(allocated(model%coef_),'fresh clone can be refitted')
 print *,'TheilSen constructor and clone: PASS'
contains
 subroutine check_fresh(m)
  type(theil_sen_regressor),intent(in)::m
  call require(.not.allocated(m%coef_).and..not.allocated(m%subsets_),'clone clears coefficients and subset samples')
  call require(.not.allocated(m%coef_matrix_).and..not.allocated(m%intercepts_).and..not.allocated(m%singular_), &
   'clone clears inherited real storage')
  call require(.not.allocated(m%lsqr_iterations_).and..not.allocated(m%lsqr_stop_code_),'clone clears inherited integer storage')
  call require(.not.m%matrix_target_.and.m%rank_==0.and.m%least_squares_solver_=='','clone clears inherited state')
  call require(m%n_features_in_==0.and.m%n_targets_==0.and.m%intercept_==0,'clone clears feature and output metadata')
  call require(m%n_subsamples_==0.and.m%n_subpopulation_==0.and.m%n_iter_==0.and.m%breakdown_==0, &
   'clone clears TheilSen fitted metadata')
  call require(.not.m%exhaustive_.and..not.m%converged_,'clone clears TheilSen fitted flags')
  call require(.not.m%fit_intercept.and.m%max_subpopulation==13.and.m%n_subsamples==4, &
   'clone preserves subset constructor')
  call require(m%max_iter==17.and.m%tol==.002_dp.and.m%random_state==42,'clone preserves solver and RNG constructor')
 end subroutine
end program
