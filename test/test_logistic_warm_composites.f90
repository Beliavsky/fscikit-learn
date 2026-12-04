program test_logistic_warm_composites
  use sklearn,only:dp,logistic_regression,logistic_regression_cv,one_vs_rest_classifier,one_vs_one_classifier,multi_output_classifier, &
    classifier_chain,bagging_classifier,voting_classifier,voting_estimator,stacking_classifier, &
    select_from_model,fixed_threshold_classifier,pipeline
  use sklearn_common,only:require
  use sklearn_validation,only:cross_validate,cross_validation_options,cross_validation_result
  use sklearn_search,only:grid_search_cv,param
  use sklearn_search_adapters,only:set_search_params
  use sklearn_parameter_space,only:parameter_set,parameter_item
  implicit none
  type(logistic_regression)::base,prototype,direct
  type(one_vs_rest_classifier)::ovr
  type(one_vs_one_classifier)::ovo
  type(multi_output_classifier)::multi
  type(classifier_chain)::chain
  type(bagging_classifier)::bag
  type(voting_classifier)::voting
  type(voting_estimator)::bases(1)
  type(stacking_classifier)::stack
  type(select_from_model)::selector
  type(fixed_threshold_classifier)::threshold
  type(pipeline)::inner,outer
  type(cross_validation_options)::options
  type(cross_validation_result)::result
  type(grid_search_cv)::search
  type(logistic_regression_cv)::cv
  type(parameter_set)::parameters
  character(32)::argument
  real(dp)::x(48,3),augmented(48,4)
  real(dp),allocatable::outputs(:),baseline(:),saved(:,:),values(:,:)
  integer::y(48),binary(48),targets(48,2),i,trial
  call get_command_argument(1,argument)
  if(argument=='cv_parameter')then
    parameters%items=[parameter_item('warm_start',param(.true.))]
    call set_search_params(cv,parameters)
    error stop 'unexpected accepted CV warm_start parameter'
  end if
  do i=1,48
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5]
    y(i)=mod(i,3);binary(i)=mod(i,2)
  end do
  augmented(:,:3)=x;augmented(:,4)=.2_dp
  targets(:,1)=binary;targets(:,2)=y
  base%solver='lbfgs';base%warm_start=.true.;base%max_iter=2;base%c=.4_dp
  call base%set_class_weight('balanced')
  do trial=1,2
    prototype=base
    if(trial==2)then
      call prototype%fit(augmented,y);saved=prototype%coef_
    end if
    outputs=[real(dp)::]
    call ovr%fit(x,y,prototype);values=ovr%decision_function(x);call collect(reshape(values,[size(values)]))
    call controls(ovr%estimators_(1)%estimator_)
    call ovo%fit(x,y,prototype);values=ovo%decision_function(x);call collect(reshape(values,[size(values)]))
    call multi%fit(x,targets,prototype);call collect(real(reshape(multi%predict(x),[96]),dp))
    call chain%fit(x,targets,prototype);call collect(real(reshape(chain%predict(x),[96]),dp))
    bag%n_estimators=3;bag%random_state=42;call bag%fit(x,y,prototype)
    values=bag%predict_proba(x);call collect(reshape(values,[size(values)]));call controls(bag%estimators_(1)%estimator)
    bases(1)%name='logistic'
    if(allocated(bases(1)%estimator))deallocate(bases(1)%estimator)
    allocate(bases(1)%estimator,source=prototype)
    call voting%fit(x,y,bases);call collect(real(voting%predict(x),dp));call controls(voting%estimators_(1)%estimator)
    stack%cv=3;call stack%fit(x,y,bases,final_estimator=prototype);call collect(real(stack%predict(x),dp))
    call controls(stack%final_estimator_)
    call selector%fit(x,y,prototype);call collect(real(merge(1,0,selector%get_support()),dp));call controls(selector%estimator_)
    call threshold%fit(x,binary,prototype);call collect(real(threshold%predict(x),dp));call controls(threshold%estimator_)
    options%cv=3;result=cross_validate(prototype,x,y,options);call collect(reshape(result%test_score,[size(result%test_score)]))
    inner=pipeline();outer=pipeline();allocate(inner%steps(1),outer%steps(1))
    inner%steps(1)%name='logistic';allocate(inner%steps(1)%model,source=prototype)
    outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=inner)
    result=cross_validate(outer,x,y,options);call collect(reshape(result%test_score,[size(result%test_score)]))
    search=grid_search_cv();search%cv=3;allocate(search%estimator,source=outer)
    allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
    search%param_grid(1)%axes(1)%name='nested__logistic__C';search%param_grid(1)%axes(1)%values=[param(.4_dp)]
    search%param_grid(1)%axes(2)%name='nested__logistic__warm_start';search%param_grid(1)%axes(2)%values=[param(.true.)]
    call search%fit(x,y);call collect(real(search%predict_class(x),dp))
    if(trial==1)then
      baseline=outputs
    else
      call require(size(outputs)==size(baseline).and.maxval(abs(outputs-baseline))<1.e-13_dp, &
        'warm logistic prototypes are cloned cold across native compositions and search')
      call require(all(prototype%coef_==saved),'wrappers preserve the caller fitted warm prototype')
    end if
  end do
  direct=base;call direct%fit(x,y)
  inner=pipeline();allocate(inner%steps(1));inner%steps(1)%name='logistic';allocate(inner%steps(1)%model,source=direct)
  call inner%fit(x,y);call direct%fit(x,y)
  select type(model=>inner%steps(1)%model)
  type is(logistic_regression)
    call require(all(model%coef_==direct%coef_),'direct Pipeline.fit retains the contained warm estimator state')
  class default
    call require(.false.,'unexpected logistic pipeline child')
  end select
  print *,'Logistic warm clone isolation across compositions and nested search: PASS',size(outputs)
contains
  subroutine collect(array)
    real(dp),intent(in)::array(:)
    outputs=[outputs,array]
  end subroutine
  subroutine controls(model)
    class(*),intent(in)::model
    select type(model)
    type is(logistic_regression)
      call require(model%warm_start.and.model%c==.4_dp.and.model%solver=='lbfgs','logistic clone constructor controls')
      call require(model%class_weight_mode=='balanced','logistic clone class-weight mode')
    class default
      call require(.false.,'unexpected logistic clone type')
    end select
  end subroutine
end program
