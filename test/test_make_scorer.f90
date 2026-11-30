program test_make_scorer
 use sklearn,only:dp,make_scorer,metric_scorer,metric_response,parameter_set,param, &
  ridge,gaussian_nb,linear_svc,cross_validate,cross_validation_options,cross_validation_result, &
  grid_search_cv,search_scorer,mean_squared_error,pipeline,standard_scaler
 use sklearn_common,only:require
 implicit none
 type(metric_scorer)::scorer,copied
 type(parameter_set)::kwargs
 type(ridge)::regressor
 type(gaussian_nb)::classifier
 type(linear_svc)::margin
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(grid_search_cv)::search
 type(pipeline)::composed
 type(standard_scaler)::scaler
 real(dp)::x(24,2),y(24,2),w(24),value
 real(dp),allocatable::prediction(:,:),prob(:,:),decision(:,:)
 integer::i,labels(24)
 do i=1,24
  x(i,:)=[real(i,dp)/10,sin(real(i,dp))]
 end do
 y(:,1)=2+x(:,1)+x(:,2);y(:,2)=x(:,1)-2*x(:,2);w=1;w(:3)=0
 call regressor%fit(x,y)
 allocate(kwargs%items(1));kwargs%items(1)%name='scale';kwargs%items(1)%value=param(2._dp)
 scorer=make_scorer(loss,greater_is_better=.false.,kwargs=kwargs);copied=scorer
 kwargs%items(1)%value=param(9._dp)
 prediction=regressor%predict_matrix(x)
 value=scorer%score(regressor,x,y,w)
 call require(abs(value+2*mean_squared_error(y,prediction,sample_weight=w))<1.e-14_dp,'metric sign weights kwargs ownership')
 options%cv=3;options%return_estimator=.true.;options%return_indices=.true.
 options%metric=copied
 cv=cross_validate(regressor,x,y,options)
 do i=1,3
  value=copied%score(cv%estimators(i)%model,x(cv%indices(i)%test,:),y(cv%indices(i)%test,:))
  call require(abs(value-cv%test_score(i,1))<1.e-14_dp,'matrix CV executes custom metric scorer')
 end do
 options=cross_validation_options();options%cv=3
 allocate(options%scorers(2));options%scorers(1)%name='custom';options%scorers(1)%metric=copied
 options%scorers(2)%name='builtin';options%scorers(2)%scoring='neg_mean_squared_error'
 cv=cross_validate(regressor,x,y,options)
 call require(maxval(abs(cv%test_score(:,1)-2*cv%test_score(:,2)))<1.e-14_dp,'mixed named and custom metric scoring')
 allocate(search%estimator,source=regressor);allocate(search%param_grid(1),search%scorers(1))
 allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='alpha'
 search%param_grid(1)%axes(1)%values=[param(.01_dp),param(10._dp)]
 search%cv=3;search%scorers(1)%metric=copied;search%refit_metric='score'
 call search%fit(x,y)
 call require(search%best_index_==1,'matrix search ranks custom loss with sign reversal')
 allocate(composed%steps(2));composed%steps(1)%name='scale';allocate(composed%steps(1)%model,source=scaler)
 composed%steps(2)%name='model';allocate(composed%steps(2)%model,source=regressor)
 cv=cross_validate(composed,x,y,options)
 call require(maxval(abs(cv%test_score(:,1)-2*cv%test_score(:,2)))<1.e-14_dp,'custom scorer through matrix Pipeline CV')
 labels=mod([(i,i=1,24)],2)*7-3;call classifier%fit(x,labels)
 kwargs%items(1)%name='pos_label';kwargs%items(1)%value=param(-3)
 scorer=make_scorer(response_sum,response_method=[character(32)::'decision_function','predict_proba'],kwargs=kwargs)
 prob=classifier%predict_proba(x)
 call require(abs(scorer%score(classifier,x,labels)-sum(prob(:,1)))<1.e-13_dp,'first available method and positive column')
 call require(abs(scorer%score(classifier,x,labels(:2),w(:2))-sum(prob(:,1)))<1.e-13_dp, &
  'custom metric controls validation of ignored targets and weights')
 call margin%fit(x,labels);decision=margin%decision_function(x)
 call require(abs(scorer%score(margin,x,labels)+sum(decision))<1.e-13_dp,'positive label reverses decision sign')
 print *,'make_scorer tests passed'
contains
 real(dp) function loss(truth,response,parameters,sample_weight) result(value)
  real(dp),intent(in)::truth(:,:)
  type(metric_response),intent(in)::response
  type(parameter_set),intent(in)::parameters
  real(dp),optional,intent(in)::sample_weight(:)
  value=mean_squared_error(truth,response%values,sample_weight=sample_weight)
  block
   use sklearn,only:parameter_value
   type(parameter_value)::scale
   scale=parameters%get('scale');value=value*scale%as_real()
  end block
 end function
 real(dp) function response_sum(truth,response,parameters,sample_weight) result(value)
  real(dp),intent(in)::truth(:,:)
  type(metric_response),intent(in)::response
  type(parameter_set),intent(in)::parameters
  real(dp),optional,intent(in)::sample_weight(:)
  value=sum(response%values)
 end function
end program
