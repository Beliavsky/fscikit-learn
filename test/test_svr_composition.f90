program test_svr_composition
 use sklearn_common,only:dp,require
 use sklearn_svm,only:svr,nu_svr,linear_svr
 use sklearn_pipeline,only:pipeline
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_base_dispatch,only:base_supported,base_weighted,base_fitted,train_regressor,regression
 use sklearn_search_adapters,only:reset_search_clone,search_pairwise,set_search_params
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_validation,only:cross_validate,cross_val_predict,cross_validation_options,cross_validation_result,matrix_cv_prediction
 use sklearn_model_selection,only:kfold
 use sklearn_metrics,only:mean_squared_error
 use sklearn_metric_scorers,only:metric_scorer,make_scorer,metric_response
 implicit none
 type(svr)::epsilon_model,direct
 type(nu_svr)::nu_model
 type(linear_svr)::linear_model
 type(pipeline)::workflow,owned
 type(transformed_target_regressor)::wrapper
 type(standard_scaler)::scale
 type(cross_validation_options)::options
 type(cross_validation_result)::cv,cv_matrix
 type(matrix_cv_prediction)::matrix_oof
 type(kfold)::splitter
 type(parameter_set)::parameters
 type(metric_scorer)::metric
 type(csr_matrix)::sparse,large
 real(dp)::x(18,3),y(18),weights(18),gram(18,18)
 real(dp),allocatable::prediction(:),expected(:),z(:,:),oof(:,:),data(:)
 integer,allocatable::ptr(:),col(:)
 integer::i
 character(32)::mode
 call get_command_argument(1,mode)
 if(trim(mode)=='memory')then
  allocate(ptr(13),col(24),data(24));ptr=[(2*i+1,i=0,12)]
  do i=1,12
   col(2*i-1:2*i)=[1,1000000000];data(2*i-1:2*i)=[real(mod(i,7),dp),real(mod(i,5),dp)]
  end do
  large=csr_from_arrays(12,1000000000,ptr,col,data)
  epsilon_model%gamma=.3_dp;epsilon_model%max_iter=1
  allocate(workflow%steps(1));workflow%steps(1)%name='svr';allocate(workflow%steps(1)%model,source=epsilon_model)
  call workflow%fit(large,data(:12));prediction=workflow%predict(large)
  call require(size(prediction)==12,'wide CSR SVR composition prediction')
  print *,'SVR composition memory PASS';stop
 end if
 do i=1,18
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),real(mod(i,5),dp)]
 end do
 y=2*x(:,1)-x(:,2)+.7_dp*x(:,3);weights=1;weights(:2)=0;sparse=csr_from_dense(x)
 epsilon_model%c=2;epsilon_model%tol=1.e-6_dp;direct=epsilon_model
 call require(base_supported(epsilon_model,.false.).and.base_supported(nu_model,.false.).and.base_supported(linear_model,.false.),'SVR registry')
 call require(base_weighted(epsilon_model).and.base_weighted(nu_model).and.base_weighted(linear_model),'SVR weight registry')
 linear_model%max_iter=0;call linear_model%fit(x,y,weights)
 call require(linear_model%n_iter_==0.and.all(linear_model%coef_==0).and.linear_model%intercept_==0,'zero-iteration dual LinearSVR')
 linear_model%loss='squared_epsilon_insensitive';linear_model%dual='false';call linear_model%fit(sparse,y,weights)
 call require(linear_model%n_iter_==0.and.all(linear_model%coef_==0).and..not.linear_model%converged_,'zero-iteration primal CSR LinearSVR')
 linear_model=linear_svr()
 if(trim(mode)=='negative_iter')then
  linear_model%max_iter=-1;call linear_model%fit(x,y,weights);error stop 'expected negative iteration rejection'
 end if
 if(trim(mode)=='zero_tol')then
  linear_model%tol=0;call linear_model%fit(sparse,y,weights);error stop 'expected zero tolerance rejection'
 end if
 call require(.not.base_supported(epsilon_model,.true.),'SVR is a regressor')
 if(trim(mode)=='joint')then
  allocate(wrapper%regressor,source=epsilon_model);call wrapper%fit(x,reshape([y,y],[18,2]));error stop 'expected joint rejection'
 end if
 allocate(workflow%steps(1));workflow%steps(1)%name='svr';allocate(workflow%steps(1)%model,source=epsilon_model)
 call workflow%fit(sparse,y,weights);call direct%fit(sparse,y,weights)
 prediction=workflow%predict(x);expected=direct%predict(x)
 call require(maxval(abs(prediction-expected))<1.e-13_dp,'CSR SVR weighted Pipeline')
 metric=make_scorer(metric_mse,greater_is_better=.false.)
 call require(abs(metric%score(direct,x,y,sample_weight=weights)+mean_squared_error(y,expected,sample_weight=weights))<1.e-13_dp,'weighted metric scorer SVR vector response')
 call require(abs(metric%score(direct,x,reshape(y,[18,1]),sample_weight=weights)+mean_squared_error(y,expected,sample_weight=weights))<1.e-13_dp,'weighted metric scorer SVR matrix response')
 call workflow%fit(sparse,reshape(y,[18,1]),weights);z=workflow%predict_matrix(sparse)
 call require(maxval(abs(z(:,1)-direct%predict(sparse)))<1.e-13_dp,'one-column CSR SVR Pipeline bridge')
 prediction=workflow%predict(sparse);owned=workflow;call workflow%fit(sparse,2*y,weights)
 call require(all(owned%predict(sparse)==prediction),'owned SVR Pipeline assignment')
 call epsilon_model%fit(x,3*y,weights)
 call reset_search_clone(epsilon_model)
 call require(.not.base_fitted(epsilon_model),'SVR constructor clone clears learned state')
 call require(epsilon_model%c==2.and.epsilon_model%tol==1.e-6_dp,'SVR clone preserves controls')
 allocate(wrapper%regressor,source=nu_model);allocate(wrapper%transformer,source=scale)
 call wrapper%fit(sparse,y,weights);call scale%fit(reshape(y,[18,1]));z=scale%transform(reshape(y,[18,1]))
 call nu_model%fit(sparse,z(:,1),weights);z=scale%inverse_transform(reshape(nu_model%predict(x),[18,1]))
 call require(maxval(abs(wrapper%predict(x)-z(:,1)))<1.e-12_dp,'CSR NuSVR transformed target')
 deallocate(wrapper%regressor);allocate(wrapper%regressor,source=linear_model)
 call wrapper%fit(x,y,weights);prediction=wrapper%predict(sparse)
 call require(size(prediction)==18,'LinearSVR target wrapper cross-storage response')
 epsilon_model%kernel='precomputed';gram=matmul(x,transpose(x));splitter%n_splits=3
 options%cv_splits=splitter%split(18);options%scoring='neg_mean_squared_error';options%return_indices=.true.
 cv=cross_validate(epsilon_model,gram,y,options,weights)
 do i=1,3
  direct=epsilon_model
  call direct%fit(gram(cv%indices(i)%train,cv%indices(i)%train),y(cv%indices(i)%train),weights(cv%indices(i)%train))
  prediction=direct%predict(gram(cv%indices(i)%test,cv%indices(i)%train))
  call require(abs(cv%test_score(i,1)+mean_squared_error(y(cv%indices(i)%test),prediction))<1.e-13_dp,'precomputed CV uses both Gram axes')
 end do
 oof=cross_val_predict(epsilon_model,gram,y,options,weights)
 call require(size(oof)==18,'precomputed out-of-fold regression')
 cv_matrix=cross_validate(epsilon_model,gram,reshape(y,[18,1]),options,weights)
 call require(maxval(abs(cv_matrix%test_score-cv%test_score))<1.e-13_dp,'one-column SVR CV bridge and pairwise tags')
 matrix_oof=cross_val_predict(epsilon_model,gram,reshape(y,[18,1]),options,weights)
 call require(maxval(abs(matrix_oof%values-oof))<1.e-13_dp,'one-column SVR out-of-fold bridge')
 call require(search_pairwise(epsilon_model).and..not.search_pairwise(wrapper),'Source pairwise input tags')
 parameters%items=[parameter_item_dummy()];call set_search_params(epsilon_model,parameters)
 call require(epsilon_model%c==.7_dp,'SVR C parameter adapter')
 print *,'SVR composition PASS'
contains
 real(dp) function metric_mse(target,response,kwargs,sample_weight) result(value)
  real(dp),intent(in)::target(:,:)
  type(metric_response),intent(in)::response
  type(parameter_set),intent(in)::kwargs
  real(dp),optional,intent(in)::sample_weight(:)
  value=mean_squared_error(target,response%values,sample_weight=sample_weight)
 end function
 function parameter_item_dummy() result(value)
  use sklearn_parameter_space,only:parameter_item
  type(parameter_item)::value
  value%name='C';value%value=param(.7_dp)
 end function
end program
