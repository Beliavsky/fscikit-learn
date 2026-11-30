program test_pipeline_selection
 use sklearn,only:dp,pipeline,standard_scaler,ridge,kernel_ridge,multi_task_elastic_net,cross_validate,cross_val_predict, &
  cross_validation_options,cross_validation_result,matrix_cv_prediction,grid_search_cv,param,validation_curve, &
  validation_curve_result,learning_curve,learning_curve_options,learning_curve_result, &
  permutation_test_score,permutation_score_result
 use sklearn_common,only:require
 use sklearn_metrics,only:mean_squared_error
 use sklearn_matrix_models,only:matrix_model_pairwise
 implicit none
 type(pipeline)::model,manual,prototype,warm_pipe,pair_pipe,skip_pipe
 type(standard_scaler)::scaler
 type(ridge)::base
 type(kernel_ridge)::kernel
 type(multi_task_elastic_net)::task,fresh_task
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::oof,pair,direct
 type(grid_search_cv)::search
 type(validation_curve_result)::curve
 type(learning_curve_options)::curve_options
 type(learning_curve_result)::learning
 type(permutation_score_result)::permutation
 real(dp)::x(30,3),y(30,2),gram(30,30),score
 real(dp),allocatable::prediction(:,:),original(:,:)
 integer,allocatable::train(:),test(:)
 integer::i
 do i=1,30
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
 end do
 y(:,1)=x(:,1)+x(:,2);y(:,2)=2*x(:,1)-x(:,3);base%alpha=.3_dp
 allocate(model%steps(2));model%steps(1)%name='scale';allocate(model%steps(1)%model,source=scaler)
 model%steps(2)%name='model';allocate(model%steps(2)%model,source=base);prototype=model
 call model%fit(x,y);original=model%predict_matrix(x)
 options%cv=3;options%scoring='neg_mean_squared_error';options%return_indices=.true.;options%return_estimator=.true.
 cv=cross_validate(model,x,y,options);oof=cross_val_predict(model,x,y,options)
 do i=1,3
  train=cv%indices(i)%train;test=cv%indices(i)%test;manual=prototype
  call manual%fit(x(train,:),y(train,:));prediction=manual%predict_matrix(x(test,:))
  call require(maxval(abs(prediction-oof%values(test,:)))<1.e-13_dp,'Pipeline matrix OOF order and independent fits')
  score=-mean_squared_error(y(test,:),prediction)
  call require(abs(score-cv%test_score(i,1))<1.e-13_dp,'Pipeline matrix CV scorer')
  select type(fold_model=>cv%estimators(i)%model)
  type is(pipeline)
   prediction=fold_model%predict_matrix(x(test,:))
   call require(maxval(abs(prediction-oof%values(test,:)))<1.e-13_dp,'returned Pipeline fold model owns fitted state')
  class default;call require(.false.,'returned estimator must be Pipeline')
  end select
 end do
 prediction=model%predict_matrix(x);call require(all(prediction==original),'Pipeline CV preserves pretrained prototype')
 allocate(search%estimator,source=model);search%cv=3;search%scoring='neg_mean_squared_error'
 allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='model__alpha';search%param_grid(1)%axes(1)%values=[param(.01_dp),param(.3_dp),param(1._dp)]
 call search%fit(x,y);prediction=search%predict_matrix(x)
 call require(all(shape(prediction)==[30,2]).and.search%best_index_>0,'Pipeline matrix search refit')
 curve=validation_curve(model,x,y,'model__alpha',[param(.01_dp),param(.3_dp)],options)
 call require(all(shape(curve%test_score)==[2,3]),'nested Pipeline validation-curve parameters')
 curve_options%cv=3;curve_options%scoring='neg_mean_squared_error';curve_options%train_sizes=[.5_dp,1._dp]
 learning=learning_curve(model,x,y,curve_options)
 call require(all(learning%train_sizes==[10,20]),'Pipeline matrix learning prefixes')
 permutation=permutation_test_score(model,x,y,options,3,42)
 call require(permutation%pvalue>=.25_dp.and.permutation%pvalue<=1,'Pipeline permutation significance range')
 task%alpha=.05_dp;task%warm_start=.true.;task%tol=1.e-8_dp;fresh_task=task
 allocate(warm_pipe%steps(1));warm_pipe%steps(1)%name='task';allocate(warm_pipe%steps(1)%model,source=task)
 call warm_pipe%fit(x,y);cv=cross_validate(warm_pipe,x,y,options)
 do i=1,3
  train=cv%indices(i)%train;task=fresh_task;call task%fit(x(train,:),y(train,:))
  select type(fold_model=>cv%estimators(i)%model)
  type is(pipeline)
   select type(child=>fold_model%steps(1)%model)
   type is(multi_task_elastic_net)
    call require(child%n_iter_==task%n_iter_,'Pipeline cold clone clears warm multi-task iteration history')
    call require(all(child%coef_==task%coef_),'Pipeline cold clone excludes pretrained multi-task coefficients')
   class default;call require(.false.,'returned multi-task tail type differs')
   end select
  class default;call require(.false.,'returned multi-task model must be Pipeline')
  end select
 end do
 kernel%kernel='precomputed';kernel%alpha=.3_dp
 allocate(pair_pipe%steps(1));pair_pipe%steps(1)%name='model';allocate(pair_pipe%steps(1)%model,source=kernel)
 gram=matmul(x,transpose(x));pair=cross_val_predict(pair_pipe,gram,y,options);direct=cross_val_predict(kernel,gram,y,options)
 call require(all(pair%values==direct%values),'Pipeline pairwise slicing follows first-step estimator tag')
 allocate(skip_pipe%steps(2));skip_pipe%steps(1)%name='skip';skip_pipe%steps(1)%action='passthrough'
 skip_pipe%steps(2)%name='nested';allocate(skip_pipe%steps(2)%model,source=pair_pipe)
 call require(.not.matrix_model_pairwise(skip_pipe),'Pipeline first passthrough keeps Source nonpairwise tag')
 print *,'matrix Pipeline model-selection tests passed'
end program
