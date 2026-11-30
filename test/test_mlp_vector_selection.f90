program test_mlp_vector_selection
 use sklearn,only:dp,mlp_classifier,mlp_regressor,pipeline,standard_scaler,cross_validate,cross_val_predict,cross_val_score, &
  cross_validation_options,cross_validation_result,learning_curve,learning_curve_options,learning_curve_result, &
  grid_search_cv,param,get_scorer,named_scorer,mean_squared_error
 use sklearn_common,only:require
 implicit none
 type(mlp_classifier)::classifier,fresh
 type(mlp_regressor)::regressor
 type(pipeline)::graph
 type(standard_scaler)::scaler
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(learning_curve_options)::learn_options
 type(learning_curve_result)::learning
 type(grid_search_cv)::search
 type(named_scorer)::scorer
 real(dp)::x(30,3),y(30)
 real(dp),allocatable::prediction(:,:),saved(:,:),prob(:,:),scores(:)
 integer::labels(30),i,j
 integer,allocatable::train(:),test(:)
 do i=1,30
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
 end do
 labels=mod([(i,i=1,30)],2);y=x(:,1)+x(:,2)
 classifier%hidden_layer_sizes=[3];classifier%solver='sgd';classifier%max_iter=4
 classifier%random_state=42;classifier%shuffle=.false.;classifier%warm_start=.true.;fresh=classifier
 call classifier%fit(x,labels);saved=classifier%predict_proba(x)
 options%cv=3;options%return_indices=.true.;options%return_estimator=.true.;options%scoring='neg_log_loss'
 cv=cross_validate(classifier,x,labels,options)
 scores=cross_val_score(classifier,x,labels,options)
 call require(all(scores==cv%test_score(:,1)),'facade vector scoring options share CV dispatch')
 scores=cross_val_score(classifier,x,labels)
 call require(size(scores)==5,'facade MLP default vector scoring has five folds')
 options%method='predict_proba';prediction=cross_val_predict(classifier,x,labels,options)
 do i=1,3
  train=cv%indices(i)%train;test=cv%indices(i)%test
  select type(fold=>cv%estimators(i)%model)
  type is(mlp_classifier)
   prob=fold%predict_proba(x(test,:))
   call require(maxval(abs(prob-prediction(test,:)))<1.e-14_dp,'vector MLP OOF alignment and fitted model ownership')
   block
    type(mlp_classifier)::independent
    independent=fresh;call independent%fit(x(train,:),labels(train))
    call require(maxval(abs(independent%predict_proba(x(test,:))-prob))<1.e-14_dp,'cold MLP clones exclude warm prototypes')
   end block
  class default;call require(.false.,'MLP fold estimator type differs')
  end select
 end do
 call require(all(classifier%predict_proba(x)==saved),'vector MLP CV preserves fitted prototype')
 scorer=get_scorer('accuracy')
 call require(scorer%score(classifier,x,labels)>=0,'direct MLP named label scorer')
 learn_options%cv=3;learn_options%scoring='accuracy';learn_options%train_sizes=[.5_dp,1._dp]
 learn_options%exploit_incremental_learning=.true.
 learning=learning_curve(classifier,x,labels,learn_options)
 call require(all(learning%train_sizes==[10,20]),'stochastic MLP incremental learning curve sizes')
 regressor%hidden_layer_sizes=[3];regressor%max_iter=4;regressor%random_state=42
 call regressor%fit(x,y);scorer=get_scorer('neg_mean_squared_error')
 call require(abs(scorer%score(regressor,x,y)+mean_squared_error(y,regressor%predict(x)))<1.e-14_dp, &
  'direct MLP vector regression scorer')
 allocate(graph%steps(2));graph%steps(1)%name='scale';allocate(graph%steps(1)%model,source=scaler)
 graph%steps(2)%name='model';allocate(graph%steps(2)%model,source=fresh)
 allocate(search%estimator,source=graph);allocate(search%param_grid(1))
 allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='model__alpha'
 search%param_grid(1)%axes(1)%values=[param(.001_dp),param(.1_dp)];search%cv=3;search%scoring='neg_log_loss'
 call search%fit(x,labels)
 call require(search%best_index_>0,'vector MLP Pipeline nested parameter search')
 print *,'vector MLP model-selection tests passed'
end program
