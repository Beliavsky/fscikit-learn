program test_mlp_matrix
 use sklearn,only:dp,mlp_classifier,mlp_regressor,cross_validate,cross_val_predict, &
  cross_validation_options,cross_validation_result,matrix_cv_prediction
 use sklearn_common,only:require
 use sklearn_matrix_models,only:matrix_model_response
 use sklearn_mlp_adapters,only:reset_mlp_fit
 use sklearn_metrics,only:accuracy_score,mean_squared_error
 implicit none
 type(mlp_classifier)::classifier,manual,fitted
 type(mlp_regressor)::regressor,manual_reg
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::prediction
 real(dp)::x(30,3),y(30,2),expected
 real(dp),allocatable::before(:,:),after(:,:)
 integer::i,labels(30,2)
 integer,allocatable::train(:),test(:),classes(:,:)
 do i=1,30
  x(i,:)=[real(i,dp)/20,sin(real(i,dp)),cos(real(i,dp))]
  labels(i,:)=[mod(i,2),mod(i/2,2)]
 end do
 y(:,1)=x(:,1)+x(:,2);y(:,2)=x(:,1)-x(:,3)
 classifier%hidden_layer_sizes=[3];classifier%solver='adam';classifier%max_iter=4
 classifier%random_state=42;classifier%shuffle=.false.;classifier%warm_start=.true.
 classifier%n_iter_no_change=100
 call classifier%fit(x,labels)
 before=classifier%predict_proba(x);fitted=classifier
 options%cv=3;options%scoring='accuracy';options%return_indices=.true.
 cv=cross_validate(classifier,x,labels,options)
 prediction=cross_val_predict(classifier,x,labels,options)
 after=classifier%predict_proba(x)
 call require(all(before==after),'MLP CV preserves pretrained prototype and optimizer state')
 do i=1,3
  train=cv%indices(i)%train;test=cv%indices(i)%test
  manual=classifier;call reset_mlp_fit(manual);call manual%fit(x(train,:),labels(train,:))
  classes=manual%predict_indicator(x(test,:))
  call require(all(classes==int(prediction%values(test,:))),'MLP matrix OOF fits cold clones')
  expected=accuracy_score(labels(test,:),classes)
  call require(expected==cv%test_score(i,1),'MLP matrix scorer agrees with manual fit')
 end do
 call reset_mlp_fit(fitted)
 call require(.not.allocated(fitted%classes_),'MLP constructor copy clears fitted classes')
 call require(fitted%warm_start.and.fitted%solver=='adam','MLP constructor copy keeps controls')
 call fitted%fit(x,labels);after=fitted%predict_proba(x)
 call require(all(before==after),'MLP constructor copy resets Adam history and RNG state')
 options%method='predict_proba'
 prediction=cross_val_predict(classifier,x,labels,options)
 call require(all(shape(prediction%values)==[30,2]),'MLP confidence array has one column per output')
 prediction=matrix_model_response(classifier,x,'predict_proba')
 call require(all(prediction%array_classes==[0,1]),'MLP confidence array class metadata')
 regressor%hidden_layer_sizes=[3];regressor%solver='sgd';regressor%max_iter=4
 regressor%random_state=42;regressor%shuffle=.false.;regressor%n_iter_no_change=100
 options%method='predict';options%scoring='neg_mean_squared_error'
 cv=cross_validate(regressor,x,y,options)
 prediction=cross_val_predict(regressor,x,y,options)
 do i=1,3
  train=cv%indices(i)%train;test=cv%indices(i)%test
  manual_reg=regressor;call manual_reg%fit(x(train,:),y(train,:))
  after=manual_reg%predict_multioutput(x(test,:))
  call require(maxval(abs(after-prediction%values(test,:)))<1.e-14_dp,'MLP regression OOF output arrays')
  expected=-mean_squared_error(y(test,:),after)
  call require(abs(expected-cv%test_score(i,1))<1.e-14_dp,'MLP regression matrix scorer')
 end do
 print *,'MLP matrix integration tests passed'
end program
