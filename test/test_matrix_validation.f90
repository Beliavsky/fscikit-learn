program test_matrix_validation
 use sklearn,only:dp,ridge,kernel_ridge,gaussian_nb,multi_output_classifier,multi_output_regressor,linear_regression, &
  cross_validate,cross_val_score,cross_val_predict,cross_val_predict_class,cross_validation_options, &
  cross_validation_result,matrix_cv_prediction
 use sklearn_common,only:require
 use sklearn_metrics,only:mean_squared_error,f1_score
 implicit none
 type(ridge)::model,manual
 type(kernel_ridge)::kernel
 type(multi_output_classifier)::classifier
 type(multi_output_regressor)::wrapped
 type(gaussian_nb)::nb
 type(linear_regression)::linear
 type(cross_validation_options)::options,prob_options,reg_options
 type(cross_validation_result)::cv,cv_bool
 type(matrix_cv_prediction)::prediction,prob,paired
 real(dp)::x(36,3),y(36,2),weights(36),gram(36,36),value
 real(dp),allocatable::scores(:),p(:,:)
 integer::i,labels(36,3),rare(36,2),fit_calls=0,score_calls=0,response_calls=0
 integer,allocatable::classified(:,:)
 do i=1,36
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
  labels(i,:)=[mod(i,2),mod(i/2,2),mod(i/3,2)]
 end do
 y(:,1)=1+2*x(:,1)-x(:,2);y(:,2)=3-x(:,1)+x(:,3)
 weights=1;weights(:3)=0;model%alpha=.3_dp
 options%cv=3;options%return_train_score=.true.;options%return_indices=.true.;options%return_estimator=.true.
 options%scoring='neg_mean_squared_error'
 cv=cross_validate(model,x,y,options,weights)
 call require(cv%n_splits==3.and.all(shape(cv%test_score)==[3,1]),'matrix CV fold/metric dimensions')
 call require(.not.allocated(model%coef_matrix_),'matrix CV does not fit caller prototype')
 do i=1,3
  manual=model;call manual%fit(x(cv%indices(i)%train,:),y(cv%indices(i)%train,:),weights(cv%indices(i)%train))
  p=manual%predict_matrix(x(cv%indices(i)%test,:))
  value=-mean_squared_error(y(cv%indices(i)%test,:),p)
  call require(abs(value-cv%test_score(i,1))<1.e-14_dp,'fold-sliced training weights and held-out scoring')
 end do
 scores=cross_val_score(model,x,y,options,weights)
 call require(all(abs(scores-cv%test_score(:,1))<1.e-14_dp),'facade matrix cross_val_score extension')
 prediction=cross_val_predict(model,x,y,options,weights)
 call require(all(shape(prediction%values)==shape(y)),'matrix out-of-fold regression shape')
 allocate(options%matrix_base_estimator,source=nb);options%scoring='f1_samples'
 cv=cross_validate(classifier,x,labels,options)
 cv_bool=cross_validate(classifier,x,labels==1,options)
 call require(all(abs(cv%test_score-cv_bool%test_score)<1.e-14_dp),'logical matrix CV binding')
 classified=cross_val_predict_class(classifier,x,labels,options)
 prediction=cross_val_predict(classifier,x,labels,options)
 call require(all(classified==int(prediction%values)),'typed matrix class predictions')
 do i=1,3
  value=f1_score(labels(cv%indices(i)%test,:),classified(cv%indices(i)%test,:),average='samples')
  call require(abs(value-cv%test_score(i,1))<1.e-14_dp,'OOF class rows agree with CV scorers')
 end do
 prob_options=options;prob_options%method='predict_proba'
 rare=0;rare(1,1)=1;rare(:,2)=mod([(i,i=1,36)],2)
 prob=cross_val_predict(classifier,x,rare,prob_options)
 call require(size(prob%outputs)==2.and.size(prob%outputs(1)%values,2)==2,'per-output probability containers')
 call require(all(prob%outputs(1)%values(:12,2)==0),'missing training class gets zero probability')
 call require(all(prob%outputs(1)%classes==[0,1]),'probability columns retain original global labels')
 model%fit_intercept=.false.;kernel%kernel='precomputed';kernel%alpha=model%alpha
 gram=matmul(x,transpose(x));reg_options%cv=3
 prediction=cross_val_predict(model,x,y,reg_options)
 paired=cross_val_predict(kernel,gram,y,reg_options)
 call require(maxval(abs(prediction%values-paired%values))<2.e-11_dp,'precomputed kernel train/test slicing')
 reg_options%scoring='neg_mean_squared_error'
 allocate(reg_options%matrix_base_estimator,source=linear)
 cv=cross_validate(wrapped,x,y,reg_options,weights)
 call require(maxval(abs(cv%test_score))<1.e-20_dp,'weighted linear base in independent-output regression')
 call require(all(cv%fit_time>=0).and.all(cv%score_time>=0),'matrix CV timings nonnegative')
 reg_options%matrix_fit_func=>custom_fit
 reg_options%matrix_scorer_func=>custom_score
 reg_options%matrix_response_func=>custom_response
 cv=cross_validate(model,x,y,reg_options,weights)
 prediction=cross_val_predict(model,x,y,reg_options,weights)
 call require(fit_calls==6.and.score_calls==3.and.response_calls==3,'matrix callback dispatch counts')
 reg_options%matrix_fit_func=>null();reg_options%matrix_response_func=>null()
 paired=cross_val_predict(model,x,y,reg_options,weights)
 call require(all(prediction%values==paired%values),'custom matrix responses preserve OOF rows')
 print *,'matrix cross-validation tests passed'
contains
 subroutine custom_fit(estimator,features,targets,sample_weight)
  class(*),intent(inout)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  fit_calls=fit_calls+1
  select type(estimator)
  type is(ridge);call estimator%fit(features,targets,sample_weight)
  class default;call require(.false.,'unexpected custom fit type')
  end select
 end subroutine
 real(dp) function custom_score(estimator,features,targets,name,scoring) result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:),targets(:,:)
  character(*),intent(in)::name,scoring
  score_calls=score_calls+1
  call require(len_trim(name)>0.and.scoring=='neg_mean_squared_error','matrix scorer receives metric metadata')
  select type(estimator)
  type is(ridge);value=-mean_squared_error(targets,estimator%predict_matrix(features))
  class default;call require(.false.,'unexpected custom score type')
  end select
 end function
 function custom_response(estimator,features,method) result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:)
  character(*),intent(in)::method
  type(matrix_cv_prediction)::value
  response_calls=response_calls+1
  call require(method=='predict','matrix response receives requested method')
  select type(estimator)
  type is(ridge);value%values=estimator%predict_matrix(features)
  class default;call require(.false.,'unexpected custom response type')
  end select
 end function
end program
