program test_target_matrix_selection
 use sklearn,only:dp,transformed_target_regressor,ridge,standard_scaler,cross_validate,cross_val_predict, &
  cross_validation_options,cross_validation_result,matrix_cv_prediction
 use sklearn_common,only:require
 use sklearn_metrics,only:mean_squared_error
 implicit none
 type(transformed_target_regressor)::model
 type(ridge)::base
 type(standard_scaler)::scale
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::oof
 real(dp)::x(24,3),y(24,2),weights(24)
 real(dp),allocatable::before(:,:),prediction(:,:),transformed(:,:),coef(:,:)
 integer::i,j
 do i=1,24
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
 end do
 y(:,1)=2*x(:,1)-x(:,2);y(:,2)=7+3*x(:,3)+x(:,1)
 weights=1;weights(1:3)=0;base%alpha=.3_dp
 allocate(model%regressor,source=base);allocate(model%transformer,source=scale)
 call model%fit(x,2*y+1,weights);before=model%predict_matrix(x)
 options%cv=3;options%return_indices=.true.;options%return_estimator=.true.
 options%scoring='neg_mean_squared_error'
 cv=cross_validate(model,x,y,options,weights)
 oof=cross_val_predict(model,x,y,options,weights)
 call require(all(shape(oof%values)==shape(y)).and..not.oof%vector_response,'target matrix response shape')
 do i=1,3
  select type(fitted=>cv%estimators(i)%model)
  type is(transformed_target_regressor)
   call require(fitted%training_dim_==2.and.fitted%n_outputs_==2,'fitted matrix target dimensions')
   select type(s=>fitted%transformer_)
   type is(standard_scaler)
    do j=1,2
     call require(abs(s%mean_(j)-sum(y(cv%indices(i)%train,j))/size(cv%indices(i)%train))<1.e-13_dp, &
      'target transformer uses training fold only and is unweighted')
    end do
    transformed=s%transform(y(cv%indices(i)%train,:))
    call base%fit(x(cv%indices(i)%train,:),transformed,weights(cv%indices(i)%train))
    prediction=s%inverse_transform(base%predict_matrix(x(cv%indices(i)%test,:)))
   class default;error stop 'unexpected target transformer'
   end select
   call require(maxval(abs(prediction-oof%values(cv%indices(i)%test,:)))<1.e-13_dp,'independent target inverse reconstruction')
   call require(abs(cv%test_score(i,1)+mean_squared_error(y(cv%indices(i)%test,:),prediction))<1.e-13_dp, &
    'matrix scorer evaluates inverse transformed predictions')
  class default;error stop 'unexpected fitted target wrapper'
  end select
 end do
 call require(all(before==model%predict_matrix(x)),'CV preserves fitted caller prototype')
 oof=cross_val_predict(model,x,y(:,:1),options,weights)
 call require(all(shape(oof%values)==[24,1]).and..not.oof%vector_response,'one-column target preserves matrix response')
 call require(all(before==model%predict_matrix(x)),'single-column CV preserves original multiple targets')
 print *,'target matrix model selection tests passed'
end program
