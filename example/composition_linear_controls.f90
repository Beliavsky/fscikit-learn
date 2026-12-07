program composition_linear_controls
  use sklearn,only:dp,transformed_target_regressor,ridge,standard_scaler
  implicit none
  type(transformed_target_regressor)::model
  type(ridge)::base
  type(standard_scaler)::scale
  real(dp)::x(6,3),y(6,2)
  real(dp),allocatable::prediction(:,:)
  x=reshape([0._dp,1._dp,2._dp,3._dp,4._dp,5._dp, &
    1._dp,0._dp,2._dp,0._dp,3._dp,1._dp,2._dp,0._dp,1._dp,3._dp,1._dp,2._dp],[6,3])
  y(:,1)=2*x(:,1)-x(:,2)+1;y(:,2)=x(:,2)-.3_dp*x(:,3)
  base%solver='lsqr';base%max_iter=1;base%tol=1.e-14_dp;base%alpha=.3_dp
  allocate(model%regressor,source=base);allocate(model%transformer,source=scale)
  call model%fit(x,y);prediction=model%predict_matrix(x)
  select type(fitted=>model%regressor_)
  type is(ridge)
    print '(a,*(i0,1x))','Composition linear iterations:',fitted%n_iter_
    if(any(fitted%n_iter_/=1))error stop 'Ridge iteration control was ignored'
  class default
    error stop 'Joint Ridge model was not retained'
  end select
  print '(a,i0)','Composition linear predictions:',size(prediction,1)
end program
