program joint_coordinate_composition
  use sklearn,only:dp,pipeline,elastic_net,transformed_target_regressor,standard_scaler
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(pipeline)::workflow
  type(elastic_net)::base
  type(transformed_target_regressor)::target_model
  type(standard_scaler)::scale
  type(csr_matrix)::x
  real(dp)::dense(8,3),y(8,2),weights(8)
  real(dp),allocatable::prediction(:,:)
  integer::i
  do i=1,8
    dense(i,:)=[real(i,dp),sin(real(i,dp)),real(mod(i,3),dp)]
  end do
  y(:,1)=2*dense(:,1)-dense(:,2);y(:,2)=-dense(:,1)+3*dense(:,3)
  weights=1;weights(1)=0;x=csr_from_dense(dense)
  base%alpha=.01_dp;base%l1_ratio=.4_dp;base%tol=1.e-10_dp
  allocate(workflow%steps(1));workflow%steps(1)%name='coordinate';allocate(workflow%steps(1)%model,source=base)
  call workflow%fit(x,y,weights);prediction=workflow%predict_matrix(dense)
  print '(a,i0)','Joint coordinate predictions:',size(prediction,2)
  allocate(target_model%regressor,source=base);allocate(target_model%transformer,source=scale)
  call target_model%fit(dense,y,weights);prediction=target_model%predict_matrix(x)
  select type(fitted=>target_model%regressor_)
  type is(elastic_net)
    if(fitted%n_targets_/=2)error stop 'joint coordinate target state'
    print '(a,i0)','Joint coordinate target outputs:',fitted%n_targets_
  class default
    error stop 'joint coordinate target estimator was not retained'
  end select
end program
