program target_csr
  use sklearn,only:dp,transformed_target_regressor,ridge,standard_scaler,pipeline,function_transformer
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(transformed_target_regressor)::model
  type(ridge)::base
  type(standard_scaler)::target_scale
  type(csr_matrix)::x
  type(pipeline)::workflow
  type(function_transformer)::encode
  real(dp)::dense(6,2),y(6,2)
  real(dp),allocatable::prediction(:,:)
  dense=reshape([0._dp,1._dp,2._dp,3._dp,4._dp,5._dp,1._dp,0._dp,2._dp,0._dp,3._dp,1._dp],[6,2])
  y(:,1)=2*dense(:,1)-dense(:,2)+1;y(:,2)=.5_dp*dense(:,1)+dense(:,2)
  x=csr_from_dense(dense);base%alpha=.1_dp;base%solver='lsqr'
  allocate(model%regressor,source=base);allocate(model%transformer,source=target_scale)
  call model%fit(x,y);prediction=model%predict_matrix(x)
  print '(a,i0)','CSR target predictions:',size(prediction,1)
  print '(a,f10.6)','CSR target score:',model%score(x,y)
  encode%func_dense_to_csr=>sparsify
  allocate(workflow%steps(2));workflow%steps(1)%name='sparse';workflow%steps(2)%name='target'
  allocate(workflow%steps(1)%model,source=encode);allocate(workflow%steps(2)%model,source=model)
  call workflow%fit(dense,y);prediction=workflow%predict_matrix(dense)
  print '(a,f10.6)','CSR target pipeline score:',workflow%score(dense,y)
contains
  function sparsify(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(input)
  end function
end program
