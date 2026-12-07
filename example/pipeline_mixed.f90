program pipeline_mixed
  use sklearn,only:dp,pipeline,function_transformer,standard_scaler,ridge
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(pipeline)::model
  type(function_transformer)::encode
  type(standard_scaler)::scale
  type(ridge)::regressor
  real(dp)::x(6,2),y(6)
  real(dp),allocatable::prediction(:)
  x=reshape([0._dp,1._dp,2._dp,3._dp,4._dp,5._dp,1._dp,0._dp,2._dp,0._dp,3._dp,1._dp],[6,2])
  y=2*x(:,1)-x(:,2)+1
  encode%func_dense_to_csr=>sparsify;scale%with_mean=.false.;regressor%alpha=.1_dp;regressor%solver='lsqr'
  allocate(model%steps(3));model%steps(1)%name='sparse';model%steps(2)%name='scale';model%steps(3)%name='ridge'
  allocate(model%steps(1)%model,source=encode);allocate(model%steps(2)%model,source=scale)
  allocate(model%steps(3)%model,source=regressor)
  call model%fit(x,y);prediction=model%predict(x)
  print '(a,i0)','Pipeline mixed predictions:',size(prediction)
  print '(a,f10.6)','Pipeline mixed score:',model%score(x,y)
contains
  function sparsify(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(input)
  end function
end program
