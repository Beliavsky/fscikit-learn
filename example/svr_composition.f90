program svr_composition
 use sklearn,only:dp,pipeline,svr,linear_svr,transformed_target_regressor,standard_scaler, &
  cross_val_score,cross_validation_options
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(svr)::kernel_model
 type(linear_svr)::linear_model
 type(pipeline)::workflow
 type(transformed_target_regressor)::target_model
 type(standard_scaler)::scale
 type(cross_validation_options)::options
 type(csr_matrix)::sparse
 real(dp)::x(12,2),y(12),weights(12),gram(12,12)
 real(dp),allocatable::values(:),scores(:)
 integer::i
 do i=1,12
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp))]
 end do
 y=2*x(:,1)-x(:,2);weights=1;weights(1)=0;sparse=csr_from_dense(x)
 kernel_model%c=2;kernel_model%tol=1.e-6_dp
 allocate(workflow%steps(1));workflow%steps(1)%name='svr';allocate(workflow%steps(1)%model,source=kernel_model)
 call workflow%fit(sparse,y,weights);values=workflow%predict(x)
 print '(a,i0)','SVR composition predictions:',size(values)
 allocate(target_model%regressor,source=linear_model);allocate(target_model%transformer,source=scale)
 call target_model%fit(x,y,weights);values=target_model%predict(sparse)
 kernel_model%kernel='precomputed';gram=matmul(x,transpose(x));options%cv=3;options%scoring='neg_mean_squared_error'
 scores=cross_val_score(kernel_model,gram,y,options,weights)
 print '(a,i0)','Precomputed-kernel CV folds:',size(scores)
end program
