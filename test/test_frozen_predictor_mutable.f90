program test_frozen_predictor_mutable
 use sklearn_common,only:dp,require
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_pipeline,only:pipeline
 use sklearn_frozen,only:frozen_estimator
 use sklearn_linear_model,only:ridge,logistic_regression
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(iterative_imputer)::imputer
 type(pipeline),target::child
 type(pipeline)::manual,outer
 type(frozen_estimator),target::frozen,nested
 type(ridge)::reg
 type(matrix_prediction)::response
 real(dp)::x(24,4),y(24),value,w(7)
 real(dp),allocatable::a(:),b(:),matrix(:,:)
 integer::i,j
 character(32)::mode
 do i=1,24
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=x(i,1)-.7_dp*x(i,2)+x(i,3)
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 w=[(1._dp+.1_dp*i,i=1,7)]
 imputer%missing_is_nan=.false.;imputer%missing_values=-99
 imputer%sample_posterior=.true.;imputer%random_state=42;imputer%max_iter=2;imputer%tol=0
 reg%solver='lsqr';reg%tol=1.e-12_dp
 allocate(child%steps(2));child%steps(1)%name='impute';child%steps(2)%name='reg'
 allocate(child%steps(1)%model,source=imputer);allocate(child%steps(2)%model,source=reg)
 frozen%estimator=>child
 call get_command_argument(1,mode)
 if(trim(mode)=='unfitted')then
  a=frozen%predict_mutable(x(:7,:));error stop 'unfitted frozen predictor was accepted'
 end if
 call child%fit(x,y);manual=child
 if(trim(mode)=='readonly')then
  a=frozen%predict(x(:7,:));error stop 'readonly posterior prediction was accepted'
 else if(trim(mode)=='sparse')then
  a=frozen%predict_mutable(csr_from_dense(x(:7,:)));error stop 'sparse iterative input was accepted'
 end if
 call frozen%fit('ignored',-99)
 response=frozen%bridge_metadata()
 call require(response%vector_response.and..not.allocated(response%values),'metadata does not query or transform the model')
 a=frozen%predict_mutable(x(:7,:));b=manual%predict_mutable(x(:7,:))
 call require(all(a==b),'frozen prediction advances the live pipeline RNG once')
 nested%estimator=>frozen
 value=nested%score_mutable(x(:7,:),y(:7),w)
 call require(abs(value-manual%score_mutable(x(:7,:),y(:7),w))<1.e-14_dp,'nested frozen weighted score advances live state')
 a=child%predict_mutable(x(:7,:));b=manual%predict_mutable(x(:7,:))
 call require(all(a==b),'external pipeline observes mutable frozen queries')
 allocate(outer%steps(1));outer%steps(1)%name='frozen';allocate(outer%steps(1)%model,source=frozen)
 call outer%fit(csr_from_dense(x),y)
 a=outer%predict_mutable(x(:7,:));b=manual%predict_mutable(x(:7,:))
 call require(all(a==b),'frozen terminal no-op CSR fitting and mutable prediction')
 value=outer%score_mutable(x(:7,:),y(:7),w)
 call require(abs(value-manual%score_mutable(x(:7,:),y(:7),w))<1.e-14_dp,'pipeline mutable score enters frozen terminal owner')
 print *,'frozen mutable predictor metadata, shared RNG, score and terminal delegation passed'
end program
