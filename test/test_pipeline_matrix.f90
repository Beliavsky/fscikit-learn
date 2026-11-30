program test_pipeline_matrix
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_validation,only:cross_val_predict,cross_validation_options
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge
 use sklearn_neural_network,only:mlp_regressor
 use sklearn_metrics,only:r2_score
 implicit none
 type(cross_validation_options)::options
 type(pipeline)::pipe,fresh,rank_changed,warm_pipe,manual_pipe
 type(standard_scaler)::scaler,manual_scaler
 type(ridge)::regressor,manual
 type(mlp_regressor)::network
 real(dp)::x(18,3),y(18,2),weights(18),score
 real(dp),allocatable::prediction(:,:),expected(:,:),transformed(:,:),vector(:),other(:)
 integer::i,j
 integer,allocatable::train(:),test(:)
 do i=1,18
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
 end do
 y(:,1)=x(:,1)+x(:,2);y(:,2)=2*x(:,1)-x(:,3);weights=1;weights(:2)=0
 regressor%alpha=.3_dp;manual=regressor
 allocate(pipe%steps(2));pipe%steps(1)%name='scale';allocate(pipe%steps(1)%model,source=scaler)
 pipe%steps(2)%name='model';allocate(pipe%steps(2)%model,source=regressor)
 fresh=pipe;call pipe%fit(x,y,weights);prediction=pipe%predict_matrix(x)
 transformed=manual_scaler%fit_transform(x);call manual%fit(transformed,y,weights)
 expected=manual%predict_matrix(transformed)
 call require(maxval(abs(prediction-expected))<1.e-13_dp,'matrix Pipeline agrees with explicit preprocessing and fit')
 score=pipe%score(x,y,weights)
 call require(abs(score-r2_score(y,expected,sample_weight=weights))<1.e-14_dp,'matrix Pipeline weighted score')
 call require(.not.allocated(regressor%coef_).and..not.allocated(regressor%coef_matrix_),'Pipeline preserves external prototype')
 call require(pipe%is_fitted().and.pipe%target_rank_==2.and.pipe%bridge_kind()==2,'matrix Pipeline fitted protocol')
 rank_changed=pipe;call rank_changed%fit(x,y(:,1));vector=rank_changed%predict(x)
 call fresh%fit(x,y(:,1));other=fresh%predict(x)
 call require(maxval(abs(vector-other))<1.e-13_dp,'matrix-to-vector Pipeline refit clears old learned rank')
 select type(model=>rank_changed%steps(2)%model)
 type is(ridge)
  call require(.not.model%matrix_target_.and.size(model%coef_matrix_,1)==1,'vector refit replaces multioutput coefficient state')
 end select
 call rank_changed%fit(x,y);prediction=rank_changed%predict_matrix(x)
 call require(all(shape(prediction)==[18,2]),'vector-to-matrix Pipeline refit')
 network%hidden_layer_sizes=[3];network%random_state=42;network%max_iter=3
 network%warm_start=.true.;network%shuffle=.false.;network%n_iter_no_change=100
 allocate(warm_pipe%steps(1));warm_pipe%steps(1)%name='network';allocate(warm_pipe%steps(1)%model,source=network)
 call warm_pipe%fit(x,y);prediction=warm_pipe%predict_matrix(x)
 call warm_pipe%fit(x,y+.1_dp);expected=warm_pipe%predict_matrix(x)
 call require(maxval(abs(prediction-expected))>1.e-8_dp,'Pipeline preserves warm-start network across raw fits')
 call require(all(shape(expected)==[18,2]),'MLP Pipeline multioutput prediction')
 options%cv=3;prediction=cross_val_predict(warm_pipe,x,y(:,1),options);vector=prediction(:,1)
 do i=1,3
  test=[(j,j=(i-1)*6+1,i*6)];train=pack([(j,j=1,18)],[(j<(i-1)*6+1.or.j>i*6,j=1,18)])
  manual_pipe=pipeline();allocate(manual_pipe%steps(1));manual_pipe%steps(1)%name='network'
  allocate(manual_pipe%steps(1)%model,source=network);call manual_pipe%fit(x(train,:),y(train,1))
  other=manual_pipe%predict(x(test,:))
  call require(maxval(abs(other-vector(test)))<1.e-13_dp,'CV cold clone resets nested MLP learned state and output rank')
 end do
 prediction=warm_pipe%predict_matrix(x)
 call require(all(prediction==expected),'CV preserves caller Pipeline weights and fitted output rank')
 print *,'matrix regression Pipeline tests passed' 
end program
